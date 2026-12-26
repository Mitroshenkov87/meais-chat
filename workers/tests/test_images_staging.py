import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _meais_stage as stage
import images_worker

GIB = stage.GIB


class FakeTensor:
    def __init__(self, shape=(1,), dtype="bfloat16", device="cpu", pinned=False, transfers=None, pin_error=None, pin_calls=None, value=None):
        self.shape = shape
        self.value = value
        self.dtype = dtype
        self.device = device
        self.pinned = pinned
        self.transfers = transfers if transfers is not None else []
        self.pin_error = pin_error
        self.pin_calls = pin_calls if pin_calls is not None else []

    @property
    def nbytes(self):
        return 128

    def pin_memory(self):
        self.pin_calls.append(self)
        if self.pin_error:
            raise RuntimeError(self.pin_error)
        return FakeTensor(self.shape, self.dtype, "cpu", True, self.transfers, self.pin_error, self.pin_calls)

    def copy_(self, source):
        self.value = getattr(source, "value", self.value)
        return self

    def is_pinned(self):
        return self.pinned

    def to(self, device=None, dtype=None, non_blocking=False, **_kwargs):
        target = device or self.device
        self.transfers.append((self.device, target, self.dtype, dtype or self.dtype, non_blocking))
        return FakeTensor(self.shape, dtype or self.dtype, target, self.pinned and target == "cpu", self.transfers, self.pin_error, self.pin_calls)

    def detach(self):
        return self

    def cpu(self):
        return self.to("cpu")

    def float(self):
        return self.to(dtype="float32")

    def permute(self, *_args):
        return self

    def unsqueeze(self, dim):
        shape = list(self.shape)
        if dim < 0:
            dim += len(shape) + 1
        shape.insert(dim, 1)
        return FakeTensor(tuple(shape), self.dtype, self.device, self.pinned, self.transfers, self.pin_error, self.pin_calls)

    def unbind(self, dim=0):
        shape = list(self.shape)
        size = shape.pop(dim)
        return tuple(FakeTensor(tuple(shape), self.dtype, self.device, self.pinned, self.transfers, self.pin_error, self.pin_calls) for _ in range(size))

    def squeeze(self, dim):
        shape = list(self.shape)
        if shape[dim] == 1:
            shape.pop(dim)
        return FakeTensor(tuple(shape), self.dtype, self.device, self.pinned, self.transfers, self.pin_error, self.pin_calls)

    def backward(self):
        return None

    def __mul__(self, _other):
        return self

    def __rmul__(self, _other):
        return self

    def __add__(self, _other):
        return self

    def __sub__(self, _other):
        return self

    def __rsub__(self, _other):
        return self

    def reshape(self, *_shape):
        return self

    def item(self):
        return 1

    def __truediv__(self, _other):
        return self

    def __float__(self):
        return 0.25


class FakeParameter:
    def __init__(self, dtype="bfloat16", requires_grad=False, pin_error=None):
        self.data = FakeTensor(dtype=dtype, pin_error=pin_error)
        self.requires_grad = requires_grad

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def device(self):
        return self.data.device

    def requires_grad_(self, value):
        self.requires_grad = value
        return self


class HookHandle:
    def __init__(self, hooks, callback):
        self.hooks = hooks
        self.callback = callback

    def remove(self):
        if self.callback in self.hooks:
            self.hooks.remove(self.callback)


class FakeComponent:
    def __init__(self, name, events=None, pin_error=None):
        self.name = name
        self.device = "cpu"
        self.events = events if events is not None else []
        self.parameters_list = [FakeParameter(pin_error=pin_error)]
        self.pre_hooks = []
        self.post_hooks = []
        self.to_calls = []
        self.forward_calls = 0
        self.fail = False

    def parameters(self):
        return iter(self.parameters_list)

    def named_parameters(self, recurse=True):
        return [(f"{self.name}.{index}", parameter) for index, parameter in enumerate(self.parameters_list)]

    def named_buffers(self, recurse=True):
        return []

    def to(self, device, non_blocking=False):
        self.to_calls.append((device, non_blocking))
        self.device = device
        for parameter in self.parameters_list:
            parameter.data = parameter.data.to(device, non_blocking=non_blocking)
        return self

    def eval(self):
        return self

    def train(self):
        return self

    def register_forward_pre_hook(self, callback):
        self.pre_hooks.append(callback)
        return HookHandle(self.pre_hooks, callback)

    def register_forward_hook(self, callback):
        self.post_hooks.append(callback)
        return HookHandle(self.post_hooks, callback)

    def forward(self, _x=None, _timestep=None, encoder_hidden_states=None, return_dict=True, **_kwargs):
        return (FakeTensor(device=self.device),)

    def __call__(self, *args, **kwargs):
        for callback in list(self.pre_hooks):
            callback(self, args)
        self.forward_calls += 1
        self.events.append((self.name, self.device))
        if self.fail:
            raise RuntimeError("forward failed")
        result = self.forward(*args, **kwargs)
        for callback in list(self.post_hooks):
            callback(self, args, result)
        return result


class FakeZImageTransformer(FakeComponent):
    def __init__(self, events=None):
        super().__init__("transformer", events)
        self.model_calls = []

    def forward(self, x, t, cap_feats, return_dict=True, **_kwargs):
        self.model_calls.append((x, t, cap_feats, return_dict))
        return ([FakeTensor(shape=item.shape, dtype=item.dtype, device=item.device) for item in x],)


class FakeVae(FakeComponent):
    def __init__(self, pipe=None):
        super().__init__("vae")
        self.pipe = pipe
        self.config = types.SimpleNamespace(scaling_factor=1.0)
        self.encoder = FakeComponent("vae.encoder")
        self.decoder = FakeComponent("vae.decoder")

    def to(self, device, non_blocking=False):
        super().to(device, non_blocking)
        self.encoder.device = device
        self.decoder.device = device
        return self

    def encode(self, pixels):
        if self.pipe:
            self.pipe.events.append(("vae.encode", self.pipe.devices()))
        self.encoder()
        transfers = self.pipe.sample_transfers if self.pipe else []
        pins = self.pipe.sample_pins if self.pipe else []
        return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda: FakeTensor(shape=(1, 16, 8, 8), dtype=pixels.dtype, device=self.device, transfers=transfers, pin_calls=pins)))

    def decode(self, latent):
        if self.pipe:
            self.pipe.events.append(("vae.decode", self.pipe.devices()))
        self.decoder()
        return types.SimpleNamespace(sample=FakeTensor(dtype=latent.dtype, device=self.device))


class FakePipeline:
    def __init__(self, pin_error=None, list_embeddings=False):
        self.events = []
        self.execution_devices = []
        self.sample_transfers = []
        self.embedding_transfers = []
        self.sample_pins = []
        self.embedding_pins = []
        self.list_embeddings = list_embeddings
        self.text_encoder = FakeComponent("text_encoder", self.events, pin_error)
        self.text_encoder_2 = FakeComponent("text_encoder_2", self.events, pin_error)
        self.transformer = FakeZImageTransformer(self.events) if list_embeddings else FakeComponent("transformer", self.events, pin_error)
        self.vae = FakeVae(self)
        self.scheduler = FakeScheduler()

    @property
    def components(self):
        return {
            "text_encoder": self.text_encoder,
            "text_encoder_2": self.text_encoder_2,
            "transformer": self.transformer,
            "vae": self.vae,
        }

    def devices(self):
        return {
            "text_encoder": self.text_encoder.device,
            "text_encoder_2": self.text_encoder_2.device,
            "transformer": self.transformer.device,
            "vae": self.vae.device,
        }

    @property
    def _execution_device(self):
        return self.text_encoder.device

    def encode_prompt(self, prompt="", negative_prompt=None, device=None, **_kwargs):
        self.events.append(("encode_prompt", self.devices()))
        self.text_encoder(prompt)
        embeds = FakeTensor(device=device or "cuda", transfers=self.embedding_transfers, pin_calls=self.embedding_pins)
        if self.list_embeddings:
            return [embeds], [FakeTensor(device=device or "cuda")]
        return embeds, FakeTensor(device=device or "cuda")

    def __call__(self, **kwargs):
        self.execution_devices.append(self._execution_device)
        if kwargs.get("image") is not None:
            self.vae.encode(FakeTensor(device="cuda"))
        encoded = self.encode_prompt(kwargs.get("prompt", ""), device="cuda")
        self.events.append(("after_encode", self.devices()))
        for _step in range(2):
            callback = kwargs.get("callback_on_step_end")
            if callback:
                callback_outputs = callback()
                callback_outputs.pop("latents", None)
            self.transformer()
            self.events.append(("denoise", self.devices()))
        self.vae.decode(encoded[0])
        return types.SimpleNamespace(images=[object()])


class FakeScheduler:
    def __init__(self):
        self.config = types.SimpleNamespace(num_train_timesteps=1000)

    def add_noise(self, latent, _noise, _timestep):
        return latent


class FakeFlowScheduler:
    def __init__(self):
        self.config = types.SimpleNamespace(num_train_timesteps=1000, shift=3.0)

    def scale_noise(self, *_args, **_kwargs):
        raise AssertionError("training must not call scale_noise")


class FakeCuda:
    def __init__(self, total=12 * GIB, timeline=None):
        self.total = total
        self.free = total
        self.timeline = timeline
        self.empty_calls = 0
        self.sync_calls = 0

    def is_available(self):
        return True

    def get_device_properties(self, _index):
        return types.SimpleNamespace(total_memory=self.total)

    def mem_get_info(self):
        return self.free, self.total

    def synchronize(self):
        self.sync_calls += 1
        if self.timeline is not None:
            self.timeline.append(("cuda.synchronize",))

    def empty_cache(self):
        self.empty_calls += 1
        if self.timeline is not None:
            self.timeline.append(("cuda.empty_cache",))


class FakeGenerator:
    def __init__(self, device=None):
        self.device = device

    def manual_seed(self, _seed):
        return self


class FakeTorch:
    bfloat16 = "bfloat16"
    float32 = "float32"
    device = staticmethod(lambda value: value)

    def __init__(self, total=12 * GIB, timeline=None):
        self.cuda = FakeCuda(total, timeline=timeline)
        self.Generator = FakeGenerator
        self.optim = types.SimpleNamespace(AdamW=FakeOptimizer)
        self.no_grad = FakeNoGrad
        self._spilled = {}

    def save(self, item, path):
        self._spilled[path] = item

    def load(self, path, **_kwargs):
        return self._spilled[path]

    @staticmethod
    def from_numpy(_array):
        return FakeTensor(dtype="float32")

    @staticmethod
    def randn(shape, generator=None, device=None, dtype=None):
        return FakeTensor(shape=shape, dtype=dtype, device=device)

    @staticmethod
    def randint(_low, _high, _shape, generator=None, device=None):
        return FakeTensor(device=device, dtype="int64")

    @staticmethod
    def full(shape, value, device=None, dtype=None):
        return FakeTensor(shape=shape, dtype=dtype, device=device, value=value)

    @staticmethod
    def stack(tensors, dim=0):
        tensors = list(tensors)
        shape = list(tensors[0].shape)
        shape.insert(dim, len(tensors))
        return FakeTensor(tuple(shape), tensors[0].dtype, tensors[0].device)


class FakeNoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class FakeOptimizer:
    def __init__(self, parameters, lr=None):
        self.parameters = list(parameters)

    def step(self):
        return None

    def zero_grad(self, set_to_none=True):
        return None


class FakeImage:
    width = 512
    height = 512

    def convert(self, _mode):
        return self

    def resize(self, _size, _filter=None):
        return self


class FakeArray:
    def __truediv__(self, _other):
        return self

    def __sub__(self, _other):
        return self


class GenerationStagingTests(unittest.TestCase):
    def test_stage_order_and_cleanup(self):
        pipe = FakePipeline()
        torch = FakeTorch()
        with stage.ModelStaging(pipe, torch) as parking:
            pipe(prompt="hello", callback_on_step_end=lambda: {})
            info = parking.staging_info()

        encoded = next(devices for name, devices in pipe.events if name == "encode_prompt")
        after_encode = next(devices for name, devices in pipe.events if name == "after_encode")
        denoising = next(devices for name, devices in pipe.events if name == "denoise")
        denoised = next(devices for name, devices in pipe.events if name == "vae.decode")
        self.assertEqual(encoded["text_encoder"], "cuda")
        self.assertEqual(encoded["text_encoder_2"], "cuda")
        self.assertEqual(encoded["transformer"], "cpu")
        self.assertEqual(encoded["vae"], "cpu")
        self.assertEqual(after_encode["text_encoder"], "cpu")
        self.assertEqual(after_encode["text_encoder_2"], "cpu")
        self.assertEqual(denoising["transformer"], "cuda")
        self.assertEqual(denoising["text_encoder"], "cpu")
        self.assertEqual(denoising["vae"], "cpu")
        self.assertTrue(all(device == "cuda" for name, device in pipe.events if name == "transformer"))
        self.assertEqual(denoised["transformer"], "cpu")
        self.assertEqual(denoised["vae"], "cuda")
        self.assertEqual(denoised["text_encoder"], "cpu")
        self.assertEqual(info["memory"], "on_demand")
        self.assertEqual(pipe.devices(), {name: "cpu" for name in pipe.devices()})
        self.assertEqual(pipe.transformer.to_calls.count(("cuda", True)), 1)
        self.assertFalse(pipe.transformer.pre_hooks)
        self.assertFalse(pipe.transformer.post_hooks)
        self.assertFalse(pipe.vae.encoder.pre_hooks)
        self.assertFalse(pipe.vae.decoder.pre_hooks)
        self.assertNotIn("encode_prompt", pipe.__dict__)

    def test_denoiser_moves_once_across_multiple_steps(self):
        pipe = FakePipeline()
        with stage.ModelStaging(pipe, FakeTorch()):
            pipe(prompt="hello")
            self.assertEqual(pipe.transformer.forward_calls, 2)
            self.assertEqual(pipe.transformer.to_calls, [("cuda", True), ("cpu", True)])

    def test_execution_device_is_cuda_only_during_staged_call(self):
        pipe = FakePipeline()
        original_class = pipe.__class__
        torch = FakeTorch()
        with stage.ModelStaging(pipe, torch):
            self.assertIsNot(pipe.__class__, original_class)
            self.assertEqual(pipe._execution_device, torch.device("cuda"))
            pipe()
        self.assertIs(pipe.__class__, original_class)
        self.assertEqual(pipe.execution_devices, ["cuda"])
        self.assertEqual(pipe._execution_device, "cpu")

    def test_prefetch_pins_only_on_demand_without_repinning_prepared_weights(self):
        pipe = FakePipeline()
        pool = stage.PinnedBufferPool()
        with stage.ModelStaging(pipe, FakeTorch(), pool=pool) as parking:
            data = pipe.transformer.parameters_list[0].data
            self.assertEqual(len(data.pin_calls), 0)
            parking.prefetch("transformer")
            self.assertEqual(len(data.pin_calls), 1)
            allocated = pool.allocated_count
            parking.prefetch("transformer")
            self.assertEqual(len(data.pin_calls), 1)
            self.assertEqual(pool.allocated_count, allocated)
            pipe.transformer.parameters_list[0].data = FakeTensor(pin_calls=data.pin_calls)
            parking.prefetch("transformer")
            self.assertTrue(pipe.transformer.parameters_list[0].data.is_pinned())

    def test_cached_tensor_pin_failure_is_reported(self):
        pipe = FakePipeline()
        with stage.ModelStaging(pipe, FakeTorch()) as parking:
            cached = parking.pin_tensor(FakeTensor(pin_error="cache pinning disabled"), "training latent")
            info = parking.staging_info()
        self.assertFalse(cached.is_pinned())
        self.assertEqual(info["memory"], "pageable")
        self.assertIn("cache pinning disabled", info["reason"])

    def test_source_vae_returns_to_cpu_before_denoising(self):
        pipe = FakePipeline()
        with stage.ModelStaging(pipe, FakeTorch()):
            pipe(image=object())
        events = {name: devices for name, devices in pipe.events if isinstance(devices, dict)}
        self.assertEqual(events["vae.encode"]["vae"], "cuda")
        self.assertEqual(events["vae.encode"]["transformer"], "cpu")
        self.assertEqual(events["vae.decode"]["transformer"], "cpu")

    def test_insufficient_host_ram_uses_reported_pageable_residency(self):
        pipe = FakePipeline()
        with mock.patch.object(stage, "available_ram_bytes", return_value=0):
            with stage.ModelStaging(pipe, FakeTorch()) as parking:
                pipe()
                info = parking.staging_info()
        self.assertEqual(info["memory"], "pageable")
        self.assertIn("host RAM is insufficient", info["reason"])
        self.assertEqual(info["disk_reloads"], 0)
        self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))

    def test_pinning_preserves_host_ram_headroom(self):
        pipe = FakePipeline()
        available = pipe.transformer.parameters_list[0].data.nbytes + stage.HOST_RAM_PIN_RESERVE - 1
        with mock.patch.object(stage, "available_ram_bytes", return_value=available):
            with stage.ModelStaging(pipe, FakeTorch()) as parking:
                parking.prefetch("transformer")
                info = parking.staging_info()
                self.assertFalse(pipe.transformer.parameters_list[0].data.is_pinned())
        self.assertEqual(info["memory"], "pageable")
        self.assertIn("preserving 1 GiB", info["reason"])

    def test_error_removes_hooks_and_returns_components_to_cpu(self):
        pipe = FakePipeline()
        original_class = pipe.__class__
        pipe.transformer.fail = True
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            with stage.ModelStaging(pipe, FakeTorch()):
                pipe()
        self.assertIs(pipe.__class__, original_class)
        self.assertEqual(pipe.execution_devices, ["cuda"])
        self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))
        self.assertFalse(pipe.transformer.pre_hooks)
        self.assertFalse(pipe.vae.decoder.pre_hooks)
        self.assertNotIn("encode_prompt", pipe.__dict__)

    def test_pageable_fallback_is_reported_and_pipeline_loads_once(self):
        pipe = FakePipeline(pin_error="pinning disabled")
        loader_calls = []

        class Loader:
            @classmethod
            def from_pretrained(cls, _root, **kwargs):
                loader_calls.append(kwargs)
                return pipe

        torch = FakeTorch()
        diffusers = types.SimpleNamespace(ZImagePipeline=Loader, AutoPipelineForText2Image=None)
        progress = []
        with mock.patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "runtime_info", return_value={}), \
                mock.patch.object(images_worker, "emit_progress", side_effect=lambda *args: progress.append(args)):
            _image, _width, _height, result = images_worker._canvas_model_generate("request", {}, {}, "model")
        self.assertEqual(len(loader_calls), 1)
        self.assertEqual(result["staging"]["memory"], "pageable")
        self.assertEqual(result["staging"]["disk_reloads"], 0)
        self.assertIn("pinning disabled", result["staging"]["reason"])
        self.assertTrue(any(call[2] == "staging" for call in progress))

    def test_step_callback_preserves_cancellation(self):
        pipe = FakePipeline()
        torch = FakeTorch()

        class Loader:
            @classmethod
            def from_pretrained(cls, _root, **_kwargs):
                return pipe

        diffusers = types.SimpleNamespace(ZImagePipeline=Loader, AutoPipelineForText2Image=None)
        with mock.patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "emit_progress"), \
                mock.patch.object(images_worker, "check_cancelled", side_effect=images_worker.Cancelled("cancelled")):
            with self.assertRaises(images_worker.Cancelled):
                images_worker._canvas_model_generate("request", {}, {}, "model")
        self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))


class TrainingStagingTests(unittest.TestCase):
    def _run_training(self, pipe, torch, config_extra=None, dataset_count=1, extra_modules=None):
        loss_inputs = []

        def mse_loss(prediction, noise):
            loss_inputs.append((prediction, noise))
            return FakeTensor(dtype="float32", device=prediction.device)

        functional = types.SimpleNamespace(mse_loss=mse_loss)
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )
        load_dtypes = []
        saved = []

        class Loader:
            @classmethod
            def from_pretrained(cls, _root, **kwargs):
                load_dtypes.append(kwargs["torch_dtype"])
                return pipe

        def get_peft_model(network, _config):
            for parameter in network.parameters_list:
                parameter.requires_grad_(False)
            network.parameters_list.append(FakeParameter(dtype="bfloat16", requires_grad=True))
            return network

        def save_file(state, path, metadata=None):
            saved.append((state, path, metadata))

        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(DiffusionPipeline=Loader),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **_kwargs: object(),
                get_peft_model=get_peft_model,
                get_peft_model_state_dict=lambda network: {"adapter": network.parameters_list[-1].data},
                set_peft_model_state_dict=lambda *_args, **_kwargs: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(open=lambda _path: FakeImage(), Resampling=types.SimpleNamespace(LANCZOS=1)),
                ImageOps=types.SimpleNamespace(fit=lambda image, _size, method=None, centering=None: image.resize(_size, method)),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *_args, **_kwargs: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(load_file=lambda *_args, **_kwargs: {}, save_file=save_file),
        }
        if extra_modules:
            modules.update(extra_modules)
        data = {"dataset": {"entries": [{"path": f"image-{index}.png"} for index in range(dataset_count)]}}
        config = {"rank": 4, "steps": 2, "training_seed": 3}
        if config_extra:
            config.update(config_extra)
        paths = [entry["path"] for entry in data["dataset"]["entries"]]
        progress = []
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_dataset_images", return_value=paths), \
                mock.patch.object(images_worker, "emit_progress", side_effect=lambda *args: progress.append(args)):
            loss, info = images_worker._train_diffusion("request", data, config, "model", 2, Path("output.safetensors"), "new", None)
        return loss, info, load_dtypes, saved, loss_inputs

    def test_training_caches_on_cpu_and_uses_bfloat16_network_inputs(self):
        pipe = FakePipeline()
        torch = FakeTorch(total=48 * GIB)
        original_call = pipe.transformer.__call__

        def checked_call(noisy, _timestep, encoder_hidden_states=None, return_dict=False):
            self.assertEqual(pipe._execution_device, "cuda")
            self.assertEqual(pipe.vae.device, "cpu")
            self.assertEqual(pipe.text_encoder.device, "cpu")
            self.assertEqual(pipe.text_encoder_2.device, "cpu")
            self.assertEqual(noisy.device, "cuda")
            self.assertEqual(noisy.dtype, "bfloat16")
            self.assertEqual(encoder_hidden_states.device, "cuda")
            self.assertEqual(encoder_hidden_states.dtype, "bfloat16")
            return original_call(noisy, _timestep, encoder_hidden_states=encoder_hidden_states, return_dict=return_dict)

        pipe.transformer.__call__ = checked_call
        loss, info, load_dtypes, saved, _loss_inputs = self._run_training(pipe, torch)

        self.assertEqual(loss, 0.25)
        self.assertEqual(load_dtypes, ["bfloat16"])
        self.assertEqual(info["mode"], "staged")
        self.assertEqual(info["memory"], "on_demand")
        self.assertEqual(pipe.transformer.parameters_list[-1].dtype, "float32")
        self.assertTrue(saved)
        network_events = [event for event in pipe.events if event[0] == "transformer"]
        self.assertEqual(len(network_events), 2)
        self.assertTrue(all(device == "cuda" for _name, device in network_events))
        self.assertEqual(pipe.transformer.to_calls.count(("cuda", True)), 1)
        self.assertEqual(pipe.transformer.to_calls.count(("cpu", True)), 1)
        self.assertTrue(all(call[0] == "cpu" for call in pipe.vae.to_calls[-1:]))
        self.assertTrue(any(source == "cuda" and target == "cpu" and non_blocking for source, target, _before, _after, non_blocking in pipe.text_encoder.parameters_list[0].data.transfers))
        self.assertIn(("cuda", "cpu", "bfloat16", "bfloat16", True), pipe.sample_transfers)
        self.assertIn(("cpu", "cuda", "bfloat16", "bfloat16", True), pipe.sample_transfers)
        self.assertIn(("cuda", "cpu", "bfloat16", "bfloat16", True), pipe.embedding_transfers)
        self.assertIn(("cpu", "cuda", "bfloat16", "bfloat16", True), pipe.embedding_transfers)
        self.assertTrue(pipe.sample_pins)
        self.assertTrue(pipe.embedding_pins)

    def test_z_image_training_uses_list_embeddings_and_framed_latent_lists(self):
        pipe = FakePipeline(list_embeddings=True)
        torch = FakeTorch()
        original_call = pipe.transformer.__call__

        def checked_call(*args, **kwargs):
            self.assertEqual(pipe.vae.device, "cpu")
            self.assertEqual(pipe.text_encoder.device, "cpu")
            self.assertEqual(pipe.text_encoder_2.device, "cpu")
            return original_call(*args, **kwargs)

        pipe.transformer.__call__ = checked_call
        loss, info, _load_dtypes, saved, loss_inputs = self._run_training(pipe, torch)

        self.assertEqual(loss, 0.25)
        self.assertEqual(info["mode"], "staged")
        self.assertTrue(saved)
        self.assertEqual(len(pipe.transformer.model_calls), 2)
        for latents, _timestep, embeds, return_dict in pipe.transformer.model_calls:
            self.assertIsInstance(latents, list)
            self.assertEqual(len(latents), 1)
            self.assertEqual(latents[0].shape, (16, 1, 8, 8))
            self.assertEqual(latents[0].device, "cuda")
            self.assertEqual(latents[0].dtype, "bfloat16")
            self.assertIsInstance(embeds, list)
            self.assertEqual(len(embeds), 1)
            self.assertEqual(embeds[0].device, "cuda")
            self.assertEqual(embeds[0].dtype, "bfloat16")
            self.assertFalse(return_dict)
        self.assertTrue(all(prediction.shape == noise.shape == (1, 16, 8, 8) for prediction, noise in loss_inputs))
        self.assertTrue(pipe.sample_pins)
        self.assertTrue(pipe.embedding_pins)
        self.assertIn(("cpu", "cuda", "bfloat16", "bfloat16", True), pipe.embedding_transfers)

    def test_z_image_training_uses_flow_scheduler_without_add_noise(self):
        pipe = FakePipeline(list_embeddings=True)
        pipe.scheduler = FakeFlowScheduler()
        loss, _info, _load_dtypes, saved, loss_inputs = self._run_training(pipe, FakeTorch())
        self.assertEqual(loss, 0.25)
        self.assertTrue(saved)
        self.assertEqual(len(pipe.transformer.model_calls), 2)
        self.assertEqual(len(loss_inputs), 2)
        for _latents, timestep, _embeds, _return_dict in pipe.transformer.model_calls:
            self.assertEqual(timestep.shape, (1,))
            self.assertEqual(timestep.device, "cuda")
            self.assertTrue(0.0 < timestep.value < 1.0)
            self.assertNotEqual(timestep.value, round(timestep.value))
        self.assertTrue(all(target.device == "cuda" for _prediction, target in loss_inputs))


class TrainingMemoryControlTests(unittest.TestCase):
    def _run_training(self, pipe, torch, **kwargs):
        return TrainingStagingTests._run_training(self, pipe, torch, **kwargs)

    def test_gradient_checkpointing_enabled_by_default_and_disabled_on_request(self):
        pipe = FakePipeline()
        pipe.transformer.enable_gradient_checkpointing = mock.Mock()
        pipe.text_encoder.enable_gradient_checkpointing = mock.Mock()
        pipe.text_encoder_2.enable_gradient_checkpointing = mock.Mock()
        with mock.patch.object(images_worker, "detect_vram_mb", return_value=16 * 1024):
            _loss, info, _dtypes, _saved, _inputs = self._run_training(pipe, FakeTorch())
        pipe.transformer.enable_gradient_checkpointing.assert_called_once_with()

        high_vram_pipe = FakePipeline()
        high_vram_pipe.transformer.enable_gradient_checkpointing = mock.Mock()
        with mock.patch.object(images_worker, "detect_vram_mb", return_value=24 * 1024):
            _loss, high_info, _d, _s, _i = self._run_training(high_vram_pipe, FakeTorch())
        high_vram_pipe.transformer.enable_gradient_checkpointing.assert_not_called()
        self.assertNotIn("denoiser", high_info["gradient_checkpointing"])
        pipe.text_encoder.enable_gradient_checkpointing.assert_called_once_with()
        pipe.text_encoder_2.enable_gradient_checkpointing.assert_called_once_with()
        self.assertIn("denoiser", info["gradient_checkpointing"])

        disabled_pipe = FakePipeline()
        disabled_pipe.transformer.enable_gradient_checkpointing = mock.Mock()
        self._run_training(disabled_pipe, FakeTorch(), config_extra={"gradient_checkpointing": False})
        disabled_pipe.transformer.enable_gradient_checkpointing.assert_not_called()

    def test_adamw8bit_selected_when_bitsandbytes_is_installed(self):
        bnb_calls = []

        class FakeBnbAdamW:
            def __init__(self, params, lr=None):
                bnb_calls.append((list(params), lr))

            def step(self):
                return None

            def zero_grad(self, set_to_none=True):
                return None

        bnb_package = types.ModuleType("bitsandbytes")
        bnb_optim = types.ModuleType("bitsandbytes.optim")
        bnb_optim.AdamW8bit = FakeBnbAdamW
        bnb_package.optim = bnb_optim
        torch = FakeTorch()
        torch.optim.AdamW = mock.Mock(side_effect=AssertionError("8-bit optimizer must be used when installed"))
        pipe = FakePipeline()
        _loss, info, _d, _s, _i = self._run_training(
            pipe,
            torch,
            config_extra={"optimizer": "adamw8bit"},
            extra_modules={"bitsandbytes": bnb_package, "bitsandbytes.optim": bnb_optim},
        )
        self.assertEqual(len(bnb_calls), 1)
        self.assertEqual(info["optimizer"], "adamw8bit")
        self.assertEqual(info["latent_cache_budget_bytes"], images_worker.DEFAULT_LATENT_CACHE_BUDGET_MB * 1024 * 1024)

    def test_adamw8bit_falls_back_to_torch_adamw_with_note(self):
        adamw_instances = []

        class RecordingAdamW:
            def __init__(self, params, lr=None):
                adamw_instances.append((list(params), lr))

            def step(self):
                return None

            def zero_grad(self, set_to_none=True):
                return None

        torch = FakeTorch()
        torch.optim.AdamW = RecordingAdamW
        pipe = FakePipeline()
        config_extra = {"optimizer": "adamw8bit"}
        data = {"dataset": {"entries": [{"path": "image.png"}]}}
        config = {"rank": 4, "learning_rate": 5e-5, **config_extra}
        notes = []
        functional = types.SimpleNamespace(mse_loss=lambda p, n: FakeTensor(dtype="float32", device=p.device))
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )
        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(DiffusionPipeline=type("L", (), {"from_pretrained": classmethod(lambda cls, root, **kw: pipe)})()),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **kw: object(),
                get_peft_model=lambda net, cfg: net,
                get_peft_model_state_dict=lambda net: {"a": net.parameters_list[0].data},
                set_peft_model_state_dict=lambda *a, **k: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(open=lambda p: FakeImage(), Resampling=types.SimpleNamespace(LANCZOS=1)),
                ImageOps=types.SimpleNamespace(fit=lambda image, _size, method=None, centering=None: image.resize(_size, method)),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *a, **k: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(load_file=lambda *a, **k: {}, save_file=lambda *a, **k: None),
        }
        with mock.patch.dict(sys.modules, {**modules, "bitsandbytes": None, "bitsandbytes.optim": None}), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_dataset_images", return_value=["image.png"]), \
                mock.patch.object(images_worker, "emit_progress", side_effect=lambda *a: notes.append(a)):
            _loss, info = images_worker._train_diffusion("request", data, config, "model", 2, Path("out.safetensors"), "new", None)
        self.assertEqual(len(adamw_instances), 1)
        self.assertEqual(adamw_instances[0][1], 5e-5)
        self.assertEqual(info["optimizer"], "adamw")
        self.assertTrue(any("bitsandbytes" in str(args[3]) and "AdamW" in str(args[3]) for args in notes if len(args) > 3))

    def test_bounded_latent_cache_evicts_oldest_entries(self):
        pipe = FakePipeline()
        budget_mb = 0.0005
        _loss, info, _d, _s, _i = self._run_training(
            pipe, FakeTorch(), config_extra={"latent_cache_budget_mb": budget_mb}, dataset_count=6
        )
        self.assertEqual(info["latent_cache_budget_bytes"], int(budget_mb * 1024 * 1024))
        self.assertEqual(info["latent_cache_evictions"], 4)
        self.assertLessEqual(info["latent_cache_peak_bytes"], 2 * 256)

    def test_cuda_oom_maps_to_retryable_cuda_oom_failure_and_clears_caches(self):
        pipe = FakePipeline()
        torch = FakeTorch()
        torch.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})

        def explode(*_args, **_kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        pipe.transformer.forward = explode
        images_worker._PIPELINE_CACHE[("stale", "text_to_image", "bf16", "staged")] = object()
        functional = types.SimpleNamespace(mse_loss=lambda p, n: FakeTensor(dtype="float32"))
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )
        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(DiffusionPipeline=type("L", (), {"from_pretrained": classmethod(lambda cls, root, **kw: pipe)})()),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **kw: object(),
                get_peft_model=lambda net, cfg: net,
                get_peft_model_state_dict=lambda net: {"a": net.parameters_list[0].data},
                set_peft_model_state_dict=lambda *a, **k: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(open=lambda p: FakeImage(), Resampling=types.SimpleNamespace(LANCZOS=1)),
                ImageOps=types.SimpleNamespace(fit=lambda image, _size, method=None, centering=None: image.resize(_size, method)),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *a, **k: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(load_file=lambda *a, **k: {}, save_file=lambda *a, **k: None),
        }
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_dataset_images", return_value=["image.png"]), \
                mock.patch.object(images_worker, "emit_progress"):
            with self.assertRaises(images_worker.WorkerFailure) as raised:
                images_worker._train_diffusion("request", {"dataset": {}}, {"rank": 4}, "model", 2, Path("out.safetensors"), "new", None)
        self.assertEqual(raised.exception.code, "cuda_oom")
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(images_worker._PIPELINE_CACHE, {})
        self.assertGreater(torch.cuda.empty_calls, 0)


class PinnedBufferPoolTests(unittest.TestCase):
    def test_pool_recycles_released_buffers_keyed_by_size_and_dtype(self):
        pool = stage.PinnedBufferPool(max_bytes=10_000)
        source_a = FakeTensor(dtype="bfloat16")
        source_b = FakeTensor(dtype="bfloat16")
        buffer_a = pool.acquire(source_a)
        pool.release(buffer_a)
        allocated = pool.allocated_count

        buffer_b = pool.acquire(source_b)
        self.assertIs(buffer_b, buffer_a)
        self.assertEqual(pool.allocated_count, allocated)
        self.assertGreaterEqual(pool.reuse_count, 1)
        pool.release(buffer_b)

        other_dtype = pool.acquire(FakeTensor(dtype="float32"))
        self.assertIsNot(other_dtype, buffer_a)
        pool.release(other_dtype)
        self.assertGreaterEqual(pool.allocated_count, allocated + 1)

    def test_pool_does_not_collide_same_numel_different_shape_tensors(self):
        class ShapeCheckedTensor(FakeTensor):
            def copy_(self, source):
                if self.shape != source.shape:
                    raise RuntimeError(f"shape mismatch: {self.shape} vs {source.shape}")
                return super().copy_(source)

        pool = stage.PinnedBufferPool(max_bytes=10_000)
        source_a = ShapeCheckedTensor(shape=(256, 512), dtype="float32")
        source_b = ShapeCheckedTensor(shape=(512, 256), dtype="float32")
        self.assertEqual(source_a.nbytes, source_b.nbytes)

        buffer_a = pool.acquire(source_a)
        self.assertIsNotNone(buffer_a)
        self.assertEqual(buffer_a.shape, (256, 512))
        pool.release(buffer_a)

        buffer_b = pool.acquire(source_b)
        self.assertIsNotNone(buffer_b)
        self.assertIsNot(buffer_b, buffer_a)
        self.assertEqual(buffer_b.shape, (512, 256))
        pool.release(buffer_b)

        reused_a = pool.acquire(source_a)
        self.assertIs(reused_a, buffer_a)
        self.assertEqual(pool.reuse_count, 1)
        pool.release(reused_a)

    def test_pool_budget_and_max_buffers_are_bounded(self):
        pool = stage.PinnedBufferPool(max_bytes=200, max_buffers=2, max_idle_per_key=4)
        first = pool.acquire(FakeTensor())
        second = pool.acquire(FakeTensor())
        self.assertIsNotNone(first)
        self.assertIsNone(second, "second 128-byte buffer must exceed the 200-byte pool budget")
        self.assertIsNone(pool.acquire(FakeTensor()))
        pool.release(first)
        reused = pool.acquire(FakeTensor())
        self.assertIs(reused, first)
        self.assertEqual(pool.allocated_count, 1)
        pool.release(reused)
        pool.clear()
        self.assertEqual(pool.allocated_bytes, 0)

    def test_staging_reuses_pool_across_offload_cycles_without_repining(self):
        pipe = FakePipeline()
        torch = FakeTorch()
        pool = stage.PinnedBufferPool(max_bytes=1024 * 1024)
        with stage.ModelStaging(pipe, torch, pool=pool) as parking:
            for _ in range(4):
                parking.stage("transformer")
                self.assertIn("transformer", parking.staging_info()["pinned_components"])
                parking.offload("transformer")
                self.assertNotIn("transformer", parking.staging_info()["pinned_components"])
            allocated_after_cycles = pool.allocated_count
            self.assertEqual(allocated_after_cycles, 1)
            self.assertGreaterEqual(pool.reuse_count, 3)
        self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))

    def test_staged_offload_clears_cache_only_under_pressure_and_flush_is_explicit(self):
        pipe = FakePipeline()
        torch = FakeTorch()
        pool = stage.PinnedBufferPool()
        with stage.ModelStaging(pipe, torch, pool=pool) as parking:
            parking.stage("vae")
            self.assertEqual(torch.cuda.empty_calls, 0)
            parking.offload("vae")
            self.assertEqual(torch.cuda.empty_calls, 0)
            self.assertEqual(torch.cuda.sync_calls, 0)
            torch.cuda.free = 128 * 1024 * 1024
            parking.stage("vae")
            parking.offload("vae")
            self.assertEqual(torch.cuda.empty_calls, 1)
            self.assertEqual(torch.cuda.sync_calls, 1)
            parking.flush_cache()
            self.assertEqual(torch.cuda.empty_calls, 2)
        self.assertEqual(torch.cuda.empty_calls, 3)

    def test_routine_staged_steps_skip_cache_clears_without_memory_pressure(self):
        pipe = FakePipeline()
        timeline = []
        torch = FakeTorch(timeline=timeline)
        with stage.ModelStaging(pipe, torch) as parking:
            parking.stage("vae")
            parking.offload("vae")
            parking.stage("transformer")
            parking.offload("transformer")
            self.assertEqual(torch.cuda.empty_calls, 0)
            self.assertEqual(torch.cuda.sync_calls, 0)


class StageByStageHardeningTests(unittest.TestCase):
    def _record_moves(self, pipe, timeline):
        for name, component in list(pipe.components.items()):
            original_to = component.to

            def wrapped_to(device, non_blocking=False, _orig=original_to, _name=name):
                moved = _orig(device, non_blocking=non_blocking)
                timeline.append(("move", _name, device))
                return moved

            component.to = wrapped_to

    def _assert_sync_gc_cache_between(self, timeline, start, end):
        window = timeline[start:end]
        sync_positions = [i for i, event in enumerate(window) if event == ("cuda.synchronize",)]
        cache_positions = [i for i, event in enumerate(window) if event == ("cuda.empty_cache",)]
        self.assertTrue(sync_positions, f"missing synchronize in {window}")
        self.assertTrue(cache_positions, f"missing empty_cache in {window}")
        self.assertIn(("gc.collect",), window)
        self.assertLess(sync_positions[0], cache_positions[0])

    def test_generation_offloads_encoders_and_cache_before_denoiser_and_denoiser_before_vae(self):
        pipe = FakePipeline()
        timeline = []
        torch = FakeTorch(timeline=timeline)
        torch.cuda.free = 128 * 1024 * 1024
        self._record_moves(pipe, timeline)

        original_encode_prompt = pipe.encode_prompt
        original_decode = pipe.vae.decode
        original_transformer_forward = pipe.transformer.forward
        decode_devices = []
        encode_end_index = []

        def tracked_encode(*args, **kwargs):
            result = original_encode_prompt(*args, **kwargs)
            encode_end_index.append(len(timeline))
            timeline.append(("encode_prompt_done",))
            return result

        def tracked_decode(latent):
            decode_devices.append(pipe.devices())
            timeline.append(("vae_decode_start",))
            return original_decode(latent)

        def tracked_transformer_forward(*args, **kwargs):
            timeline.append(("transformer_forward", pipe.transformer.device))
            return original_transformer_forward(*args, **kwargs)

        pipe.encode_prompt = tracked_encode
        pipe.vae.decode = tracked_decode
        pipe.transformer.forward = tracked_transformer_forward

        original_gc = stage.gc.collect

        def tracked_gc():
            timeline.append(("gc.collect",))
            return original_gc()

        with mock.patch.object(stage.gc, "collect", side_effect=tracked_gc):
            with stage.ModelStaging(pipe, torch) as parking:
                pipe(prompt="hello", callback_on_step_end=lambda: {})
                self.assertEqual(parking.staging_info()["mode"], "staged")

        first_tr_cuda = next(i for i, e in enumerate(timeline) if e == ("move", "transformer", "cuda"))
        te_cuda_moves = [i for i, e in enumerate(timeline[:first_tr_cuda]) if e in (("move", "text_encoder", "cuda"), ("move", "text_encoder_2", "cuda"))]
        te_cpu_moves = [i for i, e in enumerate(timeline[:first_tr_cuda]) if e in (("move", "text_encoder", "cpu"), ("move", "text_encoder_2", "cpu"))]
        first_tr_cpu = next(i for i, e in enumerate(timeline) if e == ("move", "transformer", "cpu"))
        first_vae_cuda_after_tr = next(i for i, e in enumerate(timeline) if i > first_tr_cuda and e == ("move", "vae", "cuda"))
        decode_start = next(i for i, e in enumerate(timeline) if e == ("vae_decode_start",))

        self.assertTrue(te_cuda_moves and te_cpu_moves)
        self.assertLess(max(te_cpu_moves), first_tr_cuda)
        self.assertLess(encode_end_index[0], max(te_cpu_moves))
        self._assert_sync_gc_cache_between(timeline, max(te_cpu_moves), first_tr_cuda)

        self.assertLess(first_tr_cpu, first_vae_cuda_after_tr)
        self.assertLess(first_tr_cpu, decode_start)
        self._assert_sync_gc_cache_between(timeline, first_tr_cpu, first_vae_cuda_after_tr)

        self.assertTrue(decode_devices)
        for snapshot in decode_devices:
            self.assertEqual(snapshot["transformer"], "cpu")
            self.assertEqual(snapshot["text_encoder"], "cpu")
            self.assertEqual(snapshot["text_encoder_2"], "cpu")
            self.assertEqual(snapshot["vae"], "cuda")
        for _index, event in enumerate(timeline):
            if event[0] == "transformer_forward":
                self.assertEqual(event[1], "cuda")
        self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))
        self.assertEqual(timeline[-1], ("cuda.empty_cache",))
        self.assertEqual(timeline[-2], ("gc.collect",))
        self.assertEqual(timeline[-3], ("cuda.synchronize",))

    def test_cached_pipeline_reused_across_canvas_calls_does_not_keep_gpu_components(self):
        pipe = FakePipeline()
        torch = FakeTorch()
        images_worker.unload_pipelines()
        self.addCleanup(images_worker.unload_pipelines)
        loader = type("Loader", (), {"from_pretrained": classmethod(lambda cls, *_a, **_kw: pipe)})
        diffusers = types.SimpleNamespace(ZImagePipeline=loader, AutoPipelineForText2Image=None)
        with mock.patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_prepare_canvas_images", return_value=(None, None, 1024, 1024)), \
                mock.patch.object(images_worker, "runtime_info", return_value={}), \
                mock.patch.object(images_worker, "emit_progress"):
            first = images_worker._canvas_model_generate("req-1", {"prompt": "one"}, {}, "model")
            self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))
            second = images_worker._canvas_model_generate("req-2", {"prompt": "two"}, {}, "model")
            self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))
        self.assertEqual(first[3]["staging"]["mode"], "staged")
        self.assertEqual(second[3]["staging"]["mode"], "staged")
        self.assertEqual(len(images_worker._PIPELINE_CACHE), 1)
        self.assertGreater(torch.cuda.empty_calls, 0)

    def test_training_order_vae_encode_offload_encoders_then_transformer(self):
        pipe = FakePipeline()
        timeline = []
        torch = FakeTorch(timeline=timeline)
        torch.cuda.free = 128 * 1024 * 1024
        self._record_moves(pipe, timeline)

        original_vae_encode = pipe.vae.encode
        original_encode_prompt = pipe.encode_prompt
        original_transformer_forward = pipe.transformer.forward
        step_devices = []

        def tracked_vae_encode(*args, **kwargs):
            timeline.append(("vae_encode_start",))
            result = original_vae_encode(*args, **kwargs)
            timeline.append(("vae_encode_end",))
            return result

        def tracked_encode_prompt(*args, **kwargs):
            timeline.append(("encode_prompt_start",))
            result = original_encode_prompt(*args, **kwargs)
            timeline.append(("encode_prompt_end",))
            return result

        def tracked_forward(*args, **kwargs):
            step_devices.append(pipe.devices())
            timeline.append(("transformer_step",))
            return original_transformer_forward(*args, **kwargs)

        pipe.vae.encode = tracked_vae_encode
        pipe.encode_prompt = tracked_encode_prompt
        pipe.transformer.forward = tracked_forward

        original_gc = stage.gc.collect

        def tracked_gc():
            timeline.append(("gc.collect",))
            return original_gc()

        with mock.patch.object(stage.gc, "collect", side_effect=tracked_gc):
            TrainingStagingTests._run_training(self, pipe, torch, dataset_count=1)

        vae_encode_end = next(i for i, e in enumerate(timeline) if e == ("vae_encode_end",))
        vae_cpu = next(i for i, e in enumerate(timeline) if i > vae_encode_end and e == ("move", "vae", "cpu"))
        first_te_cuda = next(i for i, e in enumerate(timeline) if i > vae_cpu and e in (("move", "text_encoder", "cuda"), ("move", "text_encoder_2", "cuda")))
        encode_prompt_end = next(i for i, e in enumerate(timeline) if i > first_te_cuda and e == ("encode_prompt_end",))
        first_tr_cuda = next(i for i, e in enumerate(timeline) if i > encode_prompt_end and e == ("move", "transformer", "cuda"))
        te_cpu_moves = [
            i for i, e in enumerate(timeline[:first_tr_cuda])
            if i > encode_prompt_end and e in (("move", "text_encoder", "cpu"), ("move", "text_encoder_2", "cpu"))
        ]

        self.assertLess(vae_encode_end, vae_cpu)
        self.assertLess(vae_cpu, first_te_cuda)
        self._assert_sync_gc_cache_between(timeline, vae_cpu, first_te_cuda)
        self.assertTrue(te_cpu_moves)
        self._assert_sync_gc_cache_between(timeline, max(te_cpu_moves), first_tr_cuda)

        first_step = next(i for i, e in enumerate(timeline) if e == ("transformer_step",))
        self.assertLess(first_tr_cuda, first_step)
        self.assertTrue(step_devices)
        for snapshot in step_devices:
            self.assertEqual(snapshot["vae"], "cpu")
            self.assertEqual(snapshot["text_encoder"], "cpu")
            self.assertEqual(snapshot["text_encoder_2"], "cpu")
            self.assertEqual(snapshot["transformer"], "cuda")

    def test_resident_mode_and_explicit_staging_override(self):
        pipe = FakePipeline()
        torch = FakeTorch()
        with stage.ModelStaging(pipe, torch, mode="resident") as parking:
            self.assertEqual(parking.staging_info()["mode"], "resident")
            self.assertTrue(all(device == "cuda" for device in pipe.devices().values()))
            self.assertEqual(torch.cuda.empty_calls, 0)
        self.assertTrue(all(device == "cuda" for device in pipe.devices().values()))
        with stage.ModelStaging(pipe, torch, mode="resident") as second:
            self.assertTrue(all(device == "cuda" for device in pipe.devices().values()))
            self.assertEqual(second.staging_info()["mode"], "resident")
        self.assertTrue(all(device == "cuda" for device in pipe.devices().values()))
        self.assertEqual(torch.cuda.empty_calls, 0)
        self.assertEqual(stage.select_staging_mode(16 * GIB, 4 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(48 * GIB, 4 * GIB, override="resident"), "resident")

    def test_requirements_diffusers_includes_bitsandbytes(self):
        requirements = Path(__file__).resolve().parents[1] / "requirements-diffusers.txt"
        lines = [line.strip() for line in requirements.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]
        self.assertIn("torch<2.16", lines)
        bnb_lines = [line for line in lines if line.lower().startswith("bitsandbytes")]
        self.assertEqual(len(bnb_lines), 1)
        self.assertIn(">=0.45.0", bnb_lines[0])
        self.assertIn("<0.52", bnb_lines[0])


class TierTests(unittest.TestCase):
    def test_vram_tiers_and_fit(self):
        self.assertEqual(stage.select_staging_mode(12 * GIB, 4 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(16 * GIB, 4 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(24 * GIB, 18 * GIB), "resident")
        self.assertEqual(stage.select_staging_mode(24 * GIB, 20 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(32 * GIB, 20 * GIB), "resident")
        self.assertEqual(stage.select_staging_mode(48 * GIB, 40 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(24 * GIB, 18 * GIB, free_vram=16 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(None, 0), "staged")

    def test_environment_override(self):
        with mock.patch.dict(stage.os.environ, {"MEAIS_IMAGE_STAGING": "resident"}):
            self.assertEqual(stage.select_staging_mode(12 * GIB, 20 * GIB), "resident")
        with mock.patch.dict(stage.os.environ, {"MEAIS_IMAGE_STAGING": "staged"}):
            self.assertEqual(stage.select_staging_mode(48 * GIB, 1 * GIB), "staged")
        with mock.patch.dict(stage.os.environ, {"MEAIS_IMAGE_STAGING": "auto"}):
            self.assertEqual(stage.select_staging_mode(24 * GIB, 18 * GIB), "resident")
            self.assertEqual(stage.select_staging_mode(16 * GIB, 4 * GIB), "staged")


if __name__ == "__main__":
    unittest.main()
