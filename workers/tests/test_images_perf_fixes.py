import builtins
import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _meais_stage as stage
import images_worker

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None


class AdaptiveVaeAndStagingTests(unittest.TestCase):
    def test_vae_compression_disabled_by_default_on_24gb_and_above(self):
        for vram in (16384, 24 * 1024, 32 * 1024, None):
            plan = images_worker.plan_low_vram(vram, {}, {}, 1024, 1024)
            self.assertEqual(plan["vae_tiling"], vram != 24 * 1024 and vram != 32 * 1024)
        high = images_worker.plan_low_vram(24 * 1024, {}, {}, 1024, 1024)
        self.assertFalse(high["vae_tiling"])
        self.assertFalse(high["vae_slicing"])
        self.assertFalse(high["cleanup_cache"])
        mid = images_worker.plan_low_vram(16 * 1024, {}, {}, 1024, 1024)
        self.assertTrue(mid["vae_tiling"])
        self.assertTrue(mid["vae_slicing"])
        override = images_worker.plan_low_vram(24 * 1024, {"vae_tiling": True}, {}, 1024, 1024)
        self.assertTrue(override["vae_tiling"])

        pipe = types.SimpleNamespace(enable_vae_tiling=mock.Mock(), enable_vae_slicing=mock.Mock())
        images_worker._apply_vae_memory_options(pipe, {}, {}, vram_mb=32 * 1024)
        pipe.enable_vae_tiling.assert_not_called()
        pipe.enable_vae_slicing.assert_not_called()
        images_worker._apply_vae_memory_options(pipe, {}, {}, vram_mb=16 * 1024)
        pipe.enable_vae_tiling.assert_called_once_with()
        pipe.enable_vae_slicing.assert_called_once_with()

    def test_resident_staging_uses_free_vram_budget(self):
        GIB = stage.GIB
        self.assertEqual(stage.select_staging_mode(24 * GIB, 18 * GIB), "resident")
        self.assertEqual(stage.select_staging_mode(24 * GIB, 18 * GIB, free_vram=12 * GIB), "staged")
        self.assertEqual(stage.select_staging_mode(32 * GIB, 20 * GIB), "resident")
        self.assertEqual(stage.select_staging_mode(16 * GIB, 8 * GIB), "staged")


class PersistentModelCacheTests(unittest.TestCase):
    def tearDown(self):
        images_worker.unload_pipelines()

    def test_age_model_caches_onnx_session_without_importing_torch(self):
        fake_ort = types.SimpleNamespace()

        class FakeSession:
            def __init__(self, path, providers=None):
                self.path = path
                self.providers = providers

            def get_providers(self):
                return ["CPUExecutionProvider"]

        fake_ort.InferenceSession = mock.Mock(side_effect=lambda path, providers=None: FakeSession(path, providers))
        fake_ort.get_available_providers = mock.Mock(return_value=["CPUExecutionProvider"])

        real_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("age model loading must not import torch")
            return real_import(name, *args, **kwargs)

        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_onnxruntime", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("age.onnx")]), \
                mock.patch.object(images_worker, "has_cuda", side_effect=AssertionError("torch probe called")), \
                mock.patch.object(builtins, "__import__", side_effect=guarded_import):
            first = images_worker._age_model({}, {})
            second = images_worker._age_model({}, {})
            self.assertIs(first, second)
            self.assertEqual(fake_ort.InferenceSession.call_count, 1)
            self.assertEqual(first[1], "CPUExecutionProvider")

    def test_caption_model_caches_vlm_until_unload(self):
        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            cuda=types.SimpleNamespace(empty_cache=lambda: None, is_available=lambda: False),
        )
        fake_model = mock.Mock()
        fake_model.to.return_value = fake_model
        fake_model.eval.return_value = fake_model
        loader = mock.Mock(return_value=fake_model)
        fake_transformers = types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: object()),
            AutoModelForImageTextToText=types.SimpleNamespace(from_pretrained=loader),
            AutoModelForVision2Seq=None,
            AutoModel=None,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("vlm.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("vlm")):
            first = images_worker._caption_model({}, {})
            second = images_worker._caption_model({}, {})
            self.assertIs(first, second)
            self.assertEqual(loader.call_count, 1)
            images_worker.unload_pipelines()
            images_worker._caption_model({}, {})
            self.assertEqual(loader.call_count, 2)

    def test_pipeline_mode_switch_uses_from_pipe_without_reloading_base(self):
        base = types.SimpleNamespace(name="base")
        derived = types.SimpleNamespace(name="img2img")
        from_pipe = mock.Mock(return_value=derived)

        class Img2ImgAuto:
            pass

        Img2ImgAuto.from_pipe = staticmethod(from_pipe)
        fake_diffusers = types.SimpleNamespace(
            ZImagePipeline=None,
            AutoPipelineForText2Image=None,
            AutoPipelineForImage2Image=Img2ImgAuto,
        )
        images_worker.unload_pipelines()
        with mock.patch.dict(sys.modules, {"diffusers": fake_diffusers}), \
                mock.patch.object(images_worker, "_load_diffusion_pipeline", return_value=base) as loader:
            first = images_worker._cached_diffusion_pipeline("m", "text_to_image", {})
            second = images_worker._cached_diffusion_pipeline("m", "img2img", {})
            third = images_worker._cached_diffusion_pipeline("m", "img2img", {})
            back = images_worker._cached_diffusion_pipeline("m", "text_to_image", {})
        self.assertIs(first, base)
        self.assertIs(second, derived)
        self.assertIs(third, derived)
        self.assertIs(back, base)
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(from_pipe.call_count, 1)


class LatentSpillCacheTests(unittest.TestCase):
    def test_spill_cache_never_drops_samples_and_reads_them_back(self):
        store = {}
        fake_torch = types.SimpleNamespace(
            save=lambda item, path: store.__setitem__(path, item),
            load=lambda path, **_kw: store[path],
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            cache = images_worker.LatentRamCache(budget_bytes=1000, spill_to_disk=True)
            expected = []
            for index in range(6):
                item = (f"latent-{index}", f"embed-{index}")
                expected.append(item)
                cache.add(item, 400)
            self.assertEqual(len(cache), 6)
            self.assertEqual(cache.evictions, 4)
            self.assertLessEqual(cache.total_bytes, 1000)
            for _epoch in range(3):
                for index in range(6):
                    self.assertEqual(cache[index], expected[index])


@unittest.skipUnless(HAS_TORCH, "torch and safetensors are required")
class StreamingMergeTests(unittest.TestCase):
    def test_merge_streams_in_bf16_fp16_and_rejects_fp32(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            paths = []
            for idx in (1, 2):
                tensors = {}
                for layer in range(4):
                    tensors[f"transformer.l{layer}.lora_A.weight"] = torch.randn(2, 16, dtype=torch.bfloat16)
                    tensors[f"transformer.l{layer}.lora_B.weight"] = torch.randn(16, 2, dtype=torch.bfloat16)
                path = tmp / f"in{idx}.safetensors"
                save_file(tensors, str(path))
                paths.append(path)

            seen_dtypes = []
            real_svd = torch.linalg.svd

            def recording_svd(tensor, *args, **kwargs):
                seen_dtypes.append(tensor.dtype)
                return real_svd(tensor, *args, **kwargs)

            for dtype_name, out_dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
                out = tmp / f"merged_{dtype_name}.safetensors"
                with mock.patch.object(torch.linalg, "svd", side_effect=recording_svd):
                    result = images_worker.merge_lora(
                        "req",
                        {"loras": [{"path": str(p)} for p in paths], "output_path": str(out), "rank": 4, "dtype": dtype_name},
                    )
                self.assertEqual(result["layers"], 4)
                self.assertEqual(len(seen_dtypes), 4)
                self.assertTrue(all(dtype in (out_dtype, torch.float64) for dtype in seen_dtypes))
                self.assertNotIn(torch.float32, seen_dtypes)
                seen_dtypes.clear()
                saved = load_file(str(out), device="cpu")
                self.assertTrue(all(t.dtype == out_dtype for t in saved.values()))

            with self.assertRaises(images_worker.InvalidRequest):
                images_worker.merge_lora(
                    "req",
                    {"loras": [{"path": str(p)} for p in paths], "output_path": str(tmp / "bad.safetensors"), "dtype": "fp32"},
                )


if __name__ == "__main__":
    unittest.main()
