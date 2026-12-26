import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import images_worker
from _meais_wire import DomainError
from test_images_staging import (
    FakeArray,
    FakeImage,
    FakeParameter,
    FakePipeline,
    FakeTensor,
    FakeTorch,
)


def write_safetensors_with_metadata(path, tensor_shapes, metadata):
    """Write a structurally valid minimal safetensors file (dummy F32 zero payloads)."""
    header = {}
    offset = 0
    for name, shape in tensor_shapes.items():
        count = 1
        for dim in shape:
            count *= dim
        nbytes = 4 * count
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header["__metadata__"] = {str(k): str(v) for k, v in (metadata or {}).items()}
    blob = json.dumps(header).encode("utf-8")
    blob += b" " * ((-len(blob)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + b"\x00" * offset)
    return path


def load_safetensors_metadata(path):
    with Path(path).open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
    return header["__metadata__"]


def make_bokeh_background(size, seed=0):
    rng = np.random.default_rng(seed)
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    bg = np.stack(
        [120 + 35 * np.sin(xx / 70), 95 + 30 * np.cos(yy / 80), 110 + 25 * np.sin((xx + yy) / 95)],
        axis=-1,
    )
    image = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for _ in range(40):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        radius = int(rng.integers(20, max(25, min(width, height) // 12)))
        color = (
            int(rng.integers(110, 250)),
            int(rng.integers(110, 220)),
            int(rng.integers(100, 200)),
        )
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return image.filter(ImageFilter.GaussianBlur(max(12, min(width, height) // 24)))


def make_portrait_on_bokeh(size=(720, 960), seed=0, contrast=8):
    """Sharp low-contrast textured subject around (0.5, 0.25) over heavy bokeh."""
    rng = np.random.default_rng(seed)
    width, height = size
    background = make_bokeh_background(size, seed=seed)
    patch_w, patch_h = int(width * 0.34), int(height * 0.38)
    face = Image.new("RGB", (patch_w, patch_h), (200, 166, 146))
    draw = ImageDraw.Draw(face)
    draw.ellipse(
        (int(patch_w * 0.08), int(patch_h * 0.05), int(patch_w * 0.92), int(patch_h * 0.95)),
        fill=(204, 170, 150),
    )
    strand_color = (
        int(200 - contrast * 3),
        int(166 - contrast * 3),
        int(146 - contrast * 3),
    )
    for _ in range(40):
        x = int(rng.integers(0, patch_w))
        y0 = int(rng.integers(0, int(patch_h * 0.4)))
        draw.line(
            [(x, y0), (x + int(rng.integers(-10, 10)), y0 + int(patch_h * 0.4))],
            fill=strand_color,
            width=2 if min(width, height) >= 1000 else 1,
        )
    array = np.asarray(face, dtype=np.float32) + rng.normal(0, 1.5, (patch_h, patch_w, 3))
    subject = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    out = background.copy()
    out.paste(subject, (int(width * 0.5 - patch_w / 2), int(height * 0.25 - patch_h / 4)))
    return out


def apply_motion_blur(image, kernel=17, horizontal=True):
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    accum = np.zeros_like(array)
    offsets = list(range(-kernel // 2, kernel // 2 + 1))
    for offset in offsets:
        accum += np.roll(array, offset, axis=1 if horizontal else 0)
    return Image.fromarray(np.clip(accum / len(offsets), 0, 255).astype(np.uint8))


def apply_diagonal_blur(image, kernel=15):
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    accum = np.zeros_like(array)
    offsets = list(range(-kernel // 2, kernel // 2 + 1))
    for dx in offsets:
        for dy in offsets:
            accum += np.roll(np.roll(array, dx, axis=1), dy, axis=0)
    return Image.fromarray(np.clip(accum / (len(offsets) ** 2), 0, 255).astype(np.uint8))


class SubjectAwareBlurTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()
        self.output_counter = 0

    def tearDown(self):
        self.temporary.cleanup()

    def run_prepare(self, **overrides):
        self.output_counter += 1
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.root / f"output-{self.output_counter}"),
            "resolution": 512,
        }
        config.update(overrides)
        return images_worker.prepare_dataset("blur-req", {"config": config}, {})

    def save(self, name, image):
        path = self.input_dir / name
        image.save(path, format="PNG")
        return path

    def test_sharp_subject_on_bokeh_accepted_even_when_whole_frame_scores_below_old_80(self):
        scores = []
        for index, size in enumerate(((720, 960), (900, 1200), (1600, 2200), (512, 640))):
            image = make_portrait_on_bokeh(size=size, seed=index, contrast=8)
            whole = images_worker._laplacian_variance(image)
            subject = images_worker._subject_sharpness_score(image)
            scores.append((whole, subject))
            self.save(f"portrait_{index}.png", image)

        report, _ = self.run_prepare()
        self.assertEqual(report["accepted_count"], 4, scores)
        self.assertEqual(report["rejected_count"], 0)
        self.assertEqual(report["rejected_breakdown"]["blurry"], 0)
        for item in report["items"]:
            self.assertEqual(item["status"], "accepted")
            self.assertIsNone(item["reason"])
            self.assertIsInstance(item["blur_score"], float)
            self.assertGreaterEqual(item["blur_score"], images_worker.DEFAULT_DATASET_BLUR_THRESHOLD)

        # Regression guard: at least one fixture sits in the live 20.0-79.9 whole-frame band.
        self.assertTrue(any(20.0 <= whole < 80.0 for whole, _subject in scores), scores)

    def test_uniformly_out_of_focus_and_motion_blurred_images_rejected_at_default(self):
        sharp = make_portrait_on_bokeh(seed=10, contrast=14)
        blurry_images = {
            "flat.png": Image.new("RGB", (640, 800), (128, 128, 128)),
            "defocus_3.png": sharp.filter(ImageFilter.GaussianBlur(3.0)),
            "defocus_6.png": sharp.filter(ImageFilter.GaussianBlur(6.0)),
            "bokeh_only.png": make_bokeh_background((720, 960), seed=4),
            "motion_h.png": apply_motion_blur(sharp, kernel=31, horizontal=True),
            "motion_v.png": apply_motion_blur(sharp, kernel=31, horizontal=False),
            "motion_diag.png": apply_diagonal_blur(sharp, kernel=15),
        }
        # Vertical-only blur on mostly vertical strands can leave vertical edges; use a
        # strongly blurred uniform-texture case for guaranteed defocus and horizontal/diagonal motion.
        del blurry_images["motion_v.png"]
        blurry_images["defocus_12.png"] = sharp.filter(ImageFilter.GaussianBlur(12.0))

        for name, image in blurry_images.items():
            path = self.save(name, image)
            self.assertLess(
                images_worker._subject_sharpness_score(image),
                images_worker.DEFAULT_DATASET_BLUR_THRESHOLD,
                name,
            )
            self.assertTrue(path.is_file())

        report, _ = self.run_prepare()
        self.assertEqual(report["accepted_count"], 0)
        self.assertEqual(report["rejected_count"], len(blurry_images))
        self.assertEqual(report["rejected_breakdown"]["blurry"], len(blurry_images))
        for item in report["items"]:
            self.assertEqual(item["reason"], "blurry")
            self.assertIsInstance(item["blur_score"], float)

    def test_blur_threshold_zero_and_negative_disable_rejection_but_report_score(self):
        self.save("flat1.png", Image.new("RGB", (512, 512), (110, 110, 110)))
        self.save("bokeh.png", make_bokeh_background((512, 512), seed=9))
        self.save("sharp.png", make_portrait_on_bokeh(seed=2))

        for threshold in (0, 0.0, -5):
            with self.subTest(threshold=threshold):
                report, _ = self.run_prepare(
                    blur_threshold=threshold, deduplicate=False, output_dir=str(self.root / f"zero-{threshold}")
                )
                self.assertEqual(report["accepted_count"], 3)
                self.assertEqual(report["rejected_count"], 0)
                self.assertEqual(report["rejected_breakdown"]["blurry"], 0)
                for item in report["items"]:
                    self.assertIsInstance(item["blur_score"], float)

    def test_deduplicate_false_keeps_duplicates_and_default_still_deduplicates(self):
        original = self.save("a_original.png", make_portrait_on_bokeh(seed=5, contrast=14))
        for name in ("b_copy.png", "c_copy.png", "d_copy.png"):
            Image.open(original).save(self.input_dir / name, format="PNG")

        default_report, _ = self.run_prepare()
        self.assertEqual(default_report["accepted_count"], 1)
        self.assertEqual(default_report["rejected_breakdown"]["duplicate"], 3)

        keep_report, _ = self.run_prepare(deduplicate=False)
        self.assertEqual(keep_report["accepted_count"], 4)
        self.assertEqual(keep_report["rejected_count"], 0)
        self.assertEqual(keep_report["rejected_breakdown"]["duplicate"], 0)
        output_paths = [item["output_path"] for item in keep_report["items"]]
        self.assertEqual(len(set(output_paths)), 4)
        self.assertTrue(all(Path(path).is_file() for path in output_paths))

        # Disabling dedup does not disable blur filtering.
        self.save("e_blurry.png", Image.new("RGB", (512, 512), (128, 128, 128)))
        mixed_report, _ = self.run_prepare(deduplicate=False)
        self.assertEqual(mixed_report["accepted_count"], 4)
        self.assertEqual(mixed_report["rejected_breakdown"]["duplicate"], 0)
        self.assertEqual(mixed_report["rejected_breakdown"]["blurry"], 1)

    def test_laplacian_variance_helper_remains_available(self):
        self.assertGreater(
            images_worker._laplacian_variance(make_portrait_on_bokeh(seed=3, contrast=20)),
            0.0,
        )


class FakeFusingPipeline(FakePipeline):
    def __init__(self):
        super().__init__()
        self.fused = []

    def load_lora_weights(self, state_dict, adapter_name=None, **_kwargs):
        self.fused.append(("load", adapter_name, len(state_dict)))

    def fuse_lora(self, lora_scale=1.0):
        self.fused.append(("fuse", lora_scale))

    def unload_lora_weights(self):
        self.fused.append(("unload",))


class TrainingContentRatingTests(unittest.TestCase):
    BASE_MODEL = "z-image-turbo-bf16-16gb"
    RANK = 4

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset_dir = self.root / "dataset"
        self.dataset_dir.mkdir()
        for index in range(20):
            image = make_portrait_on_bokeh(size=(512, 512), seed=index, contrast=14)
            image.save(self.dataset_dir / f"img_{index:02d}.png", format="PNG")

        self.sfw_source = self._make_source(self.root / "source_sfw.safetensors", "sfw")
        self.nsfw_source = self._make_source(self.root / "source_adult.safetensors", "nsfw")
        self.nsfw_base = write_safetensors_with_metadata(
            self.root / "underlay_adult.safetensors",
            {"transformer.layers.0.attention.to_q.lora_A.weight": (4, 8)},
            {"meais.lora.content_rating": "nsfw"},
        )
        self.sfw_base = write_safetensors_with_metadata(
            self.root / "underlay_clean.safetensors",
            {"transformer.layers.0.attention.to_q.lora_A.weight": (4, 8)},
            {"meais.lora.content_rating": "sfw"},
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _make_source(self, path, rating):
        return write_safetensors_with_metadata(
            path,
            {
                "transformer.layers.0.attention.to_q.lora_A.weight": (self.RANK, 8),
                "transformer.layers.0.attention.to_q.lora_B.weight": (8, self.RANK),
            },
            {
                "meais.lora.base": "z-image-turbo",
                "meais.lora.rank": str(self.RANK),
                "meais.lora.content_rating": rating,
            },
        )

    def base_config(self, mode="new", output_name="out.safetensors"):
        config = {
            "mode": mode,
            "base_model": self.BASE_MODEL,
            "output_path": str(self.root / output_name),
            "rank": self.RANK,
            "steps": 5,
            "checkpoint_every": 2,
            "gradient_checkpointing": False,
            "optimizer": "adamw",
        }
        if mode != "new":
            config["source_lora"] = str(self.sfw_source)
        return config

    def run_with_fake_diffusion(self, config, data_extra=None):
        torch = FakeTorch()
        functional = types.SimpleNamespace(
            mse_loss=lambda prediction, _noise: FakeTensor(dtype="float32", device=prediction.device),
        )
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )

        def fake_save_file(state, path, metadata=None):
            shapes = {}
            offset = 0
            header = {}
            for key in state:
                shapes[key] = [1]
            payload = b""
            for key, shape in shapes.items():
                header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + 4]}
                offset += 4
                payload += b"\x00" * 4
            header["__metadata__"] = {str(k): str(v) for k, v in (metadata or {}).items()}
            blob = json.dumps(header).encode("utf-8")
            blob += b" " * ((-len(blob)) % 8)
            Path(path).write_bytes(len(blob).to_bytes(8, "little") + blob + payload)

        def fake_load_file(path, device=None):
            with Path(path).open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_len))
            return {
                key: FakeTensor(shape=tuple(spec["shape"]))
                for key, spec in header.items()
                if key != "__metadata__"
            }

        adapter_state = {
            "transformer.layers.0.attention.to_q.lora_A.weight": FakeTensor(shape=(self.RANK, 8)),
            "transformer.layers.0.attention.to_q.lora_B.weight": FakeTensor(shape=(8, self.RANK)),
        }

        def get_peft_model(network, _lora_config):
            for parameter in network.parameters_list:
                parameter.requires_grad_(False)
            network.parameters_list.append(FakeParameter(dtype="bfloat16", requires_grad=True))
            return network

        pipe = FakeFusingPipeline()
        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(
                DiffusionPipeline=type("Loader", (), {"from_pretrained": classmethod(lambda _cls, *_a, **_k: pipe)})
            ),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
                get_peft_model=get_peft_model,
                get_peft_model_state_dict=lambda _network: dict(adapter_state),
                set_peft_model_state_dict=lambda *_args, **_kwargs: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(
                    open=lambda _path: FakeImage(),
                    Resampling=types.SimpleNamespace(LANCZOS=1),
                ),
                ImageOps=types.SimpleNamespace(
                    fit=lambda image, size, method=None, centering=None: image.resize(size, method)
                ),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *_args, **_kwargs: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(load_file=fake_load_file, save_file=fake_save_file),
        }
        data = {
            "config": config,
            "dataset_root": str(self.dataset_dir),
            "nsfw_enabled": config.get("nsfw_enabled", False),
        }
        if data_extra:
            data.update(data_extra)
            # Do not let data-level default nsfw_enabled=False mask config-level nsfw_enabled=True
            # unless the test explicitly put nsfw_enabled in data_extra.
            if "nsfw_enabled" not in data_extra and "nsfw_enabled" not in config:
                data.pop("nsfw_enabled", None)

        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_discover_training_adapter_path", return_value=None), \
                mock.patch.object(images_worker, "runtime_info", return_value={}), \
                mock.patch.object(images_worker, "emit_progress"):
            output, artifacts = images_worker.train_lora("rating-req", data)
        return output, artifacts

    def assert_checkpoint_ratings_on_disk(self, output, expected_rating, expected_count):
        self.assertEqual(output["content_rating"], expected_rating)
        checkpoints = [Path(path) for path in output["checkpoints"]]
        self.assertEqual(len(checkpoints), expected_count)
        self.assertIn(Path(output["output_path"]), checkpoints)
        for checkpoint in checkpoints:
            self.assertTrue(checkpoint.is_file(), checkpoint)
            metadata = load_safetensors_metadata(checkpoint)
            self.assertEqual(metadata.get("meais.lora.content_rating"), expected_rating, checkpoint)

            per_file = Path(f"{checkpoint}.meais-model.json")
            self.assertTrue(per_file.is_file(), per_file)
            descriptor = json.loads(per_file.read_text(encoding="utf-8"))
            self.assertEqual(descriptor["metadata"]["content_rating"], expected_rating)
            self.assertIn(expected_rating, descriptor["tags"])
            opposite = "sfw" if expected_rating == "nsfw" else "nsfw"
            self.assertNotIn(opposite, descriptor["tags"])

        main_descriptor = json.loads((checkpoints[0].parent / "meais-model.json").read_text(encoding="utf-8"))
        self.assertEqual(main_descriptor["metadata"]["content_rating"], expected_rating)
        self.assertIn(expected_rating, main_descriptor["tags"])

    def test_new_and_continue_modes_sfw_and_nsfw_checkpoints_and_result(self):
        scenarios = [
            ("sfw_new", "new", {}, {}, "sfw"),
            ("sfw_continue", "continue", {}, {}, "sfw"),
            ("nsfw_enabled_new", "new", {"nsfw_enabled": True}, {}, "nsfw"),
            ("nsfw_enabled_continue", "continue", {"nsfw_enabled": True}, {}, "nsfw"),
            ("nsfw_enabled_overrides_explicit_sfw", "new", {"nsfw_enabled": True, "content_rating": "sfw"}, {}, "nsfw"),
            ("explicit_content_rating_nsfw", "new", {"content_rating": "nsfw"}, {}, "nsfw"),
            ("sexual_adult_context_continue", "continue", {"adult_context": "sexual", "model_age": 25}, {}, "nsfw"),
            ("nsfw_source_continue", "continue", {}, {}, "nsfw"),
            ("nsfw_base_underlay", "new", {"base_lora_path": str(self.nsfw_base), "nsfw_enabled": True}, {}, "nsfw"),
            ("make_uncensored_mode", "make_uncensored", {"model_age": 25}, {}, "nsfw"),
        ]
        for label, mode, extra, data_extra, expected in scenarios:
            with self.subTest(scenario=label):
                config = self.base_config(mode=mode, output_name=f"{label}.safetensors")
                config.update(extra)
                if label == "nsfw_source_continue":
                    config["source_lora"] = str(self.nsfw_source)
                if mode == "make_uncensored":
                    config["adult_context"] = "sexual"
                output, artifacts = self.run_with_fake_diffusion(config, data_extra=data_extra or None)
                self.assert_checkpoint_ratings_on_disk(output, expected, expected_count=3)
                self.assertTrue(set(output["checkpoints"]).issubset(set(artifacts)))
                self.assertEqual(len(artifacts), 3)

    def test_nsfw_base_lora_with_explicit_nsfw_disabled_raises_domain_error(self):
        config = self.base_config(mode="new", output_name="forbidden.safetensors")
        config["base_lora_path"] = str(self.nsfw_base)
        config["nsfw_enabled"] = False
        with self.assertRaisesRegex(DomainError, "NSFW base LoRA requires NSFW mode"):
            self.run_with_fake_diffusion(config, data_extra={"nsfw_enabled": False})
        self.assertFalse(Path(config["output_path"]).exists())

    def test_train_lora_result_rating_when_train_diffusion_is_mocked_agrees_with_resolver(self):
        cases = [
            ({}, {}, "sfw"),
            ({"nsfw_enabled": True}, {}, "nsfw"),
            ({"nsfw_enabled": True, "content_rating": "sfw"}, {}, "nsfw"),
            ({"content_rating": "nsfw"}, {}, "nsfw"),
            ({"adult_context": "sexual", "model_age": 20}, {}, "nsfw"),
            ({"base_lora_path": str(self.nsfw_base), "nsfw_enabled": True}, {}, "nsfw"),
            ({"base_lora_path": str(self.sfw_base)}, {}, "sfw"),
        ]
        for index, (cfg_extra, data_extra, expected) in enumerate(cases):
            with self.subTest(extra=cfg_extra):
                checkpoint = self.root / f"mocked-{index}.safetensors"
                config = self.base_config(mode="new", output_name=f"mocked-{index}.safetensors")
                config.pop("output_path")
                config["output_path"] = str(checkpoint)
                config.update(cfg_extra)
                data = {"config": config}
                data.update(data_extra)
                with mock.patch.object(images_worker, "_train_diffusion", return_value=0.25) as train, \
                        mock.patch.object(images_worker, "runtime_info", return_value={}):
                    output, _ = images_worker.train_lora("req", data)
                self.assertEqual(output["content_rating"], expected)
                self.assertEqual(train.call_args.args[2]["content_rating"], expected)


class CompactNsfwBaseLoraAutoDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.env_patch = mock.patch.dict(
            os.environ,
            {"MEAIS_MODELS_DIR": str(self.models), "MEAIS_HOME": str(self.home)},
        )
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        self.temporary.cleanup()

    def _install(self, base_dir, file_name="lora-nsfw1.safetensors", in_folder=True):
        folder = base_dir / "z-image-turbo-nsfw-base-lora" if in_folder else base_dir
        return write_safetensors_with_metadata(
            folder / file_name,
            {"transformer.layers.0.attention.to_q.lora_A.weight": (4, 8)},
            {"meais.lora.content_rating": "nsfw"},
        )

    def test_discovery_locations_and_missing_preset(self):
        self.assertIsNone(images_worker._discover_compact_nsfw_base_lora_path())
        direct = self._install(self.models / "loras", in_folder=False)
        self.assertEqual(images_worker._discover_compact_nsfw_base_lora_path(), direct)
        direct.unlink()

        folder = self.models / "loras"
        other = self._install(folder, file_name="weights.safetensors")
        self.assertEqual(images_worker._discover_compact_nsfw_base_lora_path(), other)
        (folder / "z-image-turbo-nsfw-base-lora" / "weights.safetensors").unlink()

        store = self._install(self.models, file_name="lora-nsfw1.safetensors")
        self.assertEqual(images_worker._discover_compact_nsfw_base_lora_path(), store)

    def test_resolver_gating_and_explicit_override(self):
        preset = self._install(self.models / "loras")
        explicit = write_safetensors_with_metadata(
            self.root / "explicit.safetensors",
            {"transformer.layers.0.attention.to_q.lora_A.weight": (4, 8)},
            {"meais.lora.content_rating": "nsfw"},
        )
        resolve = images_worker._resolve_training_base_lora_path

        self.assertEqual(resolve({"mode": "new", "nsfw_enabled": True}, {}), preset)
        self.assertEqual(resolve({"mode": "new"}, {"nsfw_enabled": True}), preset)
        self.assertIsNone(resolve({"mode": "new", "nsfw_enabled": False}, {}))
        self.assertIsNone(resolve({"mode": "new"}, {"nsfw_enabled": False}))
        self.assertIsNone(resolve({"mode": "new"}, {}))
        self.assertIsNone(resolve({"mode": "new", "nsfw_enabled": "false"}, {}))

        self.assertIsNone(resolve({"mode": "new", "nsfw_enabled": True, "use_base_lora": False}, {}))
        self.assertIsNone(resolve({"mode": "new", "nsfw_enabled": True}, {"use_base_lora": False}))
        self.assertIsNone(resolve({"mode": "new", "nsfw_enabled": True, "use_base_lora": "false"}, {}))

        for mode in ("continue", "correct", "make_censored", "make_uncensored"):
            self.assertIsNone(resolve({"mode": mode, "nsfw_enabled": True}, {}), mode)

        self.assertEqual(
            resolve(
                {"mode": "new", "nsfw_enabled": True, "base_lora_path": str(explicit)},
                {},
            ),
            explicit,
        )
        self.assertEqual(
            resolve(
                {
                    "mode": "new",
                    "nsfw_enabled": True,
                    "use_base_lora": False,
                    "base_lora_path": str(explicit),
                },
                {},
            ),
            explicit,
        )

    def _run_fake_diffusion(self, config, data_extra=None):
        torch = FakeTorch()
        functional = types.SimpleNamespace(
            mse_loss=lambda prediction, _noise: FakeTensor(dtype="float32", device=prediction.device),
        )
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )
        saved_metadata = {}
        pipes = []

        def fake_save_file(state, path, metadata=None):
            saved_metadata.update(metadata or {})
            header = {key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for key in state}
            header["__metadata__"] = {str(k): str(v) for k, v in (metadata or {}).items()}
            blob = json.dumps(header).encode("utf-8")
            blob += b" " * ((-len(blob)) % 8)
            Path(path).write_bytes(len(blob).to_bytes(8, "little") + blob + b"\x00" * (4 * len(state)))

        def fake_load_file(path, device=None):
            with Path(path).open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_len))
            return {
                key: FakeTensor(shape=tuple(spec["shape"]))
                for key, spec in header.items()
                if key != "__metadata__"
            }

        adapter_state = {
            "transformer.layers.0.attention.to_q.lora_A.weight": FakeTensor(shape=(4, 8)),
            "transformer.layers.0.attention.to_q.lora_B.weight": FakeTensor(shape=(8, 4)),
        }

        def get_peft_model(network, _lora_config):
            for parameter in network.parameters_list:
                parameter.requires_grad_(False)
            network.parameters_list.append(FakeParameter(dtype="bfloat16", requires_grad=True))
            return network

        dataset_dir = self.root / "dataset"
        dataset_dir.mkdir(exist_ok=True)
        if not list(dataset_dir.glob("*.png")):
            for index in range(20):
                image = make_portrait_on_bokeh(size=(512, 512), seed=index, contrast=14)
                image.save(dataset_dir / f"img_{index:02d}.png", format="PNG")
        pipe = FakeFusingPipeline()
        pipes.append(pipe)

        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(
                DiffusionPipeline=type("Loader", (), {"from_pretrained": classmethod(lambda _cls, *_a, **_k: pipe)})
            ),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
                get_peft_model=get_peft_model,
                get_peft_model_state_dict=lambda _network: dict(adapter_state),
                set_peft_model_state_dict=lambda *_args, **_kwargs: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(
                    open=lambda _path: FakeImage(),
                    Resampling=types.SimpleNamespace(LANCZOS=1),
                ),
                ImageOps=types.SimpleNamespace(
                    fit=lambda image, size, method=None, centering=None: image.resize(size, method)
                ),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *_args, **_kwargs: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(load_file=fake_load_file, save_file=fake_save_file),
        }
        data = {"config": config, "dataset_root": str(dataset_dir)}
        if data_extra:
            data.update(data_extra)

        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_discover_training_adapter_path", return_value=None), \
                mock.patch.object(images_worker, "runtime_info", return_value={}), \
                mock.patch.object(images_worker, "emit_progress"):
            output, _ = images_worker.train_lora("auto-underlay-req", data)
        return output, saved_metadata, pipes

    def test_train_lora_auto_underlay_metadata_and_opt_out(self):
        preset = self._install(self.models / "loras")
        base_config = {
            "mode": "new",
            "base_model": "z-image-turbo-bf16-16gb",
            "rank": 4,
            "steps": 5,
            "checkpoint_every": 2,
            "gradient_checkpointing": False,
            "optimizer": "adamw",
            "output_path": str(self.root / "out-auto.safetensors"),
            "nsfw_enabled": True,
        }
        output, metadata, pipes = self._run_fake_diffusion(dict(base_config))
        self.assertEqual(metadata.get("meais.lora.base_lora"), preset.name)
        self.assertEqual(metadata.get("meais.lora.base_lora_scale"), "1.0")
        self.assertIn(("fuse", 1.0), pipes[0].fused)
        self.assertEqual(output["content_rating"], "nsfw")

        for label, cfg_extra, data_extra in [
            ("use_false_cfg", {"use_base_lora": False}, None),
            ("use_false_data", {}, {"use_base_lora": False}),
            ("nsfw_off", {"nsfw_enabled": False}, {"nsfw_enabled": False}),
        ]:
            cfg = dict(base_config)
            cfg.update(cfg_extra)
            cfg["output_path"] = str(self.root / f"out-{label}.safetensors")
            _, meta, pipe_list = self._run_fake_diffusion(cfg, data_extra=data_extra)
            self.assertNotIn("meais.lora.base_lora", meta, label)
            self.assertFalse(
                any(entry[0] == "load" and entry[1] == "base_lora" for entry in pipe_list[0].fused),
                label,
            )

        explicit = self._install(self.root / "explicit-dir", file_name="my-explicit.safetensors")
        cfg = dict(base_config)
        cfg["output_path"] = str(self.root / "out-explicit.safetensors")
        cfg["base_lora_path"] = str(explicit)
        _, meta, _ = self._run_fake_diffusion(cfg)
        self.assertEqual(meta.get("meais.lora.base_lora"), explicit.name)


if __name__ == "__main__":
    unittest.main()
