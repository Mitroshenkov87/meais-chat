import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images_worker
from _meais_wire import DomainError, InvalidRequest


TRIGGER = "sks_person"
SFW_FORBIDDEN = (
    "nude", "naked", "unclothed", "nsfw", "topless", "nipples", "lingerie", "bikini", "underwear",
)


def make_pattern_image(size, base_rgb, seed=0, accent_rgb=(15, 25, 40)):
    rng = np.random.default_rng(seed)
    height, width = size[1], size[0]
    image = Image.new("RGB", (width, height), base_rgb)
    draw = ImageDraw.Draw(image)
    step = 24
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=accent_rgb, width=2)
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=accent_rgb, width=2)
    for _ in range(6):
        x0 = int(rng.integers(0, max(1, width - 40)))
        y0 = int(rng.integers(0, max(1, height - 40)))
        draw.rectangle((x0, y0, min(width - 1, x0 + 25), min(height - 1, y0 + 25)), fill=accent_rgb)
    return image


def save_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path


class AutoDatasetWizardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def run_wizard(self, **overrides):
        config = {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.root / f"output-{len(list(self.root.glob('output-*')))}"),
        }
        config.update(overrides)
        return images_worker.prepare_dataset("request-wizard", {"config": config}, {})

    def test_filtering_breakdown_items_and_report_schema(self):
        accepted_source = save_png(
            self.input_dir / "a_sharp_clothed.png",
            make_pattern_image((512, 512), (40, 70, 140), seed=1),
        )
        save_png(self.input_dir / "b_blurry.png", Image.new("RGB", (512, 512), (128, 128, 128)))
        save_png(self.input_dir / "c_low_res.png", make_pattern_image((200, 400), (40, 70, 140), seed=2))
        (self.input_dir / "d_corrupt.png").write_bytes(b"this is not a png")
        Image.open(accepted_source).save(self.input_dir / "e_duplicate.png", format="PNG")
        (self.input_dir / "notes.txt").write_text("ignored non-image file", encoding="utf-8")

        data, artifacts = self.run_wizard(resolution=512, trigger_token="hero_token", nsfw_enabled=False)

        self.assertEqual(data["total_scanned"], 5)
        self.assertEqual(data["accepted_count"], 1)
        self.assertEqual(data["rejected_count"], 4)
        self.assertEqual(data["rejected_breakdown"], {
            "blurry": 1, "duplicate": 1, "low_res": 1, "corrupt": 1, "outlier_face": 0,
        })
        self.assertEqual(sum(data["clothing_breakdown"].values()), 1)
        self.assertEqual(data["resolution"], 512)
        self.assertEqual(data["trigger_token"], "hero_token")
        self.assertIs(data["nsfw_enabled"], False)

        report_on_disk = json.loads(Path(data["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(report_on_disk, data)
        self.assertEqual(Path(data["output_dir"]), Path(report_on_disk["report_path"]).parent)
        self.assertIn(data["report_path"], artifacts)
        for artifact in artifacts:
            self.assertTrue(Path(artifact).is_file(), artifact)

        by_name = {Path(item["source_path"]).name: item for item in data["items"]}
        self.assertEqual(by_name["a_sharp_clothed.png"]["status"], "accepted")
        self.assertIsNone(by_name["a_sharp_clothed.png"]["reason"])
        for name, expected_reason in (
            ("b_blurry.png", "blurry"),
            ("c_low_res.png", "low_res"),
            ("d_corrupt.png", "corrupt"),
            ("e_duplicate.png", "duplicate"),
        ):
            item = by_name[name]
            self.assertEqual(item["status"], "rejected")
            self.assertEqual(item["reason"], expected_reason)
            self.assertIsNone(item["output_path"])
            self.assertFalse((Path(data["output_dir"]) / f"{Path(name).stem}.png").exists())

        accepted_item = by_name["a_sharp_clothed.png"]
        self.assertTrue(accepted_item["caption"].startswith("hero_token"))
        self.assertEqual(Path(accepted_item["caption_path"]).read_text(encoding="utf-8"), accepted_item["caption"])
        self.assertIsInstance(accepted_item["blur_score"], float)
        self.assertGreaterEqual(accepted_item["blur_score"], 80.0)

        required_item_keys = {
            "source_path", "output_path", "caption_path", "caption", "status",
            "reason", "blur_score", "clothing_state",
        }
        for item in data["items"]:
            self.assertEqual(set(item), required_item_keys)

    def test_head_preserving_crop_at_supported_resolutions_and_stem_collision(self):
        portrait = Image.new("RGB", (600, 900), (30, 40, 80))
        draw = ImageDraw.Draw(portrait)
        draw.rectangle((0, 0, 599, 160), fill=(245, 245, 245))
        for y in range(180, 900, 30):
            draw.line([(0, y), (599, y)], fill=(230, 180, 60), width=4)
        save_png(self.input_dir / "shared.png", portrait)
        second = make_pattern_image((700, 700), (50, 90, 130), seed=77)
        second.save(self.input_dir / "shared.jpg", format="JPEG", quality=95)

        for resolution in (512, 768, 1024):
            with self.subTest(resolution=resolution):
                output_dir = self.root / f"crop-{resolution}"
                data, _ = images_worker.prepare_dataset("req", {
                    "input_dir": str(self.input_dir),
                    "output_dir": str(output_dir),
                    "resolution": resolution,
                    "dedup_threshold": 0,
                })
                self.assertEqual(data["accepted_count"], 2)
                self.assertEqual(data["rejected_count"], 0)
                output_paths = [Path(item["output_path"]) for item in data["items"]]
                self.assertEqual(len({p.name for p in output_paths}), 2)
                for item, path in zip(data["items"], output_paths):
                    self.assertEqual(path.suffix, ".png")
                    with Image.open(path) as cropped:
                        self.assertEqual(cropped.size, (resolution, resolution))
                        self.assertEqual(cropped.format, "PNG")
                    self.assertTrue(Path(item["caption_path"]).is_file())

                portrait_item = next(i for i in data["items"] if i["source_path"].endswith("shared.png"))
                with Image.open(portrait_item["output_path"]) as cropped:
                    expected = ImageOps.fit(
                        portrait.convert("RGB"), (resolution, resolution),
                        method=Image.Resampling.LANCZOS, centering=(0.5, 0.25),
                    )
                    np.testing.assert_array_equal(np.asarray(cropped), np.asarray(expected))
                    top_band = np.asarray(cropped, dtype=np.float32)[: resolution // 8]
                    self.assertGreater(float(top_band.mean()), 120.0)

    def test_clothing_priority_sidecar_over_filename_and_filename_over_skin(self):
        skin_image = make_pattern_image((512, 512), (222, 172, 142), seed=10, accent_rgb=(120, 70, 50))
        blue_image = make_pattern_image((512, 512), (35, 60, 120), seed=11, accent_rgb=(15, 20, 30))

        sidecar_wins = save_png(self.input_dir / "01_nude_named.png", blue_image)
        sidecar_wins.with_suffix(".txt").write_text("wearing a jacket, studio portrait", encoding="utf-8")

        filename_wins = save_png(self.input_dir / "02_clothed_named.png", skin_image)
        save_png(self.input_dir / "03_nude_named.png", make_pattern_image((512, 512), (35, 60, 120), seed=12, accent_rgb=(15, 20, 30)))
        save_png(self.input_dir / "04_bikini_named.png", make_pattern_image((512, 512), (35, 60, 120), seed=13, accent_rgb=(15, 20, 30)))

        data, _ = self.run_wizard(nsfw_enabled=True, dedup_threshold=0)
        states = {Path(i["source_path"]).name: i["clothing_state"] for i in data["items"]}
        self.assertEqual(states["01_nude_named.png"], "clothed")
        self.assertEqual(states["02_clothed_named.png"], "clothed")
        self.assertEqual(states["03_nude_named.png"], "unclothed")
        self.assertEqual(states["04_bikini_named.png"], "partial")

        heuristic_skin = save_png(
            self.input_dir / "05_plain.png",
            make_pattern_image((512, 512), (224, 174, 144), seed=20, accent_rgb=(190, 135, 110)),
        )
        self.assertIsNotNone(heuristic_skin)
        data, _ = self.run_wizard(nsfw_enabled=True, dedup_threshold=0, output_dir=str(self.root / "heuristic-out"))
        heuristic_item = next(i for i in data["items"] if i["source_path"].endswith("05_plain.png"))
        self.assertEqual(heuristic_item["clothing_state"], "unclothed")

    def test_sfw_captions_never_contain_explicit_terms_and_nsfw_can(self):
        skin = make_pattern_image((512, 512), (224, 172, 140), seed=30, accent_rgb=(180, 125, 100))
        save_png(self.input_dir / "nude_portrait.png", skin)
        partial = save_png(
            self.input_dir / "lingerie_portrait.png",
            make_pattern_image((512, 512), (224, 172, 140), seed=32, accent_rgb=(180, 125, 100)),
        )
        partial.with_suffix(".txt").write_text("lingerie, studio lighting", encoding="utf-8")
        save_png(self.input_dir / "shirt_portrait.png", make_pattern_image((512, 512), (45, 80, 130), seed=31))

        sfw_data, _ = self.run_wizard(nsfw_enabled=False, trigger_token="my_trigger", dedup_threshold=0)
        self.assertIs(sfw_data["nsfw_enabled"], False)
        for item in sfw_data["items"]:
            self.assertEqual(item["status"], "accepted")
            self.assertTrue(item["caption"].startswith("my_trigger"), item["caption"])
            lowered = item["caption"].lower()
            for term in SFW_FORBIDDEN:
                self.assertNotIn(term, lowered, item["caption"])
            self.assertIn("portrait", lowered)

        sfw_states = {Path(i["source_path"]).name: i["clothing_state"] for i in sfw_data["items"]}
        self.assertEqual(sfw_states["nude_portrait.png"], "unclothed")
        self.assertEqual(sfw_states["lingerie_portrait.png"], "partial")
        self.assertEqual(sfw_states["shirt_portrait.png"], "clothed")
        self.assertEqual(sfw_data["clothing_breakdown"]["unclothed"], 1)
        self.assertEqual(sfw_data["clothing_breakdown"]["partial"], 1)
        self.assertEqual(sfw_data["clothing_breakdown"]["clothed"], 1)

        nsfw_data, _ = self.run_wizard(nsfw_enabled=True, trigger_token="my_trigger", dedup_threshold=0)
        nsfw_captions = {Path(i["source_path"]).name: i["caption"].lower() for i in nsfw_data["items"]}
        self.assertIn("unclothed", nsfw_captions["nude_portrait.png"])
        self.assertIn("lingerie", nsfw_captions["lingerie_portrait.png"])
        for caption in nsfw_captions.values():
            self.assertTrue(caption.startswith("my_trigger"))

    def test_missing_and_unloadable_captioner_fall_back_deterministically(self):
        source = save_png(self.input_dir / "clothed_person.png", make_pattern_image((512, 512), (40, 80, 120), seed=40))
        source.with_suffix(".txt").write_text("jacket, city background, golden hour lighting", encoding="utf-8")

        first, _ = self.run_wizard(captioner_model_path=str(self.root / "does-not-exist"))
        self.assertEqual(first["accepted_count"], 1)
        with mock.patch.object(images_worker, "_load_dataset_captioner", return_value=None):
            second, _ = self.run_wizard(captioner_model_path=str(self.root))
        self.assertEqual(first["items"][0]["caption"], second["items"][0]["caption"])
        self.assertTrue(first["items"][0]["caption"].startswith(TRIGGER))

    def test_vlm_without_clothing_state_falls_through_to_sidecar_filename_and_skin(self):
        sidecar_image = save_png(
            self.input_dir / "01_plain.png",
            make_pattern_image((512, 512), (40, 80, 120), seed=71),
        )
        sidecar_image.with_suffix(".txt").write_text("jacket, rainy street background, neon lighting", encoding="utf-8")
        save_png(
            self.input_dir / "02_unclothed_filename.png",
            make_pattern_image((512, 512), (40, 80, 120), seed=72),
        )
        save_png(
            self.input_dir / "03_skin_only.png",
            make_pattern_image((512, 512), (224, 172, 140), seed=73, accent_rgb=(190, 135, 110)),
        )
        explicit_vlm_image = save_png(
            self.input_dir / "04_jacket.png",
            make_pattern_image((512, 512), (40, 80, 120), seed=74),
        )
        explicit_vlm_image.with_suffix(".txt").write_text("nude, nude beach", encoding="utf-8")

        captioner = lambda _image: "golden hour lighting, urban rooftop background"
        with mock.patch.object(images_worker, "_load_dataset_captioner", return_value=captioner):
            data, _ = self.run_wizard(nsfw_enabled=False, trigger_token="vlm_tok", dedup_threshold=0)

        items = {Path(i["source_path"]).name: i for i in data["items"]}
        self.assertEqual(items["01_plain.png"]["clothing_state"], "clothed")
        self.assertIn("jacket", items["01_plain.png"]["caption"])
        self.assertIn("rainy street background", items["01_plain.png"]["caption"])
        self.assertIn("neon lighting", items["01_plain.png"]["caption"])

        self.assertEqual(items["02_unclothed_filename.png"]["clothing_state"], "unclothed")
        self.assertEqual(items["03_skin_only.png"]["clothing_state"], "unclothed")
        self.assertEqual(items["04_jacket.png"]["clothing_state"], "unclothed")

        with mock.patch.object(images_worker, "_load_dataset_captioner", return_value=lambda _img: "bikini"):
            with_sidecar, _ = self.run_wizard(
                nsfw_enabled=True, dedup_threshold=0, output_dir=str(self.root / "vlm-hint-out")
            )
        hinted_states = {Path(i["source_path"]).name: i["clothing_state"] for i in with_sidecar["items"]}
        self.assertEqual(hinted_states["01_plain.png"], "partial")
        self.assertEqual(hinted_states["04_jacket.png"], "partial")

    def test_sfw_incorporates_cleaned_sidecar_parts_without_explicit_terms(self):
        source = save_png(
            self.input_dir / "sidecar_person.png",
            make_pattern_image((512, 512), (222, 172, 142), seed=81, accent_rgb=(190, 135, 110)),
        )
        source.with_suffix(".txt").write_text(
            "nude, nsfw, topless, red scarf, misty forest background, soft rim lighting, bikini, denim jacket",
            encoding="utf-8",
        )
        data, _ = self.run_wizard(nsfw_enabled=False, trigger_token="safe_tok")
        item = data["items"][0]
        self.assertEqual(item["status"], "accepted")
        caption = item["caption"]
        self.assertTrue(caption.startswith("safe_tok, "), caption)
        self.assertIn("red scarf", caption)
        self.assertIn("misty forest background", caption)
        self.assertIn("soft rim lighting", caption)
        for term in SFW_FORBIDDEN:
            self.assertNotIn(term, caption.lower(), caption)
        self.assertIn(item["clothing_state"], ("unclothed", "partial"))
        self.assertEqual(data["clothing_breakdown"][item["clothing_state"]], 1)

    def test_haar_face_detector_flags_zero_faces_and_accepts_detected_face(self):
        import types

        class FakeCascade:
            def __init__(self, _path):
                self.faces = []

            def empty(self):
                return False

            def detectMultiScale(self, _gray, scaleFactor=1.1, minNeighbors=5):
                return self.faces

        cascade_holder = {}

        def make_cascade(path):
            instance = FakeCascade(path)
            cascade_holder["instance"] = instance
            return instance

        fake_cv2 = types.SimpleNamespace(
            data=types.SimpleNamespace(haarcascades=tempfile.gettempdir()),
            CascadeClassifier=make_cascade,
        )
        with mock.patch.dict(sys.modules, {"cv2": fake_cv2}), \
                mock.patch.object(Path, "is_file", return_value=True):
            detector = images_worker._load_optional_face_detector()
        self.assertIsNotNone(detector)
        image = Image.new("RGB", (128, 128), (80, 90, 100))
        cascade_holder["instance"].faces = []
        self.assertTrue(detector(image))
        cascade_holder["instance"].faces = [(20, 20, 40, 40)]
        self.assertFalse(detector(image))
        cascade_holder["instance"].faces = [(i, i, 10, 10) for i in range(6)]
        self.assertTrue(detector(image))

    def test_optional_face_detector_hook_can_reject_outlier(self):
        save_png(self.input_dir / "sharp.png", make_pattern_image((512, 512), (50, 70, 120), seed=50))
        with mock.patch.object(images_worker, "_load_optional_face_detector", return_value=lambda _img: True):
            data, _ = self.run_wizard()
        self.assertEqual(data["accepted_count"], 0)
        self.assertEqual(data["rejected_breakdown"]["outlier_face"], 1)
        self.assertEqual(data["items"][0]["reason"], "outlier_face")

    def test_invalid_requests_rejected_with_invalid_request(self):
        for resolution in (640, 256, True, "512"):
            with self.subTest(resolution=resolution), self.assertRaises(InvalidRequest):
                self.run_wizard(resolution=resolution)
        with self.assertRaises(InvalidRequest):
            images_worker.prepare_dataset("req", {"output_dir": str(self.root / "out")})
        with self.assertRaises(DomainError):
            images_worker.prepare_dataset("req", {
                "input_dir": str(self.root / "missing-input"),
                "output_dir": str(self.root / "out"),
            })
        with self.assertRaises(InvalidRequest):
            images_worker.dispatch("req", "forgecraft.unknown", {}, {})

    def test_dispatch_routes_prepare_dataset(self):
        save_png(self.input_dir / "sharp.png", make_pattern_image((512, 512), (60, 90, 120), seed=60))
        output_dir = self.root / "dispatched"
        result, artifacts = images_worker.dispatch(
            "dispatch-request",
            "forgecraft.forge.prepare_dataset",
            {"input_dir": str(self.input_dir), "output_dir": str(output_dir), "resolution": 512},
            {},
        )
        self.assertEqual(result["accepted_count"], 1)
        self.assertTrue(Path(result["report_path"]).is_file())
        self.assertTrue(all(Path(path).is_file() for path in artifacts))


class TrainLoraResolutionAndAdapterTests(unittest.TestCase):
    def test_resolution_helper_and_train_lora_acceptance_without_gpu(self):
        self.assertEqual(images_worker._resolve_training_resolution({}), 768)
        with tempfile.TemporaryDirectory() as tmp:
            report_dir = Path(tmp)
            (report_dir / "dataset_report.json").write_text(
                json.dumps({"resolution": 1024}), encoding="utf-8"
            )
            self.assertEqual(
                images_worker._resolve_training_resolution({}, {"dataset_root": str(report_dir)}),
                1024,
            )
            self.assertEqual(
                images_worker._resolve_training_resolution(
                    {"resolution": 512}, {"dataset_root": str(report_dir)}
                ),
                512,
            )
            (report_dir / "dataset_report.json").write_text(
                json.dumps({"resolution": 640}), encoding="utf-8"
            )
            self.assertEqual(
                images_worker._resolve_training_resolution({}, {"dataset_root": str(report_dir)}),
                768,
            )
        for side in (512, 768, 1024):
            self.assertEqual(images_worker._resolve_training_resolution({"resolution": side}), side)
        for bad in (0, 640, 2048, True, "768", 768.5):
            with self.subTest(bad=bad), self.assertRaises(InvalidRequest):
                images_worker._resolve_training_resolution({"resolution": bad})

        with tempfile.TemporaryDirectory() as tmp:
            for side in (512, 768, 1024):
                checkpoint = Path(tmp) / f"out-{side}.safetensors"
                with mock.patch.object(images_worker, "_train_diffusion", return_value=(0.25, {"resolution": side})) as train, \
                        mock.patch.object(images_worker, "runtime_info", return_value={}):
                    output, _ = images_worker.train_lora("req", {
                        "config": {"resolution": side, "output_path": str(checkpoint), "steps": 1}
                    })
                self.assertEqual(train.call_args.args[2]["resolution"], side)
                self.assertEqual(output["staging"]["resolution"], side)

            with mock.patch.object(images_worker, "_train_diffusion") as train:
                with self.assertRaises(InvalidRequest):
                    images_worker.train_lora("req", {"config": {"resolution": 640, "output_path": str(Path(tmp) / "bad.safetensors")}})
                train.assert_not_called()

    def test_training_adapter_auto_discovery_and_explicit_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp) / "models"
            models_root.mkdir()
            env = {"MEAIS_MODELS_DIR": str(models_root)}
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertIsNone(images_worker._resolve_training_adapter_path({}, {}))

                underscore_file = models_root / "zimage_turbo_training_adapter_v2.safetensors"
                underscore_file.write_bytes(b"adapter")
                self.assertEqual(images_worker._resolve_training_adapter_path({}, {}), underscore_file)

                hyphen_file = models_root / "zimage-turbo-training-adapter.safetensors"
                hyphen_file.write_bytes(b"adapter")
                discovered = images_worker._resolve_training_adapter_path({}, {})
                self.assertIn(discovered, (underscore_file, hyphen_file))

                explicit = Path(tmp) / "explicit.safetensors"
                explicit.write_bytes(b"explicit")
                self.assertEqual(
                    images_worker._resolve_training_adapter_path({"training_adapter_path": str(explicit)}, {}),
                    explicit,
                )
                with self.assertRaises(DomainError):
                    images_worker._resolve_training_adapter_path(
                        {"training_adapter_path": str(Path(tmp) / "missing-explicit.safetensors")}, {}
                    )

            for name in ("zimage_turbo_training_adapter_v2.safetensors", "zimage-turbo-training-adapter.safetensors"):
                (models_root / name).unlink()

            with mock.patch.dict(os.environ, env, clear=False):
                folder = models_root / "zimage-turbo-training-adapter"
                folder.mkdir()
                nested = folder / "adapter_model.safetensors"
                nested.write_bytes(b"nested")
                self.assertEqual(images_worker._resolve_training_adapter_path({}, {}), nested)


if __name__ == "__main__":
    unittest.main()
