import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images_worker


class FakeVae:
    def __init__(self, raises=False):
        self.raises = raises
        self.enable_tiling = mock.Mock(side_effect=RuntimeError("vae boom") if raises else None)
        self.enable_slicing = mock.Mock(side_effect=RuntimeError("vae boom") if raises else None)


class FakePipe:
    def __init__(self, methods=True, vae=None, raises=False):
        self.vae = vae
        self.kwargs = None
        self.calls = []
        if methods:
            err = RuntimeError("pipe hook failed") if raises else None
            self.enable_model_cpu_offload = mock.Mock(side_effect=err)
            self.enable_sequential_cpu_offload = mock.Mock(side_effect=err)
            self.enable_vae_tiling = mock.Mock(side_effect=err)
            self.enable_vae_slicing = mock.Mock(side_effect=err)

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return type("Result", (), {"images": [object()]})()


class DetectVramTests(unittest.TestCase):
    def test_env_override_parsing(self):
        with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": "6144"}):
            self.assertEqual(images_worker.detect_vram_mb(), 6144)
        for bad in ("abc", "0", "-100", "nan", "inf"):
            with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": bad}):
                self.assertIsNone(images_worker.detect_vram_mb(), bad)

    def test_torch_fallback_and_unavailable_vram(self):
        torch_mod = mock.Mock()
        torch_mod.cuda.is_available.return_value = True
        torch_mod.cuda.get_device_properties.return_value = mock.Mock(total_memory=16384 * 1024 * 1024)
        env = {k: v for k, v in os.environ.items() if k != "MEAIS_IMAGE_VRAM_MB"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.dict(sys.modules, {"torch": torch_mod}):
            self.assertEqual(images_worker.detect_vram_mb(), 16384)
            torch_mod.cuda.is_available.return_value = False
            self.assertIsNone(images_worker.detect_vram_mb())
            torch_mod.cuda.is_available.return_value = True
            torch_mod.cuda.get_device_properties.side_effect = RuntimeError("driver error")
            self.assertIsNone(images_worker.detect_vram_mb())

    def test_unknown_vram_keeps_staged_default(self):
        with mock.patch.object(images_worker, "detect_vram_mb", return_value=None):
            self.assertEqual(images_worker.resolve_offload_mode({}, {}), "staged")


class LowVramPlannerTests(unittest.TestCase):
    def test_tier_boundaries(self):
        low = images_worker.plan_low_vram(8192, {}, {}, 1024, 1024)
        self.assertEqual(low["tier"], "low")
        self.assertTrue(low["auto_offload"])
        self.assertEqual(low["offload_mode"], "sequential")
        self.assertFalse(low["cleanup_cache"])

        just_over_low = images_worker.plan_low_vram(8193, {}, {}, 1024, 1024)
        self.assertEqual(just_over_low["tier"], "medium")
        self.assertFalse(just_over_low["auto_offload"])
        self.assertEqual(just_over_low["offload_mode"], "staged")
        self.assertTrue(just_over_low["cleanup_cache"])

        top_medium = images_worker.plan_low_vram(16384, {}, {}, 1280, 720)
        self.assertEqual(top_medium["tier"], "medium")
        self.assertTrue(top_medium["vae_high_res"])
        self.assertTrue(top_medium["cleanup_cache"])

        high = images_worker.plan_low_vram(16385, {}, {}, 2048, 2048)
        self.assertEqual(high["tier"], "high")
        self.assertEqual(high["offload_mode"], "staged")
        self.assertFalse(high["vae_high_res"])
        self.assertFalse(high["cleanup_cache"])

        unknown = images_worker.plan_low_vram(None, {}, {}, 2048, 2048)
        self.assertEqual(unknown["tier"], "unknown")
        self.assertFalse(unknown["auto_offload"])
        self.assertFalse(unknown["cleanup_cache"])

    def test_medium_tier_high_res_threshold_and_explicit_vae_off(self):
        small = images_worker.plan_low_vram(12288, {}, {}, 768, 1023)
        self.assertFalse(small["vae_high_res"])
        tall = images_worker.plan_low_vram(12288, {}, {}, 640, 1024)
        self.assertTrue(tall["vae_high_res"])
        disabled = images_worker.plan_low_vram(
            12288, {"vae_tiling": False, "vae_slicing": False}, {}, 1280, 1280
        )
        self.assertTrue(disabled["vae_high_res"])
        self.assertFalse(disabled["vae_tiling"])
        self.assertFalse(disabled["vae_slicing"])

    def test_explicit_offload_modes_not_overridden_on_low_vram(self):
        for data, params, expected in (
            ({"offload": "none"}, {}, "none"),
            ({"offload": "staged"}, {}, "staged"),
            ({"offload": "model"}, {}, "model"),
            ({"offload": "sequential"}, {}, "sequential"),
            ({}, {"offload": "model"}, "model"),
            ({}, {"cpu_offload": True}, "model"),
            ({"cpu_offload": False}, {}, "staged"),
        ):
            with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": "4096"}):
                plan = images_worker.plan_low_vram(4096, data, params, 512, 512)
                self.assertFalse(plan["auto_offload"])
                self.assertEqual(plan["offload_mode"], expected)
                self.assertEqual(images_worker.resolve_offload_mode(data, params), expected)

    def test_env_override_drives_resolve_offload_mode(self):
        with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": "7800"}):
            self.assertEqual(images_worker.resolve_offload_mode({}, {}), "sequential")
        with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": "16000"}):
            self.assertEqual(images_worker.resolve_offload_mode({}, {}), "staged")


class GuardedPipelineHookTests(unittest.TestCase):
    def test_sequential_falls_back_to_model_when_missing_or_raising(self):
        no_seq = FakePipe(methods=False)
        no_seq.enable_model_cpu_offload = mock.Mock()
        mode = images_worker._apply_pipeline_options(no_seq, {}, {}, offload_mode="sequential")
        self.assertEqual(mode, "sequential")
        no_seq.enable_model_cpu_offload.assert_called_once_with()

        pipe = FakePipe(methods=True, raises=True)
        images_worker._apply_pipeline_options(pipe, {}, {}, offload_mode="sequential")
        pipe.enable_sequential_cpu_offload.assert_called_once_with()
        pipe.enable_model_cpu_offload.assert_called_once_with()

    def test_vae_fallback_to_pipe_vae_and_explicit_disable(self):
        vae = FakeVae()
        pipe = FakePipe(methods=False, vae=vae)
        images_worker._apply_vae_memory_options(pipe, {}, {})
        vae.enable_tiling.assert_called_once_with()
        vae.enable_slicing.assert_called_once_with()

        vae2 = FakeVae()
        pipe2 = FakePipe(methods=False, vae=vae2)
        images_worker._apply_vae_memory_options(pipe2, {"vae_tiling": False, "vae_slicing": False}, {})
        vae2.enable_tiling.assert_not_called()
        vae2.enable_slicing.assert_not_called()

    def test_raising_hooks_and_bare_pipes_never_raise(self):
        vae = FakeVae(raises=True)
        pipe = FakePipe(methods=True, vae=vae, raises=True)
        images_worker._apply_pipeline_options(pipe, {}, {}, offload_mode="sequential")
        images_worker._apply_pipeline_options(object(), {}, {}, offload_mode="model")
        images_worker._apply_vae_memory_options(object(), {}, {})

    def test_load_pipeline_uses_low_vram_auto_sequential_and_cache_key(self):
        pipe = FakePipe(methods=True)
        loaded_kwargs = []

        class Loader:
            @classmethod
            def from_pretrained(cls, root, **kwargs):
                loaded_kwargs.append(kwargs)
                return pipe

        diffusers = type("Diffusers", (), {"ZImagePipeline": Loader})()
        torch_mod = mock.Mock()
        torch_mod.bfloat16 = "bf16"
        try:
            images_worker.unload_pipelines()
        except Exception:
            images_worker._PIPELINE_CACHE.clear()
        with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": "6144"}), \
                mock.patch.dict(sys.modules, {"torch": torch_mod, "diffusers": diffusers}), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "has_cuda", return_value=False):
            images_worker._cached_diffusion_pipeline("m-low", "text_to_image", {})
            self.assertIn(("m-low", "text_to_image", "bf16", "sequential"), images_worker._PIPELINE_CACHE)
        pipe.enable_sequential_cpu_offload.assert_called_once_with()
        pipe.enable_model_cpu_offload.assert_not_called()
        images_worker._PIPELINE_CACHE.clear()


class CanvasLowVramIntegrationTests(unittest.TestCase):
    def setUp(self):
        images_worker._PIPELINE_CACHE.clear()

    def tearDown(self):
        images_worker._PIPELINE_CACHE.clear()

    def _run_canvas(self, vram_mb, data, pipe, torch_mod):
        generator = mock.Mock()
        generator.manual_seed.return_value = generator
        torch_mod.Generator.return_value = generator
        torch_mod.cuda.is_available.return_value = False
        torch_mod.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        env = {k: v for k, v in os.environ.items() if k != "MEAIS_IMAGE_VRAM_MB"}
        if vram_mb is not None:
            env["MEAIS_IMAGE_VRAM_MB"] = str(vram_mb)
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("m.safetensors")]), \
                mock.patch.object(images_worker, "_cached_diffusion_pipeline", return_value=pipe), \
                mock.patch.object(images_worker, "_apply_loras", return_value=[]), \
                mock.patch.object(images_worker, "emit_progress"), \
                mock.patch.dict(sys.modules, {"torch": torch_mod}):
            return images_worker._canvas_model_generate("req", data, {}, "model")

    def test_low_vram_auto_sequential_skips_staged_pipeline(self):
        pipe = FakePipe(methods=True)
        torch_mod = mock.Mock()
        with mock.patch.object(
            images_worker, "staged_pipeline", side_effect=AssertionError("staging must be skipped")
        ), mock.patch.object(images_worker, "unload_pipelines") as unload:
            with mock.patch.dict(os.environ, {"MEAIS_IMAGE_VRAM_MB": "6000"}):
                images_worker._apply_pipeline_options(pipe, {}, {}, offload_mode="sequential")
            pipe.enable_sequential_cpu_offload.assert_called_once_with()
            result = self._run_canvas(6000, {"prompt": "hi", "width": 512, "height": 512}, pipe, torch_mod)
            self.assertIsNotNone(result)
            self.assertEqual(result[3]["offload"], "sequential")
            unload.assert_not_called()
        self.assertIsNotNone(pipe.kwargs)

    def test_mid_vram_high_res_cleanup_and_cache_retention(self):
        pipe = FakePipe(methods=True)
        torch_mod = mock.Mock()
        with mock.patch.object(images_worker, "unload_pipelines") as unload, \
                mock.patch.object(images_worker.gc, "collect", wraps=images_worker.gc.collect) as collect:
            result = self._run_canvas(16384, {"prompt": "hi", "width": 1280, "height": 1024}, pipe, torch_mod)
        self.assertIsNotNone(result)
        self.assertEqual(result[3]["offload"], "staged")
        self.assertGreater(collect.call_count, 0)
        self.assertGreaterEqual(torch_mod.cuda.empty_cache.call_count, 1)
        unload.assert_not_called()
        pipe.enable_sequential_cpu_offload.assert_not_called()
        pipe.enable_model_cpu_offload.assert_not_called()
        pipe.enable_vae_tiling.assert_called()
        pipe.enable_vae_slicing.assert_called()

    def test_mid_vram_explicit_vae_disable_and_missing_cuda_cleanup(self):
        pipe = FakePipe(methods=True)
        torch_mod = mock.Mock()
        with mock.patch.object(images_worker, "staged_pipeline") as staged:
            torch_mod.cuda.is_available.return_value = False
            torch_mod.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
            staged.return_value.__enter__.return_value.staging_info.return_value = {
                "mode": "staged", "memory": "gpu", "reason": None, "disk_reloads": 0
            }
            result = self._run_canvas(
                12000,
                {"prompt": "hi", "width": 1280, "height": 1280, "vae_tiling": False, "vae_slicing": False},
                pipe,
                torch_mod,
            )
        self.assertIsNotNone(result)
        pipe.enable_vae_tiling.assert_not_called()
        pipe.enable_vae_slicing.assert_not_called()

    def test_unknown_or_high_vram_leaves_default_staged_behavior(self):
        pipe = FakePipe(methods=True)
        torch_mod = mock.Mock()
        with mock.patch.object(images_worker, "staged_pipeline") as staged:
            staged.return_value.__enter__.return_value.staging_info.return_value = {
                "mode": "staged", "memory": "pinned", "reason": None, "disk_reloads": 0
            }
            result = self._run_canvas(None, {"prompt": "hi", "width": 512, "height": 512}, pipe, torch_mod)
            self.assertIsNotNone(result)
            self.assertEqual(result[3]["offload"], "staged")
            staged.assert_called_once()
        torch_mod.cuda.empty_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
