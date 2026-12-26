import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images_worker
from _meais_wire import DomainError, InvalidRequest

try:
    import torch
    from safetensors.torch import load_file, save_file
    HAS_TORCH_ST = True
except Exception:
    torch = None
    load_file = None
    save_file = None
    HAS_TORCH_ST = False


def write_synthetic_lora(path, tensors, metadata=None):
    save_file(tensors, str(path), metadata=metadata or {})


def make_sfw_or_nsfw_marker(path, rating):
    path.write_bytes(b"not-a-real-safetensors-file")
    sidecar = Path(str(path) + ".lora.json")
    sidecar.write_text(json.dumps({"content_rating": rating}), encoding="utf-8")


class NsfwDetectionAndPolicyTests(unittest.TestCase):
    def test_lora_is_nsfw_from_sidecar_tag_metadata_and_filename_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tagged_meta = tmp / "meta_sidecar.safetensors"
            tagged_meta.write_bytes(b"placeholder")
            Path(str(tagged_meta) + ".meais-model.json").write_text(
                json.dumps({"metadata": {"content_rating": "nsfw"}}), encoding="utf-8"
            )
            self.assertTrue(images_worker._lora_is_nsfw(tagged_meta))

            sub = tmp / "sidecar_dir"
            sub.mkdir()
            tagged_tag = sub / "tag_sidecar.safetensors"
            tagged_tag.write_bytes(b"placeholder")
            (sub / "meais-model.json").write_text(json.dumps({"tags": ["lora", "NSFW"]}), encoding="utf-8")
            self.assertTrue(images_worker._lora_is_nsfw(tagged_tag))

            tagged_name = tmp / "My-NSFW-adapter.safetensors"
            tagged_name.write_bytes(b"placeholder")
            self.assertTrue(images_worker._lora_is_nsfw(tagged_name))

            not_token = tmp / "nsfwish_adapter.safetensors"
            not_token.write_bytes(b"placeholder")
            self.assertFalse(images_worker._lora_is_nsfw(not_token))

            clean = tmp / "clean.safetensors"
            clean.write_bytes(b"placeholder")
            self.assertFalse(images_worker._lora_is_nsfw(clean))

    def test_generation_nsfw_guard_blocks_and_allows_lora_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            nsfw_lora = Path(tmp) / "adult_lora.safetensors"
            make_sfw_or_nsfw_marker(nsfw_lora, "nsfw")
            path_str = str(nsfw_lora)

            for key, payload in (
                ("lora_path", {"lora_path": path_str}),
                ("base_lora_path", {"base_lora_path": path_str}),
                ("loras", {"loras": [{"path": path_str, "strength": 0.8}]}),
            ):
                with self.subTest(key=key):
                    with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                        images_worker._canvas_model_generate("req", dict(payload), {}, "model")
                    with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                        images_worker._canvas_model_generate(
                            "req", dict(payload, nsfw_enabled=False), {}, "model"
                        )
                    allowed = images_worker._canvas_model_generate(
                        "req", dict(payload, nsfw_enabled=True), {}, "model"
                    )
                    self.assertIsNone(allowed)
                    allowed_param = images_worker._canvas_model_generate(
                        "req", dict(payload), {"nsfw_enabled": True}, "model"
                    )
                    self.assertIsNone(allowed_param)

            with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                images_worker.canvas_generate("req", {"lora_path": path_str}, {})
            with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                images_worker._canvas_model_generate(
                    "req", {}, {"nsfw_enabled": False, "base_lora_path": path_str}, "model"
                )

            with self.assertRaisesRegex(DomainError, "unavailable"):
                images_worker.canvas_generate("req", {"lora_path": path_str, "nsfw_enabled": True}, {})

    def test_training_content_rating_resolution_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            nsfw_base = Path(tmp) / "base_nsfw.safetensors"
            nsfw_base.write_bytes(b"placeholder")
            sfw_base = Path(tmp) / "base_clean.safetensors"
            sfw_base.write_bytes(b"placeholder")

            self.assertEqual(images_worker._resolve_training_content_rating({}, {}), "sfw")
            self.assertEqual(
                images_worker._resolve_training_content_rating({}, {"base_lora_path": str(sfw_base)}), "sfw"
            )
            self.assertEqual(
                images_worker._resolve_training_content_rating({}, {"base_lora_path": str(nsfw_base)}), "nsfw"
            )
            self.assertEqual(
                images_worker._resolve_training_content_rating({"content_rating": "nsfw"}, {}), "nsfw"
            )
            self.assertEqual(
                images_worker._resolve_training_content_rating(
                    {"content_rating": "sfw", "nsfw_enabled": True}, {"base_lora_path": str(nsfw_base)}
                ),
                "nsfw",
            )
            with self.assertRaisesRegex(DomainError, "NSFW base LoRA requires NSFW mode"):
                images_worker._resolve_training_content_rating(
                    {"nsfw_enabled": False}, {"base_lora_path": str(nsfw_base)}
                )
            with self.assertRaises(InvalidRequest):
                images_worker._resolve_training_content_rating({"content_rating": "invalid"}, {})


class DescriptorAndTrainingTagTests(unittest.TestCase):
    def test_descriptor_writes_content_rating_in_metadata_and_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "lora.safetensors"
            checkpoint.write_bytes(b"weights")
            written = images_worker._write_lora_model_descriptor(
                checkpoint, {"meais.lora.content_rating": "nsfw", "meais.lora.name": "Test"}
            )
            self.assertEqual(written, Path(tmp) / "meais-model.json")
            descriptor = json.loads(written.read_text(encoding="utf-8"))
            self.assertEqual(descriptor["schema"], "meais-model/1")
            self.assertEqual(descriptor["kind"], "lora")
            self.assertEqual(descriptor["license"], {"spdx": "Apache-2.0"})
            self.assertEqual(descriptor["files"][0]["path"], "lora.safetensors")
            self.assertEqual(descriptor["metadata"]["content_rating"], "nsfw")
            self.assertIn("nsfw", descriptor["tags"])
            for key in descriptor:
                self.assertIn(
                    key,
                    {
                        "schema", "id", "name", "version", "description", "kind", "license",
                        "files", "tags", "metadata",
                    },
                )

            other = Path(tmp) / "second.safetensors"
            other.write_bytes(b"other")
            fallback = images_worker._write_lora_model_descriptor(
                other, {"meais.lora.content_rating": "sfw"}, force=True
            )
            self.assertEqual(fallback.name, "second.safetensors.meais-model.json")
            original = json.loads((Path(tmp) / "meais-model.json").read_text(encoding="utf-8"))
            self.assertEqual(original["metadata"]["content_rating"], "nsfw")


@unittest.skipUnless(HAS_TORCH_ST, "torch and safetensors are required")
class LoraMergerTests(unittest.TestCase):
    def test_merge_weights_keys_shapes_alpha_and_metadata_sidecar(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out_dir = tmp / "out"
            out_dir.mkdir()
            a1 = torch.randn(4, 8, dtype=torch.float32)
            b1 = torch.randn(8, 4, dtype=torch.float32)
            conv_a1 = torch.randn(4, 5, 3, 3, dtype=torch.float32)
            conv_b1 = torch.randn(6, 4, 1, 1, dtype=torch.float32)
            lora1 = tmp / "first.safetensors"
            write_synthetic_lora(
                lora1,
                {
                    "transformer.blocks.0.attn.to_q.lora_A.weight": a1,
                    "transformer.blocks.0.attn.to_q.lora_B.weight": b1,
                    "transformer.blocks.0.conv.lora_A.weight": conv_a1,
                    "transformer.blocks.0.conv.lora_B.weight": conv_b1,
                },
                {"meais.lora.base": "z-image-turbo-bf16-16gb"},
            )

            a2 = torch.randn(4, 8, dtype=torch.float32)
            b2 = torch.randn(8, 4, dtype=torch.float32)
            a_extra = torch.randn(2, 8, dtype=torch.float32)
            b_extra = torch.randn(8, 2, dtype=torch.float32)
            lora2 = tmp / "second.safetensors"
            write_synthetic_lora(
                lora2,
                {
                    "base_model.model.blocks.0.attn.to_q.lora_down.weight": a2,
                    "base_model.model.blocks.0.attn.to_q.lora_up.weight": b2,
                    "base_model.model.blocks.0.attn.to_q.alpha": torch.tensor(8.0),
                    "diffusion_model.blocks.1.attn.to_k.lora.down.weight": a_extra,
                    "diffusion_model.blocks.1.attn.to_k.lora.up.weight": b_extra,
                },
                {"meais.lora.base": "z-image-turbo-bf16-16gb"},
            )
            conv_a2 = torch.randn(2, 5, 3, 3, dtype=torch.float32)
            conv_b2 = torch.randn(6, 2, 1, 1, dtype=torch.float32)
            # Also include conv tensors in lora1 only and a shared layer via re-save.
            write_synthetic_lora(
                lora1,
                {
                    "transformer.blocks.0.attn.to_q.lora_A.weight": a1,
                    "transformer.blocks.0.attn.to_q.lora_B.weight": b1,
                    "transformer.blocks.0.conv.lora_A.weight": conv_a1,
                    "transformer.blocks.0.conv.lora_B.weight": conv_b1,
                    "transformer.blocks.0.conv2.lora_A.weight": conv_a2[:2].contiguous(),
                    "transformer.blocks.0.conv2.lora_B.weight": conv_b2[:, :2].contiguous(),
                },
                {"meais.lora.base": "z-image-turbo-bf16-16gb"},
            )

            output_path = out_dir / "merged.safetensors"
            result = images_worker.dispatch(
                "req",
                "forgecraft.forge.merge_lora",
                {
                    "loras": [{"path": str(lora1), "weight": 0.8}, {"path": str(lora2), "weight": 1.0}],
                    "output_path": str(output_path),
                    "rank": 12,
                    "name": "Merged Style",
                },
                {},
            )

            self.assertEqual(result["output_path"], str(output_path))
            self.assertEqual(result["sidecar_path"], str(out_dir / "meais-model.json"))
            self.assertEqual(result["rank"], 12)
            self.assertEqual(result["alpha"], 12)
            self.assertEqual(result["dtype"], "bf16")
            self.assertEqual(result["content_rating"], "sfw")
            self.assertEqual(result["layers"], 4)
            self.assertTrue(Path(result["sidecar_path"]).is_file())

            state = load_file(str(output_path), device="cpu")
            self.assertEqual(len(state), 8)
            for key, tensor in state.items():
                self.assertTrue(key.startswith("transformer."), key)
                self.assertTrue(key.endswith((".lora_A.weight", ".lora_B.weight")), key)
                self.assertEqual(tensor.dtype, torch.bfloat16)
                if key.endswith("lora_A.weight"):
                    self.assertEqual(tensor.shape[0], 12)

            scale = result["alpha"] / result["rank"]
            recon_linear = scale * (
                state["transformer.blocks.0.attn.to_q.lora_B.weight"].float()
                @ state["transformer.blocks.0.attn.to_q.lora_A.weight"].float()
            )
            expected_linear = 0.8 * (b1 @ a1) + 1.0 * (8.0 / 4.0) * (b2 @ a2)
            self.assertTrue(torch.allclose(recon_linear, expected_linear, atol=0.12, rtol=5e-2))

            recon_extra = scale * (
                state["transformer.blocks.1.attn.to_k.lora_B.weight"].float()
                @ state["transformer.blocks.1.attn.to_k.lora_A.weight"].float()
            )
            self.assertTrue(torch.allclose(recon_extra, b_extra @ a_extra, atol=2e-2, rtol=2e-2))

            conv_a_out = state["transformer.blocks.0.conv.lora_A.weight"]
            conv_b_out = state["transformer.blocks.0.conv.lora_B.weight"]
            self.assertEqual(tuple(conv_a_out.shape), (12, 5, 3, 3))
            self.assertEqual(tuple(conv_b_out.shape), (6, 12, 1, 1))
            conv_recon = scale * (conv_b_out.float().reshape(6, 12) @ conv_a_out.float().reshape(12, -1)).reshape(6, 5, 3, 3)
            expected_conv = 0.8 * (conv_b1.reshape(6, 4) @ conv_a1.reshape(4, -1)).reshape(6, 5, 3, 3)
            self.assertTrue(torch.allclose(conv_recon, expected_conv, atol=3e-2, rtol=2e-2))

            from safetensors import safe_open
            with safe_open(str(output_path), framework="pt", device="cpu") as handle:
                metadata = handle.metadata()
            self.assertEqual(metadata["meais.lora.content_rating"], "sfw")
            self.assertEqual(metadata["meais.lora.rank"], "12")
            self.assertEqual(metadata["meais.lora.alpha"], "12")
            self.assertEqual(metadata["meais.lora.format"], "peft-transformer")
            self.assertEqual(metadata["meais.lora.name"], "Merged Style")
            self.assertEqual(metadata["meais.lora.base"], "z-image-turbo-bf16-16gb")
            merged_from = json.loads(metadata["meais.lora.merged_from"])
            self.assertEqual([item["name"] for item in merged_from], ["first.safetensors", "second.safetensors"])
            self.assertEqual([item["weight"] for item in merged_from], [0.8, 1.0])
            self.assertTrue(all(item["content_rating"] == "sfw" for item in merged_from))
            self.assertTrue(all(isinstance(value, str) for value in metadata.values()))

            sidecar = json.loads(Path(result["sidecar_path"]).read_text(encoding="utf-8"))
            self.assertEqual(sidecar["metadata"]["content_rating"], "sfw")
            self.assertIn("sfw", sidecar["tags"])
            self.assertEqual(sidecar["files"][0]["path"], "merged.safetensors")

    def test_non_unit_alpha_out_scaling_and_zero_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for idx in (1, 2):
                a = torch.randn(2, 4)
                b = torch.randn(4, 2)
                write_synthetic_lora(
                    tmp / f"l{idx}.safetensors",
                    {f"unet.down.lora_A.weight": a, "unet.down.lora_B.weight": b},
                )
            for dtype_name, torch_dtype, tol in (("bf16", torch.bfloat16, 8e-2), ("fp16", torch.float16, 1e-2)):
                out = tmp / f"out_{dtype_name}.safetensors"
                result = images_worker.merge_lora(
                    "req",
                    {
                        "config": {
                            "loras": [{"path": str(tmp / "l1.safetensors")}, {"path": str(tmp / "l2.safetensors")}],
                            "output_path": str(out),
                            "rank": 6,
                            "alpha": 24,
                            "dtype": dtype_name,
                        }
                    },
                )
                self.assertEqual(result["dtype"], dtype_name)
                state = load_file(str(out), device="cpu")
                b = state["transformer.down.lora_B.weight"]
                a = state["transformer.down.lora_A.weight"]
                self.assertEqual(b.dtype, torch_dtype)
                self.assertEqual(a.shape, (6, 4))
                self.assertEqual(b.shape, (4, 6))
                self.assertTrue(torch.allclose(a[4:], torch.zeros_like(a[4:])))
                self.assertTrue(torch.allclose(b[:, 4:], torch.zeros_like(b[:, 4:])))
                recon = (result["alpha"] / result["rank"]) * (b.float() @ a.float())
                s1 = load_file(str(tmp / "l1.safetensors"), device="cpu")
                s2 = load_file(str(tmp / "l2.safetensors"), device="cpu")
                expected = (
                    s1["unet.down.lora_B.weight"].float() @ s1["unet.down.lora_A.weight"].float()
                    + s2["unet.down.lora_B.weight"].float() @ s2["unet.down.lora_A.weight"].float()
                )
                self.assertTrue(torch.allclose(recon, expected, atol=tol, rtol=tol))

    def test_kohya_unambiguous_and_ambiguous_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            p1 = tmp / "k1.safetensors"
            p2 = tmp / "k2.safetensors"
            common = {"lora_unet_to_q.lora_down.weight": torch.randn(2, 4), "lora_unet_to_q.lora_up.weight": torch.randn(4, 2)}
            write_synthetic_lora(p1, common)
            write_synthetic_lora(p2, common)
            result = images_worker.merge_lora(
                "req",
                {"loras": [{"path": str(p1)}, {"path": str(p2)}], "output_path": str(tmp / "ok.safetensors")},
            )
            self.assertEqual(result["layers"], 1)

            ambiguous = tmp / "amb.safetensors"
            write_synthetic_lora(
                ambiguous,
                {
                    "lora_unet_layers_0_to_q.lora_down.weight": torch.randn(2, 4),
                    "lora_unet_layers_0_to_q.lora_up.weight": torch.randn(4, 2),
                },
            )
            with self.assertRaisesRegex(InvalidRequest, "ambiguous"):
                images_worker.merge_lora(
                    "req",
                    {"loras": [{"path": str(p1)}, {"path": str(ambiguous)}], "output_path": str(tmp / "bad.safetensors")},
                )

    def test_rating_inheritance_variants_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            clean_a = base / "clean_a.safetensors"
            clean_b = base / "clean_b.safetensors"
            tensors = {
                "transformer.m.lora_A.weight": torch.randn(2, 4),
                "transformer.m.lora_B.weight": torch.randn(4, 2),
            }
            write_synthetic_lora(clean_a, tensors)
            write_synthetic_lora(clean_b, tensors, {"meais.lora.content_rating": "sfw"})

            meta_nsfw = base / "meta_tagged.safetensors"
            write_synthetic_lora(meta_nsfw, tensors, {"meais.lora.content_rating": "nsfw"})

            sidecar_nsfw = base / "sidecar_tagged.safetensors"
            write_synthetic_lora(sidecar_nsfw, tensors)
            Path(str(sidecar_nsfw) + ".lora.json").write_text(
                json.dumps({"tags": ["nsfw"]}), encoding="utf-8"
            )

            name_nsfw = base / "style_NSFW_01.safetensors"
            write_synthetic_lora(name_nsfw, tensors)

            def run_merge(inputs, rating="auto", name="out"):
                out = base / f"{name}.safetensors"
                return images_worker.merge_lora(
                    "req",
                    {
                        "loras": [{"path": str(p)} for p in inputs],
                        "output_path": str(out),
                        "content_rating": rating,
                    },
                )

            self.assertEqual(run_merge([clean_a, clean_b], name="m1")["content_rating"], "sfw")
            for idx, nsfw_input in enumerate((meta_nsfw, sidecar_nsfw, name_nsfw)):
                merged = run_merge([clean_a, nsfw_input], name=f"m_nsfw_{idx}")
                self.assertEqual(merged["content_rating"], "nsfw")
                sidecar = json.loads(Path(merged["sidecar_path"]).read_text(encoding="utf-8"))
                self.assertEqual(sidecar["metadata"]["content_rating"], "nsfw")
                self.assertIn("nsfw", sidecar["tags"])
                state = load_file(merged["output_path"], device="cpu")
                self.assertIsNotNone(state)

            self.assertEqual(run_merge([meta_nsfw, name_nsfw], rating="sfw", name="m_override")["content_rating"], "sfw")
            self.assertEqual(run_merge([clean_a, clean_b], rating="nsfw", name="m_forced")["content_rating"], "nsfw")

    def test_merge_rejects_invalid_requests_and_sidecar_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tensors = {
                "layers.0.to_q.lora_A.weight": torch.randn(2, 4),
                "layers.0.to_q.lora_B.weight": torch.randn(4, 2),
            }
            p1, p2 = tmp / "a.safetensors", tmp / "b.safetensors"
            write_synthetic_lora(p1, tensors)
            write_synthetic_lora(p2, tensors)

            with self.assertRaises((InvalidRequest, DomainError)):
                images_worker.merge_lora("req", {"loras": [{"path": str(p1)}], "output_path": str(tmp / "x.safetensors")})
            with self.assertRaises((InvalidRequest, DomainError)):
                images_worker.merge_lora(
                    "req",
                    {"loras": [{"path": str(p1)}, {"path": str(tmp / "missing.safetensors")}], "output_path": str(tmp / "x.safetensors")},
                )
            with self.assertRaises((InvalidRequest, DomainError)):
                images_worker.merge_lora(
                    "req", {"loras": [{"path": str(p1)}, {"path": str(p2)}], "output_path": str(p1)}
                )
            for extra in ({"rank": 0}, {"rank": -2}, {"rank": True}, {"dtype": "fp8"}, {"dtype": "fp32"}, {"content_rating": "maybe"}, {"alpha": 0}):
                with self.subTest(extra=extra), self.assertRaises((InvalidRequest, DomainError)):
                    images_worker.merge_lora(
                        "req",
                        {
                            "loras": [{"path": str(p1)}, {"path": str(p2)}],
                            "output_path": str(tmp / "invalid.safetensors"),
                            **extra,
                        },
                    )

            # Unrelated meais-model.json must not be clobbered.
            other_desc = tmp / "meais-model.json"
            other_desc.write_text(json.dumps({"schema": "meais-model/1", "files": [{"path": "other.safetensors"}]}), encoding="utf-8")
            result = images_worker.merge_lora(
                "req",
                {"loras": [{"path": str(p1)}, {"path": str(p2)}], "output_path": str(tmp / "good.safetensors")},
            )
            self.assertEqual(Path(result["sidecar_path"]).name, "good.safetensors.meais-model.json")
            self.assertEqual(
                json.loads(other_desc.read_text(encoding="utf-8"))["files"][0]["path"], "other.safetensors"
            )


@unittest.skipUnless(HAS_TORCH_ST, "torch and safetensors are required")
class CheckpointRatingPersistenceTests(unittest.TestCase):
    def test_save_lora_checkpoint_persists_rating_for_intermediate_and_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            peft_module = types.SimpleNamespace(
                get_peft_model_state_dict=lambda _network: {
                    "base_model.model.layers.0.to_q.lora_A.weight": torch.randn(2, 4),
                    "base_model.model.layers.0.to_q.lora_B.weight": torch.randn(4, 2),
                }
            )
            with mock.patch.dict(sys.modules, {"peft": peft_module}):
                from safetensors import safe_open
                for rating in ("sfw", "nsfw"):
                    for label, filename in (("intermediate", "final-step000300.safetensors"), ("final", "final.safetensors")):
                        sub = tmp / rating / label
                        sub.mkdir(parents=True)
                        ckpt = sub / filename
                        metadata = {"meais.lora.rank": "2", "meais.lora.content_rating": rating}
                        images_worker._save_lora_checkpoint(
                            object(), "transformer", types.SimpleNamespace(transformer=object()), ckpt, metadata
                        )
                        self.assertTrue(ckpt.is_file())
                        with safe_open(str(ckpt), framework="pt", device="cpu") as handle:
                            self.assertEqual(handle.metadata()["meais.lora.content_rating"], rating)
                        descriptor = json.loads((sub / "meais-model.json").read_text(encoding="utf-8"))
                        self.assertEqual(descriptor["metadata"]["content_rating"], rating)
                        self.assertIn(rating, descriptor["tags"])

    def test_train_lora_result_includes_content_rating(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            nsfw_base = tmp / "base_nsfw.safetensors"
            write_synthetic_lora(
                nsfw_base,
                {"transformer.a.lora_A.weight": torch.randn(2, 4), "transformer.a.lora_B.weight": torch.randn(4, 2)},
                {"meais.lora.content_rating": "nsfw"},
            )
            final = tmp / "out" / "model.safetensors"
            config = {
                "mode": "new",
                "base_model": "z-image-turbo-bf16-16gb",
                "output_path": str(final),
                "base_lora_path": str(nsfw_base),
            }
            with mock.patch.object(images_worker, "_train_diffusion", return_value=0.5), \
                    mock.patch.object(images_worker, "runtime_info", return_value={}):
                output, _ = images_worker.train_lora("req", {"config": config, "nsfw_enabled": True})
                self.assertEqual(output["content_rating"], "nsfw")
                with self.assertRaises(DomainError):
                    images_worker.train_lora("req", {"config": dict(config, nsfw_enabled=False)})


class SidecarAndModelIdPolicyRegressionTests(unittest.TestCase):
    def test_shared_folder_descriptor_only_applies_to_listed_or_single_lora(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "library"
            lib.mkdir()
            sfw_lora = lib / "sfw_style.safetensors"
            nsfw_lora = lib / "listed_other.safetensors"
            sfw_lora.write_bytes(b"placeholder")
            nsfw_lora.write_bytes(b"placeholder")
            (lib / "meais-model.json").write_text(
                json.dumps({
                    "files": [{"path": "listed_other.safetensors"}],
                    "metadata": {"content_rating": "nsfw"},
                    "tags": ["nsfw"],
                }),
                encoding="utf-8",
            )
            self.assertFalse(images_worker._lora_is_nsfw(sfw_lora))
            self.assertTrue(images_worker._lora_is_nsfw(nsfw_lora))

            # A tag on the unlisted meais-model.json alone also must not leak to sfw_style.
            (lib / "meais-model.json").write_text(
                json.dumps({"files": [{"path": "listed_other.safetensors"}], "tags": ["nsfw"]}),
                encoding="utf-8",
            )
            self.assertFalse(images_worker._lora_is_nsfw(sfw_lora))

            # Per-file sidecars remain trusted even in a multi-LoRA folder.
            Path(str(sfw_lora) + ".meais-model.json").write_text(
                json.dumps({"metadata": {"content_rating": "nsfw"}}), encoding="utf-8"
            )
            self.assertTrue(images_worker._lora_is_nsfw(sfw_lora))
            Path(str(sfw_lora) + ".meais-model.json").unlink()
            sfw_lora.with_suffix(".lora.json").write_text(
                json.dumps({"content_rating": "nsfw"}), encoding="utf-8"
            )
            self.assertTrue(images_worker._lora_is_nsfw(sfw_lora))
            sfw_lora.with_suffix(".lora.json").unlink()

            # Single-model directory without a matching files list still trusts meais-model.json.
            single_dir = Path(tmp) / "single"
            single_dir.mkdir()
            single_lora = single_dir / "solo.safetensors"
            single_lora.write_bytes(b"placeholder")
            (single_dir / "meais-model.json").write_text(json.dumps({"tags": ["nsfw"]}), encoding="utf-8")
            self.assertTrue(images_worker._lora_is_nsfw(single_lora))

    def test_model_id_lora_policy_checks_store_files_descriptors_and_parameters_loras(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            store_dir = tmp / "store-adapter"
            store_dir.mkdir()
            store_weights = store_dir / "adapter.safetensors"
            store_weights.write_bytes(b"placeholder")
            # Tag comes from the model directory descriptor, not the filename.
            (store_dir / "meais-model.json").write_text(
                json.dumps({"files": [{"path": "adapter.safetensors"}], "tags": ["nsfw"]}),
                encoding="utf-8",
            )
            other_dir = tmp / "sfw-adapter"
            other_dir.mkdir()
            other_weights = other_dir / "adapter.safetensors"
            other_weights.write_bytes(b"placeholder")

            def fake_resolve_files(model_id, _exts):
                if model_id == "store-adapter":
                    return [store_weights]
                if model_id == "sfw-adapter":
                    return [other_weights]
                return []

            with mock.patch.object(images_worker, "resolve_model_files", side_effect=fake_resolve_files):
                # Entry by model_id in data["loras"].
                with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                    images_worker._canvas_model_generate(
                        "req", {"loras": [{"model_id": "store-adapter"}]}, {}, "model"
                    )
                self.assertIsNone(
                    images_worker._canvas_model_generate(
                        "req", {"loras": [{"model_id": "store-adapter"}], "nsfw_enabled": True}, {}, "model"
                    )
                )
                # Entry by model_id in parameters["loras"].
                with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                    images_worker._canvas_model_generate(
                        "req", {}, {"loras": [{"model_id": "store-adapter"}]}, "model"
                    )
                with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                    images_worker._canvas_model_generate(
                        "req", {"loras": [{"path": str(other_weights)}]}, {"loras": [{"model_id": "store-adapter"}]}, "model"
                    )
                # base_lora_path / lora_path given as model ids rather than existing file paths.
                for key in ("base_lora_path", "lora_path"):
                    with self.subTest(key=key):
                        with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                            images_worker._canvas_model_generate("req", {key: "store-adapter"}, {}, "model")
                        self.assertIsNone(
                            images_worker._canvas_model_generate(
                                "req", {key: "store-adapter"}, {"nsfw_enabled": True}, "model"
                            )
                        )
                # SFW model_id entries pass when nsfw_enabled is False.
                self.assertIsNone(
                    images_worker._canvas_model_generate(
                        "req", {"loras": [{"model_id": "sfw-adapter"}], "nsfw_enabled": False}, {}, "model"
                    )
                )

            # NSFW tag on a per-file sidecar of the resolved weights also blocks by model_id.
            Path(str(other_weights) + ".lora.json").write_text(
                json.dumps({"content_rating": "nsfw"}), encoding="utf-8"
            )
            with mock.patch.object(images_worker, "resolve_model_files", side_effect=fake_resolve_files):
                with self.assertRaisesRegex(DomainError, "tagged nsfw"):
                    images_worker._canvas_model_generate(
                        "req", {"loras": [{"model_id": "sfw-adapter"}]}, {}, "model"
                    )


@unittest.skipUnless(HAS_TORCH_ST, "torch and safetensors are required")
class MergeAlphaPrecedenceRegressionTests(unittest.TestCase):
    def test_per_layer_alpha_wins_over_global_metadata_alpha_without_compounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            r = 2
            a1 = torch.randn(r, 6)
            b1 = torch.randn(6, r)
            am2 = torch.randn(r, 6)
            bm2 = torch.randn(6, r)
            combined = tmp / "combined.safetensors"
            write_synthetic_lora(
                combined,
                {
                    "transformer.m1.lora_A.weight": a1,
                    "transformer.m1.lora_B.weight": b1,
                    "transformer.m1.alpha": torch.tensor(8.0),
                    "transformer.m2.lora_A.weight": am2,
                    "transformer.m2.lora_B.weight": bm2,
                },
                {"meais.lora.alpha": "6", "meais.lora.rank": "2"},
            )
            # Weights 1 + 1: m1 scale must be per-layer 8/r=4 (not 4 * global 6/r=12),
            # and m2 (no per-layer alpha) falls back to global 6/2=3.
            plain_a = torch.randn(r, 6)
            plain_b = torch.randn(6, r)
            plain = tmp / "plain.safetensors"
            write_synthetic_lora(
                plain,
                {"transformer.m3.lora_A.weight": plain_a, "transformer.m3.lora_B.weight": plain_b},
            )
            out = tmp / "merged.safetensors"
            result = images_worker.merge_lora(
                "req",
                {
                    "loras": [{"path": str(combined), "weight": 1.0}, {"path": str(plain), "weight": 1.0}],
                    "output_path": str(out),
                    "rank": 8,
                    "alpha": 8,
                },
            )
            state = load_file(str(out), device="cpu")
            scale = result["alpha"] / result["rank"]

            def recon(module):
                b = state[f"transformer.{module}.lora_B.weight"].float()
                a = state[f"transformer.{module}.lora_A.weight"].float()
                return scale * (b @ a)

            self.assertTrue(torch.allclose(recon("m1"), 4.0 * (b1 @ a1), atol=3e-2, rtol=2e-2))
            self.assertTrue(torch.allclose(recon("m2"), 3.0 * (bm2 @ am2), atol=3e-2, rtol=2e-2))
            self.assertTrue(torch.allclose(recon("m3"), plain_b @ plain_a, atol=3e-2, rtol=2e-2))

            # Direct check of the measured 3x vs 5x scenario: layer alpha 6 on r=2 gives scale 3,
            # global alpha 4 on r=2 would give 2 if both applied (3 * 2 = 6) or with global 2 gives 5.
            direct_a = torch.randn(2, 4)
            direct_b = torch.randn(4, 2)
            direct_in = tmp / "direct.safetensors"
            write_synthetic_lora(
                direct_in,
                {
                    "transformer.md.lora_A.weight": direct_a,
                    "transformer.md.lora_B.weight": direct_b,
                    "transformer.md.alpha": torch.tensor(6.0),
                },
                {"meais.lora.alpha": "4", "meais.lora.rank": "2"},
            )
            out2 = tmp / "merged2.safetensors"
            images_worker.merge_lora(
                "req",
                {
                    "loras": [{"path": str(direct_in), "weight": 1.0}, {"path": str(plain), "weight": 1.0}],
                    "output_path": str(out2),
                    "rank": 8,
                    "alpha": 8,
                },
            )
            st2 = load_file(str(out2), device="cpu")
            got_md = (st2["transformer.md.lora_B.weight"].float() @ st2["transformer.md.lora_A.weight"].float())
            self.assertTrue(torch.allclose(got_md, 3.0 * (direct_b @ direct_a), atol=3e-2, rtol=2e-2))


@unittest.skipUnless(HAS_TORCH_ST, "torch and safetensors are required")
class CheckpointDirectoryDescriptorRegressionTests(unittest.TestCase):
    def _save_with_state(self, checkpoint, rating, steps):
        from safetensors import safe_open
        peft_module = types.SimpleNamespace(
            get_peft_model_state_dict=lambda _network: {
                "base_model.model.layers.0.to_q.lora_A.weight": torch.randn(2, 4),
                "base_model.model.layers.0.to_q.lora_B.weight": torch.randn(4, 2),
            }
        )
        metadata = {
            "meais.lora.rank": "2",
            "meais.lora.content_rating": rating,
            "meais.lora.training_steps": str(steps),
        }
        with mock.patch.dict(sys.modules, {"peft": peft_module}):
            images_worker._save_lora_checkpoint(
                object(), "transformer", types.SimpleNamespace(transformer=object()), checkpoint, metadata
            )
        with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
            self.assertEqual(handle.metadata()["meais.lora.content_rating"], rating)

    def test_intermediate_then_final_leaves_final_descriptor_and_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            intermediate = out_dir / "final-step000300.safetensors"
            final = out_dir / "final.safetensors"
            self._save_with_state(intermediate, "sfw", 300)
            self._save_with_state(final, "nsfw", 500)

            main_desc = json.loads((out_dir / "meais-model.json").read_text(encoding="utf-8"))
            self.assertEqual(main_desc["files"], [{"path": "final.safetensors"}])
            self.assertEqual(main_desc["metadata"]["content_rating"], "nsfw")
            self.assertIn("nsfw", main_desc["tags"])
            self.assertNotIn("sfw", main_desc["tags"])

            mid_sidecar_path = out_dir / "final-step000300.safetensors.meais-model.json"
            self.assertTrue(mid_sidecar_path.is_file())
            mid_desc = json.loads(mid_sidecar_path.read_text(encoding="utf-8"))
            self.assertEqual(mid_desc["files"], [{"path": "final-step000300.safetensors"}])
            self.assertEqual(mid_desc["metadata"]["content_rating"], "sfw")
            self.assertIn("sfw", mid_desc["tags"])

    def test_preexisting_unrelated_descriptor_is_not_clobbered(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shared"
            out_dir.mkdir()
            unrelated = {"id": "other-model", "kind": "diffusion", "files": [{"path": "base.safetensors"}]}
            (out_dir / "meais-model.json").write_text(json.dumps(unrelated), encoding="utf-8")
            (out_dir / "base.safetensors").write_bytes(b"base")
            intermediate = out_dir / "final-step000300.safetensors"
            final = out_dir / "final.safetensors"
            self._save_with_state(intermediate, "nsfw", 300)
            self._save_with_state(final, "nsfw", 500)

            still_unrelated = json.loads((out_dir / "meais-model.json").read_text(encoding="utf-8"))
            self.assertEqual(still_unrelated, unrelated)
            for ckpt in (intermediate, final):
                sidecar_path = out_dir / f"{ckpt.name}.meais-model.json"
                self.assertTrue(sidecar_path.is_file())
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                self.assertEqual(sidecar["files"], [{"path": ckpt.name}])
                self.assertEqual(sidecar["metadata"]["content_rating"], "nsfw")


if __name__ == "__main__":
    unittest.main()
