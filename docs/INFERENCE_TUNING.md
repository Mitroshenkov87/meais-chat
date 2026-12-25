# llama-server inference auto-tuning

MEAIS Chat plans `llama-server` arguments from the GGUF weight size, detected NVIDIA VRAM, and model metadata. The shipped target is **llama.cpp b11476**. All tuning uses existing CLI options; no additional library is required.

## Hardware tiers and defaults

| Detected total VRAM | Tier | Defaults |
| --- | --- | --- |
| 12 GB or less (for example RTX 2070 or 3060 Ti 8 GB) | `OlderSmall` | Flash Attention on, q8_0 K/V cache, reduced context/layers when a dense model spills, and q8_0 also during spills |
| More than 12 GB through 16 GB (for example RTX 4090 Laptop or 4080 SUPER) | `Primary16` | Flash Attention on, q8_0 K/V cache, full GPU residency when affordable, proportional expert offload for an oversized MoE |
| More than 16 GB (20/24 GB and larger cards such as RTX 3090/4090) | `Large24` | Flash Attention on, q8_0 K/V cache, larger residency budget, proportional expert offload only when needed |
| No detected NVIDIA VRAM | No `ServerPlan` | No `--fit`, no automatic expert offload, configured `--n-gpu-layers` (99 by default; llama-server uses available devices, so this is harmless on CPU), and the mmap preference when RAM permits |

`flash_attn` defaults to `true` because GPU detection currently uses `nvidia-smi`. Setting it to `false` preserves the previous behavior: `--flash-attn on` and automatic quantized-cache flags are omitted. `cache_type_override` always takes precedence, including on 24 GB cards and when Flash Attention is off. The planner no longer selects q4_0 automatically.

For dense models that exceed the usable VRAM budget, the planner reduces GPU layers, context, and batch sizes. For an oversized MoE (`expert_count > 0`), it keeps `n_gpu_layers = 999` for attention/hot layers and offloads a proportional number of cold blocks' experts, rather than always offloading every block.

## Fast reload with OS page cache

`mmap: Option<bool>` controls model loading:

- `None` (default) emits `--load-mode mmap` when available system RAM is at least the model file size plus 1 GiB. Actual startup probes RAM with `meais_core::hardware::ram_probe()`; argument helper tests receive the RAM value explicitly and remain deterministic.
- Automatic mode omits `--load-mode` when RAM is critically tight, leaving llama.cpp's own default in control.
- `Some(true)` explicitly requests mmap and `Some(false)` suppresses the flag.

This keeps model pages in the Linux or Windows OS page cache so an on-demand chat reload after image or TTS work can avoid a full disk reread. MEAIS never emits direct I/O mode.

**b11476 note:** use `--load-mode mmap`, not `--mmap` or `--no-mmap`; those flags do not exist. Never use `--load-mode dio` for this page-cache policy.

## MoE CPU-side expert offload

Two mutually exclusive automatic modes are available when the MoE plan spills:

- `moe_offload_mode = "n_cpu_moe"` (default): `--n-cpu-moe N`, where `N` is proportional to the unaffordable weight fraction.
- `moe_offload_mode = "tensor_override"`: `-ot 'ffn_.*_exps=CPU'`, placing expert tensors on CPU through llama.cpp's tensor override syntax.

`cpu_moe_override` remains supported and overrides the planned count; zero disables automatic expert offload. Saved or supplied configuration may use `n_cpu_moe` as a serde alias for that field.

An explicit nonempty `tensor_override` is emitted verbatim as `-ot <value>`. It replaces **all** automatic expert placement, including `--n-cpu-moe` and the automatic expert pattern, so contradictory duplicate placement is not generated. This is the setting to use for a custom mixed GPU/CPU tensor layout.

## Speculative decoding

Set `draft_model_path` to a local GGUF drafter to emit:

```text
--model-draft <path>
```

Set `draft_max` to additionally emit `--spec-draft-n-max N`. The latter is emitted only with a draft model, allowing presets such as Cyrillic/Russian book processing to select a fast drafter without affecting normal operation.

**b11476 note:** `--draft-max` is a removed argument and aborts startup. MEAIS deliberately emits `--spec-draft-n-max` instead.

## Optional fit mode

`fit` defaults to `false`. No fit-related argument is emitted by default, including on CPU-only systems. When `fit = true` **and** a GPU plan exists, MEAIS emits:

```text
--fit on --fit-target <plan fit_target_mib>
```

The target comes from the plan's reserved VRAM headroom. If fit is not enabled, low-VRAM behavior remains the native planner fallback: partial dense-layer offload or proportional MoE expert offload, reduced context, and smaller batches.

**Compatibility guard:** `--fit` and `--fit-target` exist in b11476, but older llama-server builds may reject them. Enable fit only when the installed server supports those options; this is why the feature is opt-in.

## Operational behavior and prior art

GPU locking, image/TTS exclusion, and idle GPU-lock release are unchanged.

The tiered planning and practical inference defaults were inspired by ideas in the MIT-licensed [alesha-pro/inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook) by Alexey Fateev (@superalesha). The CPU-side `-ot` expert override and guarded `--fit` ideas were informed by [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (MIT) and modern llama.cpp. These are idea references only; no code was copied.
