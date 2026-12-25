# llama-server inference auto-tuning

MEAIS Chat plans `llama-server` arguments from the GGUF weight size, detected NVIDIA VRAM, and model metadata. The shipped target is **llama.cpp b11476**. All tuning uses existing CLI options; no additional library is required.

## Hardware tiers and defaults

| Detected total VRAM | Tier | Defaults |
| --- | --- | --- |
| 12 GB or less (for example RTX 2070 or 3060 Ti 8 GB) | `OlderSmall` | Flash Attention on, q8_0 K/V cache, reduced context/layers when a dense model spills, and q8_0 also during spills |
| More than 12 GB through 16 GB (for example RTX 4090 Laptop or 4080 SUPER) | `Primary16` | Flash Attention on, q8_0 K/V cache; large models (10 GiB or heavier) use q4_0 when the planned context is over 16,384 tokens; full GPU residency when affordable, proportional expert offload for an oversized MoE |
| More than 16 GB (20/24 GB and larger cards such as RTX 3090/4090) | `Large24` | Flash Attention on, f16 K/V cache when it fits the VRAM budget with headroom, otherwise q8_0; larger residency budget, proportional expert offload only when needed |
| No detected NVIDIA VRAM | No `ServerPlan` | No `--fit`, no automatic expert offload, configured `--n-gpu-layers` (99 by default; llama-server uses available devices, so this is harmless on CPU), and the mmap preference when RAM permits |

`flash_attn` defaults to `true` because GPU detection currently uses `nvidia-smi`. Setting it to `false` omits `--flash-attn on` and automatic cache flags. The matching K/V cache type always takes the `cache_type_override` value when set, including on 24 GB cards and when Flash Attention is off.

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

## Memory preflight and hybrid MoE accounting

Before spawning a GGUF, the sidecar estimates model weights, runtime overhead, and planned KV memory (approximately 145 KiB/token for f16, 80 KiB/token for q8_0, and 45 KiB/token for q4_0, measured on t-lite with an RTX 4080). Unknown cache types use the q8_0 estimate. The preflight uses the selected cache type, including any override, and compares the combined requirement with free VRAM plus usable available RAM. It fails with required and available MiB when even a 2,048-token context cannot fit, or reduces a larger planned context when possible. Missing VRAM or RAM statistics skip the hard check and context scaling entirely. Set `memory_preflight = false` or `MEAIS_SKIP_MEMORY_PREFLIGHT=1` to bypass this check.

On 16/24 GB GPU tiers, actual MoE expert offload also records estimated VRAM, offloaded-expert RAM, and RAM pressure in `ServerPlan::moe_ram`. Dense models have no MoE RAM plan.

## Per-turn thinking controls

Thinking support is detected conservatively from model IDs, GGUF names, and architecture. Thinking-capable models can select Off, Low, or High per request without a sidecar restart. Requests use b11476's native `chat_template_kwargs.enable_thinking` and `reasoning_effort` fields and request streamed usage. The UI reports `timings.predicted_per_second` when available, or reported completion tokens over measured stream elapsed time.

GPU locking, image/TTS exclusion, and idle GPU-lock release are unchanged.

The tiered planning and practical inference defaults were inspired by ideas in the MIT-licensed [alesha-pro/inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook) by Alexey Fateev (@superalesha). The CPU-side `-ot` expert override and guarded `--fit` ideas were informed by [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (MIT) and modern llama.cpp. These are idea references only; no code was copied.

## GGUF image generation with stable-diffusion.cpp

Canvas text-to-image jobs with an unambiguous local diffusion GGUF and PNG, WebP, or JPEG output use the MIT-licensed [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) `sd-cli` runtime. When it is missing, an eligible Canvas job automatically provisions it into `<MEAIS_HOME>/tools/sd-cpp`; a provisioning failure falls back to Python and is cached until the process exits. Successful installation is returned without another download. MEAIS pins release **master-1307-0a45f1e**. Vulkan is the default backend; a failed Vulkan download retries the CPU archive, while CUDA 12 can be selected explicitly on Windows x86_64. macOS arm64 Vulkan and CPU both select its single published archive.

Install or inspect the runtime with:

```bash
meais setup sd-cli [--backend vulkan|cpu|cuda12] [--force]
meais setup plan
```

`setup plan` does not download anything. Detection checks `MEAIS_SD_CLI_PATH`, an explicit configured path, the managed `tools/sd-cpp` directory, then `PATH`. CPU and CUDA archives are not selected on unsupported platforms; CUDA 12 is Windows-only.

Explicit `model_path`, `checkpoint_path`, or `gguf_path` parameters, a GGUF `base_model_id`, or a single diffusion GGUF in the selected model's local directory enables this route. Encoder/VAE-named GGUF files and ambiguous diffusion selections are not routed. Only plain text-to-image jobs with PNG, WebP, or JPEG output use `sd-cli`; PNG is direct and WebP/JPEG are converted using the workspace `image` crate. Edits, multi-LoRA stack jobs, provenance, AVIF, and diffusers models retain the Python worker. `MEAIS_IMAGE_BACKEND=python` forces the Python path. A provisioning or runtime failure logs a warning and retries Python, but job cancellation does not. Both paths use the same GPU lock and post-generation content checks.

The sd-cli plan enables memory mapping and diffusion Flash Attention. At 12,288 MiB total VRAM or less it adds VAE tiling and CPU offload; at 6,144 MiB or less it also places CLIP on CPU. `vram_mb` or `vram_override_mb` parameters override the hardware probe. Single-LoRA jobs pass the file's parent through `--lora-model-dir` and add `<lora:stem:scale>` to the prompt unless already present.
