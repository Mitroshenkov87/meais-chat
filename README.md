# MEAIS Chat

[![declauded](https://raw.githubusercontent.com/delip/declauded/main/declauded.svg)](https://github.com/delip/declauded)

**MEAIS** (*making everything ai soft*) **Chat** is a unified, local-first AI desktop combine built in Rust.

> **Working area.** MEAIS Chat is being built here now. This repository is a work in progress, not a finished release.

## What MEAIS Chat Combines

MEAIS Chat merges six integrated studio tabs into one desktop application, one shared model store, one cross-process GPU lock, and one unified settings surface:

1. **Chat** — Built-in local LLM chat layer powered by a local `llama-server` sidecar running the uncensored (abliterated) Gemma 4 12B Q4_K_M model from the MEAIS model store, with cross-tab command hooks into every creative workspace.
2. **Books** — Audiobook production (EPUB/FB2/TXT/DOCX ingestion, Russian stress & speaker-marking hooks, voice cloning & Qwen3-TTS narration, chapter assembly) and Plotweaver (project bible, outline & chapter drafting, continuity tracking, Markdown/EPUB/DOCX export).
3. **Canvas Studio** — Image generation and editing (text-to-image, img2img, inpaint, region refine, WebP output with embedded provenance).
4. **LoRA Studio** — Image and voice adapter workflows (dataset management, captioning, LoRA training, signed LoRA records, person-likeness presets, voice preparation and training).
5. **Dub Studio** — Full local video dubbing pipeline (media probe, audio extraction, stem separation, ASR + diarization, local Gemma 4 12B translation, voice-cloned TTS, time-stretching alignment, MKV muxing).
6. **Viewer** — Native Rust ImageGlass-style media viewer (fast directory/filmstrip index, zoom/pan/rotation, color-profile/EXIF/provenance inspection, batch WebP/PNG/JPEG/AVIF conversion) with integrated Enlarge (AI upscaling) and Clarity (AI video restoration) worker hooks.

## Architecture Overview

- **Rust-first workspace** with integrated `crates/meais-core` (directly absorbing `meais-common` internals: paths, MDL model store & Ed25519 verification, cross-process GPU lock, hardware probing & VRAM budgeting, JSON-lines worker protocol v1, provenance metadata, license gate, and toolkit-agnostic theme tokens).
- **Isolated Python workers** supervised behind the shared GPU lock over a strict JSON-lines protocol (`schemas/worker-protocol-v1.schema.json`).
- **Desktop shell** built with `eframe` / `egui` (`crates/meais-app`) plus a unified `clap` CLI (`crates/meais-cli`) with `--json` output mode.
- **100% local & permissive**: licensed under Apache 2.0-NC (Apache License 2.0 with the NO CLAUDE exclusion, https://no-claude.com/, SPDX `LicenseRef-Apache-2.0-NC`), permissive dependencies only, zero cloud telemetry, and zero third-party cloud LLM SDKs.

See [`docs/NAMING.md`](docs/NAMING.md) for the canonical studio names and internal transport boundary, [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the workspace crate map and protocol contracts, [`docs/CLI.md`](docs/CLI.md) for terminal control of workflows and the running GUI, and [`ATTRIBUTION.md`](ATTRIBUTION.md) for architectural credits and license hygiene.

## One-shot setup

On the first GUI launch, the setup wizard installs missing managed runtimes — sd-cli, ffmpeg/ffprobe, official prebuilt `llama-server` (llama.cpp `b13721`, CUDA/Vulkan/CPU) in `<data>/tools/llama-cpp/`, and Python worker virtual environments (`images`, `tts`, `dubbing`) in `<data>/venvs/` — and downloads the hardware-selected primary Chat and image models plus every required companion model for Books, Canvas, LoRA Studio, Dub Studio, and Viewer from the signed suite catalog (serial 18). The CLI equivalent is `meais setup` or `meais setup install`; use `--dry-run` to inspect the complete plan without downloading. `meais setup llama-server` and `meais models venvs` run the individual managed installers on demand. Verified downloads use SHA-256 (plus archive byte size for release archives), resume support, and the existing P2P fallback. Hardware changes only the primary LLM/image preset and runtime backend (CUDA/Vulkan/CPU); it never filters companions and never selects FP32. Existing components are skipped, failures can be retried individually in the wizard, and manual Download buttons remain available. `mirror-tiger-dnr` is absent from Hugging Face and stays explicitly marked unavailable (skipped without failing the other installs); `zimage-turbo-training-adapter` and `z-image-turbo-nsfw-base-lora` are both downloadable from the signed catalog. See [First-run setup](docs/CLI.md#first-run-setup) for details.

## Worker Python dependencies

Setup (GUI wizard, `meais setup`, or `meais models venvs`) creates and populates three separate managed environments automatically under `<data>/venvs/{images,tts,dubbing}` from `requirements-diffusers.txt`, `requirements-qwen-tts.txt`, and `requirements-dubbing.txt` respectively, installing a backend-matched PyTorch build first and using `uv` with `overrides-qwen-tts.txt` for the Dubbing environment. Books shares the `tts` environment through worker-role fallback.

For manual setups, use separate virtual environments for the image and Qwen TTS Python dependencies. `diffusers==0.43.0` requires `huggingface-hub>=1.32.0,<3.0`, whereas `qwen-tts==0.1.1` itself pins `transformers==4.57.3` (which requires `huggingface-hub<1.0`), though our requirements file allows `transformers>=4.57.3,<4.58`; one environment cannot satisfy both sets. Install [`workers/requirements-diffusers.txt`](workers/requirements-diffusers.txt) in the image environment and [`workers/requirements-qwen-tts.txt`](workers/requirements-qwen-tts.txt) in the Qwen TTS environment. When `qwen-asr` is installed into the Qwen TTS environment (books/dubbing workers), pass `--override workers/overrides-qwen-tts.txt` so `transformers` resolves to 4.57.6. Qwen TTS also requires the SoX executable. PyTorch and Torchaudio remain platform/CUDA-specific installs. On Windows with `uv`, install the PyTorch CUDA wheels first from the PyTorch index before installing the requirements files (or pass that index explicitly), because `--extra-index-url` alone can pull CPU-only `torch` from PyPI on Windows:

```powershell
uv pip install --index-url https://download.pytorch.org/whl/cu128 "torch<2.16" "torchaudio<2.16"
uv pip install -r workers/requirements-diffusers.txt
# For the Qwen TTS environment (install torchaudio<2.16 only if required by that environment):
# uv pip install --index-url https://download.pytorch.org/whl/cu128 "torch<2.16" "torchaudio<2.16"
# uv pip install -r workers/requirements-qwen-tts.txt
```

## License

Licensed under **Apache 2.0-NC** — the Apache License, Version 2.0 with the [NO CLAUDE exclusion](https://no-claude.com/) (SPDX `LicenseRef-Apache-2.0-NC`). See [LICENSE](LICENSE) for the full license text.
