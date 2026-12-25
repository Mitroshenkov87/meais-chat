# MEAIS Chat Architecture

## Workspace Layout

```text
meais-chat/
├── Cargo.toml                 # Workspace root & shared dependency versions
├── LICENSE                    # Apache-2.0 + NO CLAUDE exclusion
├── ATTRIBUTION.md             # Clean-room credits & license hygiene
├── docs/
│   └── ARCHITECTURE.md        # This document
├── schemas/                   # Language-neutral JSON Schemas (v1 contracts)
│   ├── meais-model-v1.schema.json
│   ├── meais-app-models-v1.schema.json
│   ├── worker-protocol-v1.schema.json
│   └── gpu-lock-v1.schema.json
└── crates/
    ├── meais-core/            # Integrated meais-common internals (paths, MDL, GPU lock, worker protocol, provenance, license gate, theme)
    ├── meais-chat-engine/     # Local llama-server sidecar, streaming inference, chat store, cross-tab dispatch
    ├── meais-books/           # BookCraft: audiobook production + Plotweaver drafting
    ├── meais-images/          # ForgeCraft: Canvas generation/editing + LoRA Studio LoRA training
    ├── meais-dubbing/         # Dub Studio: end-to-end local video dubbing pipeline
    ├── meais-viewer/          # ViewCraft: ImageGlass-style viewer, batch converter, Enlarge/Clarity hooks
    ├── meais-app/             # Unified eframe/egui desktop shell (6 tabs + GPU/worker bar + MDL manager)
    └── meais-cli/             # Unified clap CLI with --json output and selftest
```

## Core Contracts (`crates/meais-core`)

1. **Paths (`paths.rs`)**:
   - `MEAIS_HOME` overrides root data directory (Windows: `%LOCALAPPDATA%\MEAIS`, Linux: `${XDG_DATA_HOME:-~/.local/share}/meais`). When the new directory is absent and the legacy `MEAIS Suite` / `meais-suite` directory exists, the existing legacy directory is reused without moving files.
   - `MEAIS_MODELS_DIR` overrides model store directory (default: `<MEAIS_HOME>/models`).
   - Subdirectories: `runtime/`, `cache/`, `state/`, `models/`.

2. **MDL Model Store (`mdl/`)**:
   - Schemas: `meais-model/1` (`meais-model.json`), `meais-app-models/1` (`meais-app-models.json`), view marker `.meais-view.json`.
   - Ed25519 signature verification over `index.json` before trusting catalog updates.
   - Download queue with resumable verification and Windows-safe atomic hash-cache replacement (retry + temp-in-target-dir rename avoiding `WinError 5` access-denied collisions).
   - Folder views, `remove_model`, and `set_models_dir` relocation APIs.

3. **Cross-Process GPU Lock (`gpu_lock.rs`)**:
   - Single-writer advisory/file lock under `<MEAIS_HOME>/runtime/gpu.lock` storing holder PID, app/tab, model ID, VRAM estimate, priority, and timestamps.
   - Automatic stale-PID detection & recovery, configurable wait timeout, and priority queue state.

4. **Hardware & VRAM Budgeting (`hardware.rs`)**:
   - `gpu_probe` and `ram_probe` abstractions with `model_park` budgeting so LLM, TTS, diffusion, and video workers cooperate without OOM.

5. **JSON-Lines Worker Protocol v1 (`worker.rs`)**:
   - Line-delimited JSON over stdin/stdout: `Request`, `Progress`, `Log`, `Result`, `Error`, `Cancel`.
   - Standard exit codes (`0` ok, `2` invalid request, `3` model missing, `4` gpu unavailable, `5` cancelled, `10+` worker domain errors).
   - Async subprocess supervisor acquiring `gpu_lock` before launching GPU-bound Python workers.

6. **Provenance, License Gate & Theme**:
   - `provenance.rs`: Structured provenance records embedded into generated text, audio, images, and video.
   - `license_gate.rs`: Dependency & model license policy (`Allowed`, `NonCommercial`, `Copyleft`).
   - `theme.rs`: Toolkit-agnostic design tokens (light/dark palettes, spacing scale, typography scale) consumed by `meais-app`.

## Desktop Tab Layout (`crates/meais-app`)

- **Collapsible Sidebar**: `Chat` | `Books` | `Canvas Studio` | `LoRA Studio` | `Dub Studio` | `Viewer` + quick buttons for **Model Manager** and **Theme & Settings**. LoRA Studio contains Image LoRA and Voice LoRA tabs; Books selects trained voices for narration.
- **Bottom Status Bar**: Live GPU lock owner, active VRAM budget, and worker queue progress with one-click cancel.
