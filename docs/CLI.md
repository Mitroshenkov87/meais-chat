# MEAIS CLI

The `meais` binary controls local MEAIS workflows and a running MEAIS Chat GUI. Add `--json` for structured output and `--data-dir <PATH>` to select the same MEAIS data directory as the GUI.

## Running GUI control

```bash
meais gui open chat
meais gui open viewer --path ~/Pictures
meais gui open lora-studio --path ./dataset
meais gui open dub-studio --path ./input.mkv
meais gui status
meais gui actions
meais gui action new-chat
meais gui action send-chat "Describe this project"
meais gui action select-image ./image.png
meais gui action toggle-left-panel
meais gui action toggle-right-panel
meais gui action open-command-palette
meais gui action show-shortcuts
meais gui action validate-lora-studio
meais gui action start-training
meais gui action cancel-job <id>
meais gui action retry-job <id>
meais gui action export-project [path]
meais gui action save-session
meais gui action restore-session
meais gui action discard-restore
meais gui action dismiss-toasts
meais gui action toggle-language
meais gui open setup-wizard
meais gui action open-setup-wizard
meais gui action wizard-next
meais gui action wizard-back
meais gui action wizard-skip
meais gui action wizard-finish
meais gui action wizard-download-model z-image-turbo-bf16-16gb
meais gui action wizard-download-ffmpeg
meais gui action wizard-example chat
meais gui action wizard-example books
meais gui action wizard-example canvas
meais gui action wizard-example lora-studio
meais gui action wizard-example dub-studio
meais gui action wizard-example viewer
meais gui notify "Export complete"
meais gui notify "Export failed" --error
meais gui set reduce-motion true
meais gui set language en
meais gui set language ru
meais gui set left-panel closed
meais gui set right-panel open
meais gui set autosave true
meais gui set autosave-interval 30
meais gui screenshot ./meais-window.png
meais gui quit
```

`gui open` starts the GUI when necessary. `gui launch` starts it without changing the selected screen. The launcher checks for `meais-app` next to the `meais` executable, then uses `MEAIS_APP_BIN`, then searches `PATH`. Startup waits up to 20 seconds for the control channel. Other GUI commands fail with a start hint when the GUI is not running.

`gui status` reports the current screen, panels, interface language, reduced-motion setting, autosave status, setup wizard state and plan, toasts, jobs, job history count, and selected paths. `gui set language en|ru` selects English or Russian, and `gui action toggle-language` switches between them. The choice is stored in the autosaved settings snapshot. `start-training` runs the same validation as the LoRA Studio button; restricted LoRA training is refused unless Model age is at least 18. Screenshots use egui's viewport screenshot support and return an error when the window backend does not provide an image.

The six canonical GUI tabs are Chat (`StudioTab::Chat`), Books (`StudioTab::Books`), Canvas Studio (`StudioTab::CanvasStudio`), LoRA Studio (`StudioTab::LoraStudio`), Dub Studio (`StudioTab::DubStudio`), and Viewer (`StudioTab::Viewer`). English and Russian UI labels use these names. See [`NAMING.md`](NAMING.md) for subtitles, control/session IDs, and crate mappings. Rust retains the `meais-dubbing` library and `dubbing` job identifiers for the underlying pipeline rather than as tab names.

## Session autosave and restore

```bash
meais gui action save-session
meais gui action restore-session
meais gui action discard-restore
meais session status --json
meais session restore --json
meais session discard --json
```

The GUI saves meaningful changes after a short debounce and saves periodically every 30 seconds by default. Theme & Settings provides an autosave toggle, an interval from 5 to 3600 seconds, and save, restore, and discard actions. The snapshot includes the interface language, open chats and drafts, books, Canvas and LoRA Studio settings, Dub Studio inputs, Viewer state, and the selected screen. Active workers are not restarted by a restore.

Snapshots are written to `<data>/autosave/session.json` using a synced temporary file and atomic replacement. The previous valid copy is `<data>/autosave/session.json.bak`; a corrupt main file falls back to that backup. `<data>/autosave/running.lock` is created at startup and removed on clean GUI exit, including `meais gui quit`.

At startup, a session left by an unclean shutdown is restored automatically with a notification. A session left by a clean shutdown is restored silently. Discard deletes both saved copies and suppresses periodic saving until a new change; the currently open workspace stays open. `session status` and `session discard` work without the GUI. `session restore` restores through the control channel when the GUI is running; otherwise it validates the persisted snapshot, which the next GUI start will restore automatically. Restoring through the running GUI is refused while jobs are active.

## First-run setup

```bash
meais setup [--dry-run] [--json]
meais setup install [--dry-run] [--json]
meais setup status [--json]
meais setup plan [--json]
meais setup reset [--json]
meais setup sd-cli [--backend vulkan|cpu|cuda12] [--force]
meais setup llama-server [--backend cpu|vulkan|cuda12] [--force] [--json]
meais models venvs [--worker images|tts|dubbing] [--force] [--json]
meais gui action open-setup-wizard
meais gui action wizard-next
meais gui action wizard-back
meais gui action wizard-skip
meais gui action wizard-finish
meais gui action wizard-download-model <model-id>
meais gui action wizard-download-ffmpeg
meais gui action wizard-example <chat|books|canvas|lora-studio|dub-studio|viewer>
```

The wizard opens automatically when `<data>/setup/wizard.json` is absent. Skip and Finish persist `skipped` and `completed` outcomes respectively; Theme & Settings can reopen the wizard without deleting that marker. `setup reset` removes the marker and its backup so the next GUI launch counts as a first run. `setup status`, `setup reset`, `setup plan`, `setup sd-cli`, and `setup llama-server` work without a running GUI.

Bare `meais setup` and `meais setup install` run the full managed runtime and model setup:

- **sd-cli**: installed into `<data>/tools/` for the hardware-selected backend (Windows NVIDIA uses `cuda12` with `vulkan` and `cpu` fallbacks; other GPU systems use `vulkan` then `cpu`; CPU-only systems use `cpu`).
- **ffmpeg/ffprobe**: installed through the existing pinned installer when either binary is missing.
- **llama-server**: the official prebuilt `llama.cpp` release `b13721` archive for Windows, Linux, or macOS matching the runtime backend (CUDA 12, Vulkan, or CPU) is downloaded into `<data>/tools/llama-cpp/`. Both the archive byte size and SHA-256 are verified before safe archive extraction, and a managed install marker and `<data>/runtime/managed-runtimes.json` record are written. A failed Vulkan install falls back to CPU. `meais setup llama-server` installs it directly (`--backend` overrides hardware detection; `--force` reinstalls), and Chat's sidecar automatically launches the managed binary when its configured binary path is the bare `llama-server` default. Python venv and runtime state are also recorded in `managed-runtimes.json`.
- **Python worker environments**: managed venvs are created in `<data>/venvs/images`, `<data>/venvs/tts`, and `<data>/venvs/dubbing` and populated from `workers/requirements-diffusers.txt`, `workers/requirements-qwen-tts.txt`, and `workers/requirements-dubbing.txt` respectively. PyTorch `<2.16` and Torchaudio `<2.16` are installed first from the PyTorch `cu128` index for CUDA or the CPU index for CPU/Vulkan on Windows/Linux (default PyPI wheels on macOS). Dubbing additionally uses `uv` with `workers/overrides-qwen-tts.txt` so `qwen-tts` and `qwen-asr` resolve compatible `transformers` versions. Existing venv interpreters are skipped unless `--force` is passed; Books reuses the `tts` venv via worker-role fallback. `meais models venvs [--worker <name>] [--force]` runs or repairs these environments directly and emits per-worker `ready` or `failed` outcomes. SoX remains an external runtime prerequisite for Qwen TTS audio encoding.

Every missing model in the shared full plan is downloaded through the verified `DownloadQueue` with SHA-256 verification, resume support, and P2P fallback, followed by catalog finalization. Failures are isolated so later components and models are still attempted. `--dry-run` prints the shared plan without starting downloads. JSON and human summaries distinguish `installed-now`, `already-installed`, `failed`, `unavailable`, and `not-managed`; a failed managed runtime or failed model download makes the command exit non-zero, whereas explicitly unavailable entries (missing Python for worker venvs or the unavailable `mirror-tiger-dnr` model) are reported as `unavailable` without failing the remaining setup.

The first-run GUI wizard starts the same managed runtime installs — including `llama-server` and the worker virtual environments — and automatically queues every missing downloadable model from the full plan in background jobs. It shows per-component and per-model progress, localized statuses, and per-component Retry buttons. On Windows its existing verified Python installer starts when Python is missing, and managed venv creation waits until a working Python interpreter is available. On non-Windows systems without Python, Python and the venv steps are marked skipped/unavailable with package-manager guidance and do not block other installers. Skipping setup closes the wizard and prevents automatic queueing on subsequent launches.

`setup plan` and `install --dry-run` do not probe hardware or start downloads; they use the CPU-only fallback recommendation (remote catalog metadata is still resolved to build verified download URLs). `setup plan` includes the managed sd-cli and llama-server release asset details, worker venv paths, and the ordered full runtime plan (sd-cli, ffmpeg/ffprobe, Python, worker virtual environments, and llama-server). A real `meais setup install` probes NVIDIA hardware through `nvidia-smi`, selects the primary image preset from total VRAM and RAM, and falls back to CPU-only recommendations when no GPU is detected or probing fails. Python environments are probed through their existing worker paths. Recommendations use total VRAM tiers below 16 GiB, 16–23 GiB, and 24 GiB or more. Tiers below 24 GB, including CPU-only systems, select the optimized `z-image-turbo-bf16-16gb` package with the tier's precision and offload settings. Systems with at least 23,000 MB of VRAM and sufficient RAM for the 64 GiB threshold select `z-image-turbo-bf16`, combining the BF16 transformer with the FP8 text encoder. Systems with 24 GB VRAM but less total RAM also select the FP8 preset to avoid paging during staging. Image downloads also include the scheduler, tokenizer, VAE, and pipeline metadata from the Turbo mirror's `main` branch. **Companion model IDs and sizes are identical in every tier, including CPU-only; only the primary Chat/image presets and the CUDA/Vulkan/CPU runtime backend vary. FP32 packages are never selected.** Chat and Dub Studio retain their existing default model IDs in every tier, while lower-memory systems receive quantized/offload guidance.

The Downloads step lists the full per-tab model groups alongside the recommended presets, known package sizes, installation state, and ffmpeg. Manual model Download actions remain explicitly confirmed. Changing wizard steps or requesting a plan never queues a model download. Skip remains available during transfers.

The signed bundled catalog (serial 18) supplies verified sources for the recommended Z-Image packages, LoRA Studio's `zimage-turbo-training-adapter` and `z-image-turbo-nsfw-base-lora`, YuNet's pinned HTTPS files, and all default companion models except audio separation. `mirror-tiger-dnr` is absent from Hugging Face, so no source is invented for it: it stays visible with `download_available: false` and is reported as `unavailable` and skipped during full install. Remote Hugging Face metadata is still verified at plan time, and ambiguous paths are never downloaded on a guess.

Examples only load prompts, text, or instructions, except Viewer which generates a small local PNG. They do not download models, send chat messages, start generation or training, or run dubbing. The LoRA Studio example uses General mode and preserves the Model age validation rules; NSFW modes still require Model age 18 or more.

## GUI jobs

```bash
meais jobs list
meais jobs status <id>
meais jobs cancel <id>
meais jobs history [--json]
meais jobs history --clear [--json]
meais jobs retry <id> [--json]
meais gui open jobs
```

`list`, `status`, and `cancel` use the running GUI's job state. JSON records include `id`, `kind`, `status`, `fraction`, `step`, `elapsed_seconds`, and `eta_seconds`.

The Job log stores the last 500 terminal jobs in `<data>/jobs/history.json`, with a previous-copy backup, atomic writes, parameters, output paths, timestamps, and failure hints. It remains available after restart. `jobs history` reads this file directly and works without the GUI; `--clear` clears both the file and the running GUI's in-memory history when present. `jobs retry` uses the saved parameters through the original start and validation path, launching the GUI when necessary. The GUI Job log provides the same history and Retry actions.

## Project archive export

```bash
meais export project --output ./meais-project.zip [--json]
meais export project --output ./meais-project.zip \
  --books-dir ./books --images-dir ./canvas-output --dubbing-dir ./dubbing-output
meais export project --output ./meais-project.zip --model z-image-turbo-bf16-16gb --language ru
meais gui action export-project [path]
```

By default, the CLI scans `<data>/outputs/books`, `<data>/outputs/images`, and `<data>/outputs/dubbing`. The directory options replace those defaults individually. Repeat `--model <id>` to record models used for the outputs; `--language` overrides the locale-derived metadata language. The GUI uses the same default directories plus the current manuscript and audiobook paths, Canvas gallery, and finished dubbing outputs. Choose the destination in Theme & Settings or with `gui action export-project`; the command palette opens the same export controls.

The ZIP contains `books/`, `images/`, and `dubbing/` members that exist, plus `metadata.json` with the MEAIS version, timestamp, file kinds and byte sizes, absent sections, known models, settings, and language. Any subset can be exported; an empty export fails without creating an archive. Members are restricted to recognized finished-output formats and portable relative paths. The archive is synced to a temporary file next to the destination before atomic replacement.

GUI exports show progress and notifications in Theme & Settings. Both CLI and GUI runs persist an `export` entry in the Job log, including all source parameters for Retry. `meais jobs retry <id>` therefore works for export history as well.

## Model VRAM fit

```bash
meais models list --json
```

Each installed-model record retains its existing fields and adds `vram_fit` (`fits`, `tight`, or `too large`) and the probed `vram_gib`. The fit calculation is shared with the GUI model cards.

`meais models venvs` manages the Python worker virtual environments described in [First-run setup](#first-run-setup). Without `--worker` it processes `images`, `tts`, and `dubbing` in that order; with `--worker` it processes only the named environment. Without `--force` an existing venv interpreter is reused without running pip; `--force` re-runs the dependency commands. It works without a running GUI and exits non-zero if any requested environment fails.

## Canvas Studio

```sh
# Validate and print the job plan (default; no GPU or model download).
meais images canvas "A watercolor landscape"

# Generate through the existing images_worker.py Canvas bridge.
meais images canvas "A watercolor landscape" --execute --output ./canvas.webp
```

Execution is opt-in. `--output` requires `--execute`; without `--output`, the generated image is
written beneath `canvas-output/`. The worker may require an installed model and age estimator.

## Auto-Dataset Wizard

```sh
# Validate and print the internal RPC command `forgecraft.forge.prepare_dataset` request (default dry run).
meais images prepare-dataset --input ./raw-photos --output ./prepared --trigger sks
# Prepare with a size preset; Expert/NSFW caption routing is explicitly opt-in.
meais images prepare-dataset --input ./raw-photos --output ./prepared --trigger sks --resolution 768 --nsfw --execute
```

The input folder must exist and the trigger token is required. `--resolution` accepts `512`, `768` (default), or `1024`; omitting `--execute` performs no preparation. With `--execute`, the internal RPC command `forgecraft.forge.prepare_dataset` scans, resizes, captions, and screens photos and returns the quality and rejection summary, report path, and per-image results. Use `--json` for machine-readable output. In **LoRA Studio → Image LoRA**, the same wizard accepts a raw photo folder and preset, inherits the unified Expert sidebar `nsfw_enabled` choice, and polls the worker asynchronously. It displays accepted/rejected quality counts (blurry, duplicate, low-resolution, corrupt, outlier-face), and caption clothing counts when NSFW is enabled. Captions are editable and saved to the reported `.txt` file. Successful preparation fills the training dataset path; **Use training dataset** also provides a one-click handoff.

## Merge LoRA

```sh
# Inspect a deterministic merge plan without executing it.
meais images merge-lora --lora ./first.safetensors --lora ./second.safetensors --output ./merged.safetensors
# Optional PATH=WEIGHT syntax and local execution.
meais images merge-lora --lora ./first.safetensors=0.7 --lora ./second.safetensors=0.3 --rank 16 --output ./merged.safetensors --execute
```

`merge-lora` requires at least two local LoRA files, a power-of-two rank from 1 through 256, finite non-negative weights, and identical input architectures/ranks. `--alpha` and `--name` optionally set the merged adapter's alpha and output name. `--content-rating auto|sfw|nsfw` defaults to `auto`, which classifies inputs from their local provenance. The resulting merge report includes the common provenance policy and a `NOASSERTION` license; the tool does not invent new rights or attestations.

## LoRA Studio validation

```bash
meais images forge check --dataset ./dataset --output ./output
meais images forge check --dataset ./dataset --output ./output --model-age 18 --nsfw
meais images forge check --dataset ./dataset --output ./output --mode make_uncensored --model-age 18
meais images forge check --dataset ./dataset --output ./output --mode continue --source-lora ./source.safetensors
meais images forge check --help
```

The command scans a supplied dataset and prints pass, warning, pending, and failure rows with reasons and fix hints. It shares the GUI's training, likeness, dataset, and restricted-content checks. The existing record-verification form remains available:

Canvas accepts `--lora <PATH>` and `--lora-scale <FLOAT>` (default `1.0`), plus `--base-lora <PATH>` and `--base-lora-scale <FLOAT>`. The optional paths and scales appear in the printed plan and JSON worker request only when the corresponding LoRA is selected.

`train-lora` validates and prints a request plan. For Z-Image-Turbo, GUI and live CLI execution automatically add the installed Ostris `zimage-turbo-training-adapter` file to `training_adapter_path`; a missing adapter is left unset and custom base models are respected. Optional `--resolution` accepts `512`, `768`, or `1024`; when omitted, training uses `resolution` from `dataset_report.json` in the dataset root, or `768` if absent.

```sh
meais images train-lora --dataset ./dataset --output ./adapter.safetensors --trigger sks
meais images train-lora --dataset ./dataset --output ./adapter.safetensors --trigger sks --execute
```

```bash
meais images forge ./record.json --lora ./adapter.safetensors
```

## Local control channel

The GUI starts the control server with the application and exchanges one newline-delimited JSON request and response per local connection. Responses have `{"ok":true,"data":…}` or `{"ok":false,"error":"…"}`.

On Linux and other Unix systems, the endpoint is a Unix domain socket at `<data>/runtime/gui-control.sock`, with mode `0600`. The discovery file is `<data>/runtime/gui-control.json` and includes the server PID, transport, and address. Stale socket and discovery files are removed when a new GUI starts after a dead process; normal shutdown removes them too.

On Windows, the server binds TCP only to `127.0.0.1` on an ephemeral port. The per-user discovery file contains the PID, port, and a random secret token required by every request. It is stored under the user's local MEAIS data directory; no non-loopback listener is created.
