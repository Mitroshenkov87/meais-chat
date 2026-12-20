# MEAIS CLI

The `meais` binary controls local MEAIS workflows and a running MEAIS Chat GUI. Add `--json` for structured output and `--data-dir <PATH>` to select the same MEAIS data directory as the GUI.

## Running GUI control

```bash
meais gui open chat
meais gui open viewer --path ~/Pictures
meais gui open forge --path ./dataset
meais gui open dubbing --path ./input.mkv
meais gui status
meais gui actions
meais gui action new-chat
meais gui action send-chat "Describe this project"
meais gui action select-image ./image.png
meais gui action toggle-left-panel
meais gui action toggle-right-panel
meais gui action open-command-palette
meais gui action show-shortcuts
meais gui action validate-forge
meais gui action start-training
meais gui action cancel-job <id>
meais gui action dismiss-toasts
meais gui notify "Export complete"
meais gui notify "Export failed" --error
meais gui set reduce-motion true
meais gui set left-panel closed
meais gui set right-panel open
meais gui screenshot ./meais-window.png
meais gui quit
```

`gui open` starts the GUI when necessary. `gui launch` starts it without changing the selected screen. The launcher checks for `meais-app` next to the `meais` executable, then uses `MEAIS_APP_BIN`, then searches `PATH`. Startup waits up to 20 seconds for the control channel. Other GUI commands fail with a start hint when the GUI is not running.

`gui status` reports the current screen, panels, reduced-motion setting, toasts, jobs, and selected paths. `start-training` runs the same validation as the Model Forge button; restricted LoRA training is refused unless Model age is at least 18. Screenshots use egui's viewport screenshot support and return an error when the window backend does not provide an image.

## GUI jobs

```bash
meais jobs list
meais jobs status <id>
meais jobs cancel <id>
```

These commands use the running GUI's job state. JSON records include `id`, `kind`, `status`, `fraction`, `step`, `elapsed_seconds`, and `eta_seconds`.

## Model VRAM fit

```bash
meais models list --json
```

Each installed-model record retains its existing fields and adds `vram_fit` (`fits`, `tight`, or `too large`) and the probed `vram_gib`. The fit calculation is shared with the GUI model cards.

## Model Forge validation

```bash
meais images forge check --dataset ./dataset --output ./output
meais images forge check --dataset ./dataset --output ./output --model-age 18 --nsfw
meais images forge check --dataset ./dataset --output ./output --mode make_uncensored --model-age 18
meais images forge check --dataset ./dataset --output ./output --mode continue --source-lora ./source.safetensors
meais images forge check --help
```

The command scans a supplied dataset and prints pass, warning, pending, and failure rows with reasons and fix hints. It shares the GUI's training, likeness, dataset, and restricted-content checks. The existing record-verification form remains available:

```bash
meais images forge ./record.json --lora ./adapter.safetensors
```

## Local control channel

The GUI starts the control server with the application and exchanges one newline-delimited JSON request and response per local connection. Responses have `{"ok":true,"data":…}` or `{"ok":false,"error":"…"}`.

On Linux and other Unix systems, the endpoint is a Unix domain socket at `<data>/runtime/gui-control.sock`, with mode `0600`. The discovery file is `<data>/runtime/gui-control.json` and includes the server PID, transport, and address. Stale socket and discovery files are removed when a new GUI starts after a dead process; normal shutdown removes them too.

On Windows, the server binds TCP only to `127.0.0.1` on an ephemeral port. The per-user discovery file contains the PID, port, and a random secret token required by every request. It is stored under the user's local MEAIS data directory; no non-loopback listener is created.
