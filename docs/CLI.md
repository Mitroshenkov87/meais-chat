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
meais gui action retry-job <id>
meais gui action save-session
meais gui action restore-session
meais gui action discard-restore
meais gui action dismiss-toasts
meais gui action toggle-language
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

`gui status` reports the current screen, panels, interface language, reduced-motion setting, autosave status, toasts, jobs, job history count, and selected paths. `gui set language en|ru` selects English or Russian, and `gui action toggle-language` switches between them. The choice is stored in the autosaved settings snapshot. `start-training` runs the same validation as the Model Forge button; restricted LoRA training is refused unless Model age is at least 18. Screenshots use egui's viewport screenshot support and return an error when the window backend does not provide an image.

## Session autosave and restore

```bash
meais gui action save-session
meais gui action restore-session
meais gui action discard-restore
meais session status --json
meais session restore --json
meais session discard --json
```

The GUI saves meaningful changes after a short debounce and saves periodically every 30 seconds by default. Theme & Settings provides an autosave toggle, an interval from 5 to 3600 seconds, and save, restore, and discard actions. The snapshot includes the interface language, open chats and drafts, books, Canvas and Model Forge settings, dubbing, Viewer state, and the selected screen. Active workers are not restarted by a restore.

Snapshots are written to `<data>/autosave/session.json` using a synced temporary file and atomic replacement. The previous valid copy is `<data>/autosave/session.json.bak`; a corrupt main file falls back to that backup. `<data>/autosave/running.lock` is created at startup and removed on clean GUI exit, including `meais gui quit`.

At startup, a session left by an unclean shutdown is restored automatically with a notification. A session left by a clean shutdown is restored silently. Discard deletes both saved copies and suppresses periodic saving until a new change; the currently open workspace stays open. `session status` and `session discard` work without the GUI. `session restore` restores through the control channel when the GUI is running; otherwise it validates the persisted snapshot, which the next GUI start will restore automatically. Restoring through the running GUI is refused while jobs are active.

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
