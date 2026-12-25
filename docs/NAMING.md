# Canonical Studio Naming

The six studio tabs are the single source of truth for user-facing module names. Use these names in UI text, documentation, Rust tab variants, and user-facing control identifiers.

| Studio tab | Subtitle | Rust `StudioTab` variant | User-facing control ID | Serialized session ID |
| --- | --- | --- | --- | --- |
| Chat | MEAIS Chat · local conversations | `Chat` | `chat` | `chat` |
| Books | Books · narration and drafting | `Books` | `books` | `books` |
| Canvas Studio | Canvas Studio · image generation | `CanvasStudio` | `canvas` | `canvas_studio` |
| LoRA Studio | LoRA Studio · image and voice adapters | `LoraStudio` | `lora-studio` | `lora_studio` |
| Dub Studio | Dub Studio · resumable local pipelines | `DubStudio` | `dub-studio` | `dub_studio` |
| Viewer | Viewer · inspection and restoration | `Viewer` | `viewer` | `viewer` |

`LoraStudioTab` selects the Image LoRA or Voice LoRA view within LoRA Studio. It is not a seventh studio tab.

## Crate and module mapping

- `crates/meais-app`: the desktop shell and all six studio tabs.
- `crates/meais-books`: Books, including audiobook production and Plotweaver drafting.
- `crates/meais-images`: Canvas Studio image generation/editing and LoRA Studio image/voice adapter workflows.
- `crates/meais-dubbing` and the dubbing CLI: the Dub Studio pipeline. The crate, pipeline state, and job identifiers may retain the domain term `dubbing`; the studio tab is `DubStudio`.
- `crates/meais-viewer`: Viewer inspection, conversion, and restoration.

## Internal transport identifiers

Python RPC wire command names and prefixes are internal transport identifiers, not user-facing studio names. Prefixes such as `forgecraft.*`, `viewcraft.*`, and `bookcraft.*` therefore remain unchanged. For example, `docs/CLI.md` identifies `forgecraft.forge.prepare_dataset` as an internal RPC command used by the LoRA Studio Auto-Dataset Wizard; the command spelling is part of the wire protocol and must not be renamed as part of UI naming.

This boundary also applies to Rust callers that construct those RPC commands. Canonical tab names, subtitles, control IDs, and session values must not be used as substitutes for wire command strings.
