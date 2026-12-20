# Attribution & Inspiration

MEAIS Chat is an original, clean-room Rust implementation licensed under the **Apache License, Version 2.0**.

## Architectural Inspiration

- **Atomic Chat** (`https://github.com/atomicbot-ai/atomic-chat`) — Credited for architectural inspiration around a unified local-first AI desktop workspace, tabbed multi-capability layout, and external sidecar engine abstractions. The model hub ideas—a curated catalog with a bundled snapshot, hardware-tier recommendations, fit badges, and optional Hugging Face search—were also inspired by Atomic Chat, with no code copied. MEAIS Chat is **not** a fork of Atomic Chat and contains **zero** vendored or copied code from Atomic Chat or any AGPL-3.0 / GPL-licensed package.
- **ArtCraft (`storytold/craft-libs`)** — Credited for Rust/egui desktop craft patterns, modular workspace conventions, and prior Apache-2.0 library inspiration across the MEAIS toolchain.

## Clean-Room & License Hygiene Policy

1. All first-party code in this repository is written clean-room under **Apache-2.0 with the NO CLAUDE exclusion** (LicenseRef-Apache-2.0-NO-CLAUDE).
2. All Rust crate dependencies are vetted for permissive compatibility (Apache-2.0, MIT, BSD, ISC, Zlib, Unicode-3.0, or documented weak-copyleft where explicitly permitted). No GPL or AGPL code is vendored or linked.
3. Any future third-party code fragment imported under a permissive license must record its source repository, pinned commit hash, file path, license, and modification note in this file.
4. The names "Atomic Chat" and "ArtCraft" appear solely as attribution and imply no endorsement or trademark grant.
