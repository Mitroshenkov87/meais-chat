# Attribution & Inspiration

MEAIS Chat is an original, clean-room Rust implementation licensed under **Apache 2.0-NC** — the Apache License, Version 2.0 with the **NO CLAUDE exclusion** ([no-claude.com](https://no-claude.com/), SPDX `LicenseRef-Apache-2.0-NC`). See [LICENSE](LICENSE) for the full license text.

## Architectural Inspiration

- **Atomic Chat** (`https://github.com/atomicbot-ai/atomic-chat`) — Credited for architectural inspiration around a unified local-first AI desktop workspace, tabbed multi-capability layout, and external sidecar engine abstractions. The model hub ideas—a curated catalog with a bundled snapshot, hardware-tier recommendations, fit badges, and optional Hugging Face search—were also inspired by Atomic Chat, with no code copied. MEAIS Chat is **not** a fork of Atomic Chat and contains **zero** vendored or copied code from Atomic Chat or any AGPL-3.0 / GPL-licensed package.
- **ArtCraft (`storytold/craft-libs`)** — Credited for Rust/egui desktop craft patterns, modular workspace conventions, and prior Apache-2.0 library inspiration across the MEAIS toolchain.

## Clean-Room & License Hygiene Policy

1. All first-party code in this repository is written clean-room under **Apache 2.0-NC** (Apache License 2.0 with the NO CLAUDE exclusion, https://no-claude.com/, SPDX `LicenseRef-Apache-2.0-NC`).
2. All Rust crate dependencies are vetted for permissive compatibility (Apache-2.0, MIT, BSD, ISC, Zlib, Unicode-3.0, or documented weak-copyleft where explicitly permitted). No GPL or AGPL code is vendored or linked.
3. Any future third-party code fragment imported under a permissive license must record its source repository, pinned commit hash, file path, license, and modification note in this file.
4. The names "Atomic Chat" and "ArtCraft" appear solely as attribution and imply no endorsement or trademark grant.

## FFmpeg Runtime Provisioning

- **FFmpeg-Builds static LGPL builds** (`https://github.com/FFmpeg-Builds/FFmpeg-Builds`, formerly BtbN/FFmpeg-Builds) — Downloaded automatically only when no ffmpeg is available in the MEAIS app data `tools` directory, on `PATH`, or in common installation folders. The pinned version is **n8.1.3-1018-g945159fc5b**, from release `autobuild-2026-11-30-12-45`. These static `lgpl` variants exclude GPL-only libraries, including x264 and x265, and are built with `--enable-version3` under **GNU Lesser General Public License v3 (LGPLv3)**; each downloaded archive includes `COPYING.LGPLv3` as `LICENSE.txt`.
  - Linux x86_64: `https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-8.1.tar.xz` — SHA-256 `254dbd9798cfd2248168239121a3385f06c6d41919051ebe11a5317c2ac2af5e`.
  - Windows x86_64: `https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-8.1.zip` — SHA-256 `a38f0e8a61686838186ac51e7b81afe3e23a5950b5e9346b38114689da8e02bc`.
## stable-diffusion.cpp Runtime Provisioning

- **leejet/stable-diffusion.cpp** (`https://github.com/leejet/stable-diffusion.cpp`) — Optional `sd-cli` runtime provisioned from the pinned **master-1307-0a45f1e** release under the project's **MIT License**. MEAIS verifies the release archive's pinned SHA-256, extracts `sd-cli`, companion shared libraries, and license text together into the app data `tools/sd-cpp` directory, and records the selected backend. Vulkan is the default, CPU is the download failure fallback, and Windows x86_64 additionally offers CUDA 12. No stable-diffusion.cpp binary is vendored in this repository.
