# rocm-windows-rdna2 handoff

## Setup
| What | Where |
|------|-------|
| Repo folder | `C:\test\rocm-windows-rdna2`, tracking `origin` = `github.com/Trooper-code/rocm-windows-rdna2` (`main`) |
| Wiki | `C:\test\rocm-windows-rdna2.wiki` (branch `master`). Plain-English pages; `docs/` is the source of truth |
| Dev report (kept outside the repo, to send to the upstream author) | `C:\test\RX-6800XT-ROCm-support-CONFIRMED.md` |
| Launch drafts (git-ignored) | `drafts/launch-posts.md`: tweet + thread, AI-groups post, upstream issue |
| Owner | Trooper, GitHub `Trooper-code`; license MIT |
| Coordinator | Claude. Research and bulk work go to a coding agent (Antigravity) as prompts; Claude reviews |
| Machine | Windows 11 Pro (build 26200), Ryzen 7 7800X3D, RX 6800 XT 16 GB (gfx1030), 32 GB DDR5, Adrenalin 26.9.1 (`32.0.21045.9003`), Python 3.12.10 |

## Tool versions
| Tool | Version |
|------|---------|
| ROCm (TheRock nightly, gfx103X) | 7.12.0a20260204 from `https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/` |
| PyTorch | 2.10.0+rocm7.12.0a20260204 |
| transformers | 5.27.0 (Whisper-small test); 4.57.3 (voice tests) |
| llama.cpp | b12921 for all benchmarks; b13132 also tested. Official Windows ROCm zip; needs `rocblas.dll`/`hipblas.dll` from the pip ROCm runtime |
| HIP SDK | not installed, not needed |

## What's done
- **Confirmed on Trooper's PC:** ROCm PyTorch runs on the RX 6800 XT on native Windows with no `HSA_OVERRIDE_GFX_VERSION`; fp32 and fp16 matmul, fp16 Conv2d and SDPA pass; Whisper-small on GPU took 1.17 s.
- **Confirmed:** copying the ROCm user-mode runtime from the pip wheels to `C:\ROCm\7.12` and putting it on PATH makes native apps work, including the llama.cpp ROCm build (b12921 and b13132).
- **Confirmed (2026-12-13):** the official llama.cpp ROCm Windows zips for b12921 and b13171 lack `rocblas.dll`/`hipblas.dll` (zip file lists read over HTTP).
- **Confirmed (repeated A/B, 4 models, 2026-12-10):** llama.cpp ROCm vs Vulkan, `-fa on`: cold prefill 3.6x-16.7x faster at 4K-16K, deepest agent round 7.9x-18.4x faster TTFT, short decode mixed (-11.9% to +25.1%). Full write-up `docs/ROCM-VS-VULKAN.md`. Arithmetic rechecked again on 2026-12-13.
- **Confirmed (voice tests, 2026-12-11):** Chatterbox Turbo fp32 at RTF 0.36 with `torch.backends.cudnn.enabled = False` (MIOpen stalls 3.6-4.2 s per new Conv1d length otherwise); `empty_cache()` leaves 2.4-3.2 GB until the process ends; bf16 works in Qwen3-TTS, fp16 breaks Chatterbox and Qwen3-TTS; Whisper large-v3-turbo on ROCm loses to whisper.cpp Vulkan; ROCm PyTorch and llama.cpp ROCm share the GPU fine. In `docs/BENCHMARKS.md`, `docs/RESEARCH.md`, `docs/KNOWN-ISSUES.md`.
- **Checked 2026-12-13:** AMD's HIP SDK 7.1.1 and 7.2.0 tables mark RX 6000 unsupported, but the Radeon/Ryzen 7.2.1 HIP SDK page lists gfx1030 as supported (AMD's docs disagree; recorded in RESEARCH). Official Windows PyTorch is still RDNA3/RDNA4 only.
- Pushed to GitHub on 2026-12-10 (`c3f5043`). Wiki published (8 pages). Launch update (README, docs, wiki, drafts) committed locally on 2026-12-13.
- The local benchmark tool's data folder and a tool-test folder are excluded via `.git/info/exclude` (not `.gitignore`, so their names stay out of the public repo).

## In progress
- Launch. Trooper pushes `main`, the wiki and the `v0.1.0` tag, makes the GitHub release, fixes the repo topics, and posts the drafts himself.

## Not yet done
- Trooper still has to: test the uninstall script, follow `docs/SETUP.md` from a clean folder, and send `uv pip freeze` output so a standalone install path (not relying on the upstream repo) can be written. The voice tests' second venv shows the pinned wheels still install; their exact package list is the starting point.
- The upstream issue for `ssubedir/RCOm-windows-gfx1030` has not been posted (0 issues there on 2026-12-13).
- Open questions in `docs/KNOWN-ISSUES.md`: slow CPU Whisper, possible hang on exit, no memory-efficient attention (AOTriton, TheRock #1925), `llama-server -fa off` slow at 32K on both builds (try `-np 1` / `--no-kv-unified`), ROCm decode drop to 21.2 tok/s in the 30B MoE agent rounds.

## Rules
- Keep the project MIT and safe to host publicly: no copyrighted game files or third-party model weights.
- **Never name Trooper's private apps, panels or paths** in the repo, reports, posts or issues. Say "a llama.cpp front end" or "a second test environment" if a source needs naming. Crop screenshots. Use "Trooper", never his real name.
- The upstream repo is `ssubedir/RCOm-windows-gfx1030` (nicknamed RCOm). It has no visible license: do not copy its code; link to it and credit it. (`speedstu/cuda-for-amd-windows` is a different, ZLUDA-based project we looked at and did not use.)
- Label every finding confirmed, unverified or wrong with evidence; fix old claims that turn out wrong.
- Be honest in posts: unofficial for PyTorch on RDNA2, nightly builds, speed numbers from one machine.

## First thing to do
1. Read this file, `README.md`, `docs/BENCHMARKS.md`, `docs/ROCM-VS-VULKAN.md` and `docs/RESEARCH.md`.
2. Check GitHub for new issues and test reports; add confirmed cards to `docs/TEST-REPORTS.md` and the wiki's Supported Cards page.
3. If Trooper has sent `uv pip freeze`, write and test the standalone install path.
4. Optional follow-up runs: `llama-server -np 1 -fa off` on both builds, a repeat of the 30B MoE agent replay, and a newer ROCm 7.13 nightly.

[Paste the coding agent's latest summary here]
