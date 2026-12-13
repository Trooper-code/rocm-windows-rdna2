# rocm-windows-rdna2

Run **PyTorch** and **llama.cpp** on AMD RDNA2 Radeon cards (RX 6800 XT, 6800, 6900 XT and friends) on **native Windows** with AMD's ROCm. No WSL, no ZLUDA, and no HIP SDK install.

> **Status: confirmed on one card, unofficial.** Everything here was tested on an **RX 6800 XT (gfx1030) on Windows 11**. The RX 6800, 6900 XT and 6950 XT use the same chip and *should* work; other RX 6000 cards are untested. Nobody has reported back on another card yet, so see [`docs/TEST-REPORTS.md`](docs/TEST-REPORTS.md) and add yours.
> AMD's official Windows PyTorch builds don't support RDNA2. This uses AMD's **nightly** builds, which can change or disappear. Details in [`docs/KNOWN-ISSUES.md`](docs/KNOWN-ISSUES.md).

## What works (RX 6800 XT)

| What | Result |
|---|---|
| PyTorch 2.10 (ROCm 7.12 nightly) sees the GPU | Yes, `torch.cuda.is_available()` is `True` |
| fp16 matmul, fp16 Conv2d, attention (SDPA) | Pass |
| Whisper-small speech-to-text on the GPU (fp16) | 19.5 s of audio in 1.17 s |
| llama.cpp ROCm build (b12921) vs Vulkan build | Long prompts 3.6x to 16.7x faster; deep agent-loop rounds 7.9x to 18.4x faster; short-prompt decode mixed (-12% to +25%). 4 models, repeated runs |
| Newer llama.cpp ROCm releases | b13132 also works with the same runtime |
| Voice-cloning text-to-speech (Chatterbox Turbo, fp32) | First audio in 0.91 s, about 2.7x faster than real time, with one setting changed (see [`docs/KNOWN-ISSUES.md`](docs/KNOWN-ISSUES.md)) |
| bf16 | Ran cleanly in one model (Qwen3-TTS 0.6B), where fp16 crashed |
| `HSA_OVERRIDE_GFX_VERSION` | Not needed |
| AMD HIP SDK | Not needed |

Numbers and conditions: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Plain-English guide, FAQ and troubleshooting: the [wiki](https://github.com/Trooper-code/rocm-windows-rdna2/wiki).

## Quick start (PyTorch)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/): `winget install --id=astral-sh.uv -e`, then **close and reopen your terminal**.
2. Clone the [RCOm-windows-gfx1030](https://github.com/ssubedir/RCOm-windows-gfx1030) repo and run `.\scripts\setup-nightly.bat` (several GB of downloads).
3. Check it: `.\scripts\run-test.bat nightly`, then run [`scripts/check-gpu.py`](scripts/check-gpu.py) inside the environment.

Full steps, including the optional system-wide runtime for native apps like llama.cpp: [`docs/SETUP.md`](docs/SETUP.md).

## What's in this repo

| Path | What it is |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | Step-by-step setup (PyTorch, system-wide runtime, llama.cpp) |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Measured results and test conditions |
| [`docs/ROCM-VS-VULKAN.md`](docs/ROCM-VS-VULKAN.md) | Full llama.cpp ROCm vs Vulkan comparison |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | What we know, marked confirmed / unverified / wrong, with evidence |
| [`docs/KNOWN-ISSUES.md`](docs/KNOWN-ISSUES.md) | Quirks, risks and workarounds |
| [`docs/TEST-REPORTS.md`](docs/TEST-REPORTS.md) | Reports from different cards (add yours) |
| [`scripts/`](scripts/) | Install/uninstall for the system-wide runtime, a GPU check, a Whisper test |

This repo contains **no AMD, PyTorch or llama.cpp binaries**. The scripts download or copy from official sources, and those projects keep their own licenses.

## Credits

This builds on other people's work:

- **[ssubedir/RCOm-windows-gfx1030](https://github.com/ssubedir/RCOm-windows-gfx1030)** found that AMD's gfx103X nightly builds run on Windows and wrapped the setup. Our PyTorch quick start uses their scripts.
- **[ROCm/TheRock](https://github.com/ROCm/TheRock)** (AMD) builds the ROCm and PyTorch nightlies.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** provides the Windows ROCm build used here (release [b12921](https://github.com/ggml-org/llama.cpp/releases/tag/b12921)).
- Related work on a neighboring card (RX 6750 XT, gfx1031): [vLLM + ROCm on Windows](https://forum.level1techs.com/t/guide-poc-native-vllm-rocm-7-15-on-windows-11-for-amd-rx-6750-xt-rdna2-no-wsl2-54-2-tok-s/253889) by sebastianmechno-sys.

## License

[MIT](LICENSE).
