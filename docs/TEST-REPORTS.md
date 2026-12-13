# Test reports

One entry per card and setup. **Add yours**, even if it fails. A failure report is just as useful.

## How to add a report

Open an issue or pull request with these details:

- GPU name and architecture (run `hipInfo.exe` and copy `Name:` and `gcnArchName:`)
- AMD driver version and Windows build
- What you ran (PyTorch only, system-wide runtime, llama.cpp)
- What passed, what failed, and the exact error text for anything that failed
- Any speed numbers, with the model and settings

## Template

```
### Entry N: <GPU name> (<gfx id>)
- Reported by: <your handle>
- Date: <YYYY-MM-DD>
- Windows: <version / build>
- AMD driver: <version>
- HIP SDK installed: <yes/no>
- PyTorch check (scripts/check-gpu.py): <pass / fail / not run>
- System-wide runtime (hipInfo.exe works from any folder): <pass / fail / not run>
- llama.cpp ROCm build: <pass / fail / not run>
- Notes / errors:
```

## Entry 1: AMD Radeon RX 6800 XT (gfx1030)

- Reported by: Trooper-code
- Date: 2026-12-09
- Windows: Windows 11 Pro, build 26200
- AMD driver: `32.0.21045.9003` (2026-08-26)
- HIP SDK installed: no
- PyTorch check: pass (2.10.0+rocm7.12.0a20260204; repo test suite, fp16 matmul, fp16 Conv2d, SDPA, Whisper-small on GPU)
- System-wide runtime: pass (`hipInfo.exe` lists the RX 6800 XT, gfx1030, 15.98 GB, and the iGPU gfx1036)
- llama.cpp ROCm build (b12921): pass (needs the system-wide runtime for `rocblas`/`hipblas`)
- Notes: Ryzen 7 7800X3D with integrated GPU as device 1, so `HIP_VISIBLE_DEVICES=0` was used. Speeds in [BENCHMARKS.md](BENCHMARKS.md). Open issues in [KNOWN-ISSUES.md](KNOWN-ISSUES.md).
- Update 2026-12-11: llama.cpp ROCm b13132 also passes with the same runtime. Text-to-speech (Chatterbox Turbo, Qwen3-TTS) and Whisper large-v3-turbo run on ROCm PyTorch; results in [BENCHMARKS.md](BENCHMARKS.md).
