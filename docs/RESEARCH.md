# Research notes

Every finding is marked **Confirmed**, **Unverified** or **Wrong**, with the evidence. Fix entries here if they turn out to be wrong.

## Background: official support status

| Finding | Status | Evidence |
|---|---|---|
| AMD's Windows HIP SDK support tables list the RX 6800 XT (gfx1030) as unsupported | Confirmed for 7.1.1 and 7.2.0; **AMD's docs disagree** | [HIP SDK 7.1.1 table](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.1.1/reference/system-requirements.html) and [7.2.0 table](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html) mark every RX 6000 card unsupported. The [Radeon and Ryzen HIP SDK page for 7.2.1](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/shared/hipsdk/reference/system-requirements.html) lists the RX 6800 to 6950 XT as supported for both runtime and HIP SDK. Checked 2026-12-13 |
| AMD's official Windows PyTorch wheels cover RDNA3 and RDNA4 only (RX 7000 / RX 9000) | Confirmed (checked 2026-12-13) | [AMD release notes](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2.html); the [7.2.1 support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html) lists gfx1201, gfx1200, gfx1100 and gfx1101 only; the RCOm README says the official wheels don't detect gfx1030 |
| AMD says the intent is to support the same devices on Windows as on Linux | Confirmed (it is a stated intent, not a date) | [TheRock discussion #1612](https://github.com/ROCm/TheRock/discussions/1612) |
| ROCm 7 on Linux officially supports gfx1030 | Confirmed | Same discussion links AMD's Linux requirements page |

## What we found

| Finding | Status | Evidence |
|---|---|---|
| AMD's gfx103X nightly PyTorch (2.10.0+rocm7.12.0a20260204) detects and runs on an RX 6800 XT under Windows | Confirmed | [TEST-REPORTS.md](TEST-REPORTS.md) entry 1; `torch.cuda.is_available()` is `True`, repo test suite passes |
| `HSA_OVERRIDE_GFX_VERSION` is not needed | Confirmed | Variable was unset for all tests |
| The AMD HIP SDK is not needed | Confirmed (on one machine) | HIP SDK not installed on the test machine (not shown in Windows Installed apps); all tests passed. The RCOm README lists it as a prerequisite |
| fp16 matmul, fp16 Conv2d and SDPA run correctly | Confirmed (small shapes only) | Custom check, see [BENCHMARKS.md](BENCHMARKS.md) |
| Whether the Conv2d went through MIOpen | Unverified | The op ran; we didn't confirm which library executed it |
| Whisper-small runs on the GPU in fp16 and transcribes correctly | Confirmed | 19.5 s audio in 1.17 s, transcript read correctly |
| The ROCm runtime inside the nightly pip packages can be copied to a system folder and used by native apps | Confirmed | `hipInfo.exe` run from a normal user folder lists the RX 6800 XT (gfx1030, 15.98 GB) and the iGPU (gfx1036); llama.cpp ROCm build then detects the GPU |
| The official llama.cpp ROCm Windows zip doesn't include `rocblas.dll` / `hipblas.dll`, so it finds no GPU on its own | Confirmed (b12921 and b13171) | File lists of `llama-b12921-bin-win-rocm-10.0-x64.zip` and `llama-b13171-bin-win-rocm-10.0-x64.zip` (checked 2026-12-13): both have `ggml-hip.dll`, `amdhip64_7.dll` and `amd_comgr.dll`, and no rocBLAS or hipBLAS DLL. Without the Part 2 runtime, `llama-cli --list-devices` prints `(none)` |
| Newer llama.cpp ROCm releases work with the same system-wide runtime | Confirmed (b13132) | `llama-server` b13132 ran a 4B model on the GPU (88.5 tok/s) on 2026-12-11 |
| Qwen4 GGUFs need llama.cpp b12969 or newer | Confirmed | b12921 fails with `unknown pre-tokenizer type: 'qwen4'`; [release b12969](https://github.com/ggml-org/llama.cpp/releases/tag/b12969) is "model: qwen4 (#33626)" |
| The pinned nightly wheels can still be installed into a fresh environment | Confirmed (2026-12-11) | A second venv built from the wheel URLs in RCOm's `setup-nightly.bat` detected the RX 6800 XT and passed fp16 matmul and SDPA. Newer ROCm 7.13 nightlies are on the same index, untested |
| llama.cpp ROCm decodes about 26% faster than the Vulkan build on this card | **Wrong as a general claim.** Holds for the 26B MoE (+25.1%); the 7B and 14B dense are about 4% slower and the 30B MoE 11.9% slower | Repeated A/B, 4 models, [ROCM-VS-VULKAN.md](ROCM-VS-VULKAN.md). The first single run used only the 26B MoE |
| ROCm gives a large speedup over Vulkan on long prompts and agent loops (Flash Attention on) | Confirmed (one machine) | 3.6x to 16.7x faster cold prefill at 4K to 16K; 7.9x to 18.4x faster TTFT in the deepest agent round. [ROCM-VS-VULKAN.md](ROCM-VS-VULKAN.md) |
| The long-context gap comes from Vulkan's Flash Attention kernel on RDNA2, not a CPU fallback | Confirmed | `GGML_SCHED_DEBUG=2`: all attention nodes on `ROCm0` / `Vulkan0`. `llama-bench`: Vulkan with FA on is 4.5x to 9.7x slower at 4K to 16K than with FA off |
| The "Flash Attention over K/V rows is assigned to device CPU" start-up warning is harmless | Confirmed | It only disables an optional K/V-rows form that neither AMD backend supports (llama.cpp b12921 `src/llama-context.cpp` L644-705, `ggml-vulkan.cpp` L17516-17520, `ggml-cuda/fattn.cu` L769-772; citations rechecked against the tag) |
| `llama-server` can skip the prompt cache when round 2 is much longer than round 1 | Confirmed | Default `slot_prompt_similarity` is 0.1 (`common/common.h` L738 at b12921); sending `"id_slot": 0` fixes it |
| Turning Flash Attention off in `llama-server` at 32K makes both builds slower | Confirmed (measured), cause unverified | Suspected multi-slot unified KV cache; `-np 1` / `--no-kv-unified` not yet tested |
| ROCm decode drops to 21.2 tok/s in the 30B MoE agent rounds (vs 110.7 short-prompt) | Measured, cause unknown | [ROCM-VS-VULKAN.md](ROCM-VS-VULKAN.md) |
| The slow CPU Whisper run is a quirk of this nightly build | Unverified | Cause not investigated |
| PyTorch has no flash or memory-efficient attention kernel for gfx103X in this build | Confirmed (warning); cause from upstream | `Torch was not compiled with memory efficient attention`. Those kernels come from AOTriton, and [TheRock #1925](https://github.com/ROCm/TheRock/issues/1925) tracks building it for gfx101X/gfx103X; a maintainer called gfx10 support "questionable" without matrix (WMMA) hardware. No fix had landed when checked on 2026-12-10 |

## Voice models on ROCm PyTorch (2026-12-11)

Measured on the same PC in a second environment built from the same pinned wheels. Numbers in [BENCHMARKS.md](BENCHMARKS.md#voice-models-on-rocm-pytorch).

| Finding | Status | Evidence |
|---|---|---|
| Chatterbox Turbo text-to-speech runs faster than real time on the RX 6800 XT in fp32 | Confirmed | Warm RTF 0.36 (mean of 3), first audio 0.91 s; transcribing the output with Whisper `base.en` showed clean speech |
| MIOpen stalls on every new length of a 1D convolution; `torch.backends.cudnn.enabled = False` avoids it | Confirmed (one model) | Chatterbox Turbo's vocoder took 3.6 to 4.2 s per unseen length with MIOpen and 0.19 to 0.20 s with it off; warm RTF went from 1.16 to 0.36 |
| `torch.cuda.empty_cache()` does not hand VRAM back to Windows | Confirmed | 2.40 to 3.19 GB stayed in use (Windows GPU memory counter) after `empty_cache()` in all 6 ROCm runs; ending the process freed it in 26 to 85 ms |
| bf16 inference works on gfx1030 | Confirmed (one model) | Qwen3-TTS 0.6B ran in bf16 with no HIP errors and clean speech |
| fp16 breaks some speech models | Confirmed | Chatterbox in all-fp16 produced garbled audio (word error rate 42% to 167%); Qwen3-TTS in fp16 overflowed during sampling (`torch.multinomial`) and failed with `hipErrorLaunchFailure` |
| Whisper large-v3-turbo on ROCm PyTorch is slower than whisper.cpp on Vulkan | Confirmed | 0.60 s vs 0.39 s (8.8 s clip), 2.63 s vs 1.48 s (66.3 s clip), +3.71 vs +1.86 GB peak VRAM, same word error rate |
| ROCm PyTorch and a llama.cpp ROCm server can share the GPU in separate processes | Confirmed | 4B model on `llama-server` b13132 plus Chatterbox Turbo, 10.1 GB peak, no HIP errors |
| `chatterbox-tts` 0.1.7 pins `torch==2.6.0`, which replaces the ROCm build if installed normally | Confirmed | Installed with `--no-deps` after its other dependencies to keep `2.10.0+rocm7.12.0a20260204` |

## Routes we looked at and did not use

| Route | Why not | Status |
|---|---|---|
| [speedstu/cuda-for-amd-windows](https://github.com/speedstu/cuda-for-amd-windows) (ZLUDA) | Its README validates only the RX 9060 XT and doesn't mention the RX 6800 XT or gfx1030. It targets CUDA-enabled LibTorch (C++), not Python PyTorch | Confirmed from its README (not run) |
| Official AMD Windows PyTorch wheels | RDNA3/RDNA4 only | Confirmed |

## Related work by others

- [vLLM + ROCm on Windows for RX 6750 XT (gfx1031)](https://forum.level1techs.com/t/guide-poc-native-vllm-rocm-7-15-on-windows-11-for-amd-rx-6750-xt-rdna2-no-wsl2-54-2-tok-s/253889), a self-built route on a neighboring RDNA2 chip, with a [GitHub repo](https://github.com/sebastianmechno-sys/vllm-rocm-windows-rdna2). Not tested by us.
