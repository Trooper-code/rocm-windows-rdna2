# Known issues and risks

## Risks

1. **Unofficial.** AMD's official Windows PyTorch builds cover only RDNA3 and RDNA4 ([AMD support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)). AMD's Windows HIP SDK tables for [7.1.1](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.1.1/reference/system-requirements.html) and [7.2.0](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html) mark the RX 6000 series unsupported, although one AMD page for 7.2.1 still lists gfx1030 as supported (see [RESEARCH.md](RESEARCH.md)). This setup works because AMD's nightly builds include gfx103X. Nothing guarantees they keep doing so.
2. **The nightly source is a `v2-staging` URL** (`https://rocm.nightlies.amd.com/v2-staging/gfx103X-dgpu/`). It may change or disappear. The exact pinned wheels this guide uses could still be installed into a fresh environment on 2026-12-11. Newer nightlies (ROCm 7.13 builds) are on the same index but haven't been tested here.
3. **Part 1 depends on a third-party repo.** [RCOm-windows-gfx1030](https://github.com/ssubedir/RCOm-windows-gfx1030) shows no license file and has had little recent activity. If it disappears, this guide's Part 1 breaks. A standalone install that uses the nightly index directly would remove that dependency, but it hasn't been written and tested yet.
4. **Tested on one card.** The RX 6800 XT is the only confirmed GPU.

## Quirks we hit

| Problem | What to do |
|---|---|
| Setup says "UV is not installed or not in PATH" right after installing `uv` | Close the terminal window completely and open a new one. |
| After `activate.bat`, `$env:NAME = "x"` fails with "The filename, directory name, or volume label syntax is incorrect" | `activate.bat` drops you into a cmd-style prompt. Use `set NAME=x`. |
| `activate.bat` banner says `GPU: RX 6800 (gfx1030)` and a fixed Python version | The banner is hardcoded text. Check the real values with `hipInfo.exe` and `python --version`. |
| `torch.version.hip` reports `7.2.0` although the environment is labelled ROCm 7.12 | Cosmetic mismatch, the GPU still works. |
| `llama-cli --list-devices` prints `(none)` with the official llama.cpp ROCm zip | The zip doesn't bundle `rocblas.dll` or `hipblas.dll` (it probably expects a HIP SDK install to provide them). Do Part 2 of [SETUP.md](SETUP.md) and open a new terminal. |
| A normal CPU-only `python` is used instead of the ROCm one, with "Torch not compiled with CUDA enabled" | The environment isn't active. Your prompt should start with `(.venv-nightly)`. |
| Two GPUs show up | The integrated GPU of a Ryzen CPU is device 1. Use `HIP_VISIBLE_DEVICES=0`. |
| VRAM almost full with a modest model | The context size is probably set to the model maximum (for example 131,072). Lower it. |
| Long prompts are very slow on the llama.cpp **Vulkan** build | Vulkan's Flash Attention is slow at long context on RDNA2. Use the ROCm build, or on Vulkan try `-fa off`. See [ROCM-VS-VULKAN.md](ROCM-VS-VULKAN.md). |
| `llama-server` logs "Flash Attention over K/V rows is assigned to device CPU" | Harmless. Attention still runs on the GPU; only an optional NVIDIA-only variant is turned off. |
| A follow-up message reprocesses the whole conversation in `llama-server` | Happens when the new prompt is more than 10x longer than the cached one. Send `"id_slot": 0` in the request, or run the server with one slot (`-np 1`). |
| llama.cpp fails to load a new model with `unknown pre-tokenizer type` | Your llama.cpp release is older than the model. Use a newer release's ROCm zip, for example b12969 or later for Qwen4. The same system-wide runtime works with it. |
| Installing a package replaced the ROCm PyTorch with a CPU build | Some packages pin their own `torch` version (for example `chatterbox-tts` 0.1.7 pins `torch==2.6.0`). Install their other dependencies first, then the package itself with `--no-deps`. Check that `python -c "import torch; print(torch.__version__)"` still contains `+rocm`. |
| Audio models stall for 3 to 4 seconds on every new input length | MIOpen (AMD's convolution library) searches for a kernel for each new shape of a 1D convolution. Put `torch.backends.cudnn.enabled = False` before loading the model, so PyTorch skips MIOpen and uses rocBLAS. For Chatterbox Turbo this cut that step from 3.6 to 4.2 s per new length to about 0.2 s. |
| VRAM stays in use after `del model` and `torch.cuda.empty_cache()` | In every test, 2.4 to 3.2 GB stayed allocated in Windows until the Python process ended. Ending the process frees it within about 0.1 s. Run GPU work in its own process if another app needs the VRAM back. |
| fp16 gives garbled audio or `hipErrorLaunchFailure` | Seen with Chatterbox (garbled speech) and Qwen3-TTS (fp16 overflow during sampling). Use fp32, or bf16 where the model supports it. Qwen3-TTS ran cleanly in bf16. |

## Open questions (unresolved)

- **Slow CPU path.** A Whisper-small run on the CPU in this environment used about 90% CPU for over 2 minutes without finishing. Cause unknown. This does not affect GPU use.
- **Possible hang on exit.** After one test script the Python process may not have exited on its own. Not confirmed. The scripts in this repo end with `os._exit(0)` as a precaution.
- **No memory-efficient or flash attention** in this build. Attention uses the math fallback. It needs AMD's AOTriton kernels to be built for gfx103X, which [TheRock issue #1925](https://github.com/ROCm/TheRock/issues/1925) tracks. No fix had landed when we checked on 2026-12-10.
- **llama-server with Flash Attention off is slower than expected** at 32K context on both builds. Untested fix: `-np 1` or `--no-kv-unified`.
- **ROCm decode drop on the 30B MoE** during long agent loops (21.2 tok/s vs 110.7 on short prompts). Cause unknown.
- **Not tested:** training and backward passes, `torch.compile`, Triton kernels, image generation, long-running stability, multi-GPU. bf16 was only tested for inference in one model (Qwen3-TTS 0.6B). The largest PyTorch models tested so far are speech models (Whisper large-v3-turbo, Chatterbox Turbo), using up to about 5 GB of VRAM.
