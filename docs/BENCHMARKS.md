# Benchmarks

All numbers are from **one machine**: RX 6800 XT 16 GB, Ryzen 7 7800X3D, 32 GB RAM, Windows 11. Treat them as a data point, not a guarantee. Add your own in [TEST-REPORTS.md](TEST-REPORTS.md).

## PyTorch checks

PyTorch `2.10.0+rocm7.12.0a20260204`. All of these passed.

| Check | Result |
|---|---|
| `torch.cuda.is_available()` | `True`, device `AMD Radeon RX 6800 XT`, capability (10, 3) |
| fp32 matmul 1000x1000, element-wise ops | Pass |
| GPU memory test | 16368 MB reported |
| fp16 matmul 1024x1024 | Pass |
| fp16 `Conv2d(16, 32, 3)` on a 1x16x64x64 input | Pass (output 1x32x62x62) |
| fp16 `scaled_dot_product_attention`, shape 1x8x128x64 | Pass (uses the math fallback, see warning below) |

Warnings seen: `xnack 'Off' was requested for a processor that does not support it` (harmless on gfx1030) and `Torch was not compiled with memory efficient attention` (attention falls back to the math backend, so it is slower and uses more VRAM on long sequences).

## Speech-to-text (Whisper)

- Model: `openai/whisper-small` via Hugging Face `transformers` 5.27.0, fp16 on the GPU, `chunk_length_s=30`, one warm-up run before timing.
- Input: 19.5 seconds of speech.
- **GPU: 1.17 s** (about 17x faster than real time). The transcript was correct.
- **CPU comparison: not measured.** The fp32 CPU run used about 90% CPU for over 2 minutes without finishing and was stopped. Cause unknown.

## Voice models on ROCm PyTorch

Measured on 2026-12-11 on the same PC, in a second environment built from the same nightly wheels (`torch 2.10.0+rocm7.12.0a20260204`). Each warm number is the mean of 3 runs after a cold run.

- **RTF** (real-time factor) is generation time divided by audio length: lower is faster, and below 1.0 is faster than real time.
- **First audio** is how long a short test phrase took to start playing.
- Speech was checked by transcribing it back with Whisper `base.en`.

| Model | Setting | Warm RTF | First audio | VRAM loaded / peak | Result |
|---|---|---|---|---|---|
| Chatterbox Turbo (`ChatterboxTurboTTS`) | fp32, `torch.backends.cudnn.enabled = False` | **0.36** | **0.91 s** | +4.3 / +5.3 GB | Clean speech. Best result |
| Chatterbox Turbo | fp16 text model, fp32 vocoder, MIOpen off | 0.38 | 0.97 s | +4.4 / +4.9 GB | Works, a little less clear |
| Chatterbox Turbo | fp32, MIOpen on (the default) | 1.16 | 3.97 s | +4.3 / +5.7 GB | Clean, but stalls 3.6 to 4.2 s on every new input length |
| Chatterbox Turbo | everything fp16 | 0.96 | 4.00 s | +4.4 / +5.0 GB | Garbled |
| Chatterbox 0.1.7 (`ChatterboxTTS`) | fp32 | 1.79 | 4.94 s | +3.1 / +4.8 GB | Clean, slower than real time |
| Qwen3-TTS 0.6B Base | bf16, MIOpen off | 2.80 | 8.14 s | +2.3 / +3.0 GB | Clean, slow |
| Qwen3-TTS 0.6B Base | fp16 | crash | crash | | `hipErrorLaunchFailure` (fp16 overflow while sampling) |

For comparison, Chatterbox Turbo as an ONNX model (Q4F16) on the CPU (8 threads) ran at RTF 0.69 to 0.78, with first audio after 1.9 to 2.05 s.

**Speech-to-text, Whisper large-v3-turbo** (Hugging Face `transformers`, fp16, SDPA) on ROCm: 0.60 s for an 8.8 s clip and 2.63 s for a 66.3 s clip, with +3.71 GB peak VRAM. whisper.cpp's **Vulkan** build was faster on the same clips (0.39 s and 1.48 s), used half the peak VRAM (+1.86 GB) and had the same word error rate. For speech-to-text on this card, whisper.cpp with Vulkan is the better choice.

**Two GPU apps at once:** a llama.cpp ROCm `llama-server` (b13132, 4B model, +3.9 GB VRAM) and the ROCm PyTorch text-to-speech process (+4.8 GB) ran side by side with no HIP errors, peaking at 10.1 of 16 GB. Text-to-speech first audio stayed at 0.89 s, and the LLM generated at 88.5 tok/s.

**Freeing VRAM:** after `del model`, `gc.collect()` and `torch.cuda.empty_cache()`, Windows still showed 2.4 to 3.2 GB in use in all 6 ROCm runs. Ending the process freed it in 26 to 85 ms.

## llama.cpp: ROCm vs Vulkan

Repeated, interleaved A/B test: llama.cpp b12921 (official ROCm and Vulkan zips), 4 models (7B dense, 14B dense, 26B MoE, 30B MoE), median of 3 runs after a discarded warm-up. Full tables, method, source-code checks and caveats: [ROCM-VS-VULKAN.md](ROCM-VS-VULKAN.md).

| Test (`llama-server`, Flash Attention on) | ROCm compared with Vulkan |
|---|---|
| Cold prompt processing, ~4K tokens | 3.6x to 8.6x faster (4 models) |
| Cold prompt processing, ~16K tokens | 6.6x to 16.7x faster (3 models; the 14B ran at 4K only) |
| Multi-turn agent loop, time to first token in the deepest round | 7.9x to 18.4x faster |
| Short-prompt generation (decode) | Mixed: +25.1% (26B MoE), -3.5% / -3.7% (14B / 7B dense), -11.9% (30B MoE) |
| Time to first token, short prompt | 29% to 56% lower |

- **Why the gap is so big:** Vulkan's Flash Attention kernel slows down sharply at long context on RDNA2. Attention does **not** fall back to the CPU on either build (checked with `GGML_SCHED_DEBUG=2`).
- **Vulkan with Flash Attention off** closes most of the gap in `llama-bench`: comparing each build at its best setting, ROCm still processes prompts 13% to 45% faster, and generation is within 5%. In `llama-server` at 32K context, though, turning Flash Attention off made **both** builds slower. Not yet explained.
- **Decode is not faster across the board.** Pick ROCm for long prompts and agent loops; for short chats the two builds are close.

### Earlier single run (superseded)

This was the first comparison, one run through the benchmark tab of a llama.cpp front end. The repeated test above agrees for this model (+25.1% decode) but shows the decode gain does not hold on every model.

Same llama.cpp release (b12921), same model, same settings. Only the GPU build differs.

- Model: gemma-4-26B-A4B (mixture of experts, IQ3_S GGUF, 11.38 GB)
- Context: 32,586 tokens, reasoning level "xhigh", four coding prompts, run through the benchmark tab of a llama.cpp front end

| Prompt | Vulkan tok/s | Vulkan TTFT | ROCm tok/s | ROCm TTFT |
|---|---|---|---|---|
| C# Thread-Safe LRU Cache | 89.5 | 1.13 s | 111.1 | 0.15 s |
| Find & Fix Subtle Bug | 84.5 | 0.27 s | 109.5 | 0.18 s |
| Binary File Header Parser | 91.4 | 0.24 s | 113.0 | 0.15 s |
| SQL Window Query | 86.5 | 0.22 s | 109.7 | 0.14 s |
| **Average** | **88** | **0.46 s** | **110.8** | **0.16 s** |

- Total time: Vulkan 73.6 s (6,243 tokens), ROCm 57.9 s (6,318 tokens). The two runs generated different text, so token counts differ.
- **Decode: about +23 tok/s (+26%) on ROCm**, consistent across all four prompts.
- The Vulkan average TTFT is inflated by the first prompt (1.13 s), probably warm-up. Without it, Vulkan averages about 0.24 s against 0.16 s for ROCm, so the real TTFT gap is about 35%, not half.
- These prompts are short. Long prompts are covered by the repeated test above.

## llama-bench

Reported from a `llama-bench` run (ROCm build, `-fa 1`) with a Qwen3-4B Q6_K model:

| Test | Speed |
|---|---|
| pp512 (prompt processing) | 2,374.85 tok/s |
| tg64 (generation) | 116.00 tok/s |

## Dense 14B model and VRAM

DeepSeek-R1-Distill-Qwen-14B, Q4_K_S, 7.98 GB, ROCm build:

- Short reply (14 tokens): 67.8 tok/s. Very short replies read high, so don't treat this as the steady rate.
- About **37 tok/s** with a roughly 6K-token prompt.
- With context set to 131,072, VRAM use was **15.7 of 16 GB**. The big context reservation, not the model, takes most of that.

## Agent-style run (ROCm)

gemma-4-26B-A4B with 23 tools loaded, 32K context, prompt cache warm: a request that read a file and wrote a summary used 7,223 prompt tokens and 1,129 generated tokens and finished in **12.99 s**, at about 100 tok/s for the answer.

This single run was not measured against Vulkan. The repeated A/B test later measured agent-loop rounds head to head: ROCm reached the first token 7.9x to 18.4x sooner in the deepest round (see [ROCM-VS-VULKAN.md](ROCM-VS-VULKAN.md)).

## Notes on reading the numbers

- Speeds reported over very short outputs (a handful of tokens) can be misleadingly high. Prefer long generations.
- "Cached" TTFT means most of the prompt was already in the KV cache. A cold long prompt will be slower.
