# ROCm vs Vulkan on an RX 6800 XT (RDNA2): llama.cpp b12921 findings

**Date:** 2026-12-10 · **Status:** measured on one machine; each claim is labeled **confirmed** or **unverified**. Summary in [BENCHMARKS.md](BENCHMARKS.md).

## TL;DR

With Flash Attention **on** in `llama-server`, ROCm on an RX 6800 XT (RDNA2) is:

- **3.6× to 16.7× faster** than Vulkan at cold long-prompt prefill (4K–16K tokens) across 4 models (7B dense, 14B dense, 26B MoE, 30B MoE). The gap grows with context length.
- **7.9× to 18.4× faster** on deep multi-turn agent/tool-loop rounds (e.g., 7B 6-round total: **38.9 s vs 504.4 s**; 30B MoE round 5 TTFT: **10.3 s vs 188.7 s**).
- **Mixed to faster on short-prompt decode:** **+25.1% faster** on Gemma-4-26B MoE (119.8 vs 95.8 tok/s), roughly tied on 7B/14B dense (−3.5% to −3.7%), and −11.9% on Qwen3-Coder-30B MoE (110.7 vs 125.7 tok/s).

The long-context gap comes from **Vulkan's Flash Attention kernel being slow on RDNA2 at long context**, not from attention falling back to the CPU. In single-sequence `llama-bench` with Flash Attention **off**, Vulkan closes most of the gap (ROCm at its best setting still leads prefill by **13–45%**), but in `llama-server` at 32K context turning Flash Attention off made **both** builds slower (see [Open questions](#open-questions)).

## Test setup

| Component | Value |
|---|---|
| GPU | AMD Radeon RX 6800 XT, 16 GB (gfx1030, RDNA2) |
| Driver | AMD Adrenalin 26.9.1 (`32.0.21045.9003`) |
| CPU / RAM | Ryzen 7 7800X3D / 32 GB DDR5 |
| OS | Windows 11 (build 26200) |
| llama.cpp | `b12921` (`08dc1cea9`), official Windows x64 Vulkan and ROCm zips, unmodified |
| ROCm runtime | ROCm 7.12 libraries (`rocblas.dll`, `hipblas.dll`), which the official ROCm zip does not include |
| GPU selection | `HIP_VISIBLE_DEVICES=0` (ROCm) and `GGML_VK_VISIBLE_DEVICES=0` (Vulkan) to hide the Ryzen iGPU, which ROCm lists as device 1 |

**Models**

| File | Type | Size |
|---|---|---:|
| `L3.2-Rogue-Creative-Instruct-Uncensored-Abliterated-7B-D_AU-Q4_k_s.gguf` | 7B dense, Q4_K_S | 4.07 GB |
| `Huihui-Qwen3-14B-abliterated-v2.Q4_K_M.gguf` | 14B dense, Q4_K_M | 8.38 GB |
| `gemma-4-26B-A4B-it-ultra-uncensored-heretic.i1-IQ3_S.gguf` | 26B MoE (4B active), IQ3_S | 11.38 GB |
| `Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf` | 30B MoE (3B active), IQ3_XXS | 11.97 GB |

All layers on the GPU (`-ngl all`), f16 KV cache, reasoning off, temperature 0, seed 42.

---

## Results 1: `llama-server` over HTTP, Flash Attention on (4 models)

Stock `llama-server` with default slots (`-ngl all -fa on --jinja`), driven over the OpenAI-compatible API. Median of 3 runs after one discarded warm-up; ROCm and Vulkan legs were interleaved (A B B A) with VRAM-release waits and cooldowns so heat and background load don't favor one side. **[confirmed]**

"Cold" prefill sends `"cache_prompt": false` plus a unique prefix per repeat so every prompt token is processed.

### Decode & Cold Prefill summary (all 4 models)

| Model | Ctx | Test | ROCm | Vulkan | ROCm vs Vulkan |
|---|---:|---|---:|---:|---|
| **7B dense** (`L3.2-Rogue-7B`) | 32,768 | Decode (256 tok) | 82.3 tok/s (0.12 s TTFT) | 85.5 tok/s (0.17 s TTFT) | −3.7% decode · 29% lower TTFT |
| | 32,768 | Cold Prefill ~4K | 1,261.7 tok/s (3.09 s) | 249.1 tok/s (14.71 s) | **5.1× faster** |
| | 32,768 | Cold Prefill ~16K | 868.0 tok/s (17.73 s) | 70.8 tok/s (206.34 s) | **12.3× faster** |
| **14B dense** (`Qwen3-14B`) | 16,384 | Decode (256 tok) | 49.4 tok/s (0.14 s TTFT) | 51.2 tok/s (0.24 s TTFT) | −3.5% decode · 42% lower TTFT |
| | 16,384 | Cold Prefill ~4K | 752.0 tok/s (6.18 s) | 190.3 tok/s (23.27 s) | **4.0× faster** |
| **26B MoE** (`gemma-4-26B-A4B`) | 20,480 | Decode (256 tok) | **119.8 tok/s** (0.11 s TTFT) | 95.8 tok/s (0.20 s TTFT) | **+25.1% decode** · 45% lower TTFT |
| | 20,480 | Cold Prefill ~4K | 2,238.8 tok/s (2.05 s) | 622.7 tok/s (7.25 s) | **3.6× faster** |
| | 20,480 | Cold Prefill ~16K | 1,974.8 tok/s (9.15 s) | 300.1 tok/s (59.36 s) | **6.6× faster** |
| **30B MoE** (`Qwen3-Coder-30B-A3B`) | 20,480 | Decode (256 tok) | 110.7 tok/s (0.08 s TTFT) | **125.7 tok/s** (0.18 s TTFT) | −11.9% decode · 56% lower TTFT |
| | 20,480 | Cold Prefill ~4K | 1,961.6 tok/s (2.34 s) | 228.1 tok/s (19.27 s) | **8.6× faster** |
| | 20,480 | Cold Prefill ~16K | 1,007.3 tok/s (17.92 s) | 60.3 tok/s (291.83 s) | **16.7× faster** |

### Multi-round Agent / Tool-Loop Replay (KV cache on, `"id_slot": 0`)

A synthetic 6-round conversation in which each round appends a 1K–6K token tool output with a stable prefix (median TTFT of 3 repeats). **[confirmed]**

**7B dense (`-c 32768`, all 6 rounds completed)**

| Round | R1 | R2 | R3 | R4 | R5 | R6 | Total wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROCm | 1.13 s | 1.10 s | 2.55 s | 4.78 s | 8.09 s | **16.22 s** | **38.94 s** |
| Vulkan | 1.43 s | 3.17 s | 17.78 s | 54.77 s | 124.19 s | **298.01 s** | **504.39 s** |
| (cached tokens) | 31 | 89 | 1,557 | 4,420 | 8,684 | 14,309 | — |

By round 6 (~14.3K cached history), Vulkan takes 5 minutes to start answering; ROCm takes 16.2 seconds (**18.4× faster**; **13.0× faster** total).

**26B & 30B MoE (`-c 20480`, rounds 1–5 completed)**
*(Round 6 exceeded the 20,480-token context window on both builds due to tokenizer length, so R1–R5 are shown below.)*

| Model & Build | R1 | R2 | R3 | R4 | R5 | Median round decode |
|---|---:|---:|---:|---:|---:|---:|
| **26B MoE** — ROCm | 0.27 s | 0.94 s | 1.86 s | 2.97 s | **4.50 s** | **99.8 tok/s** |
| **26B MoE** — Vulkan | 0.53 s | 2.57 s | 7.98 s | 17.75 s | **35.36 s** | 72.6 tok/s |
| *(cached tokens)* | *1* | *70* | *2,004* | *5,782* | *11,417* | *(+37.5% decode on ROCm)* |
| **30B MoE** — ROCm | 0.48 s | 0.84 s | 2.30 s | 5.08 s | **10.30 s** | 21.2 tok/s |
| **30B MoE** — Vulkan | 0.73 s | 4.18 s | 25.78 s | 86.62 s | **188.69 s** | **34.9 tok/s** |
| *(cached tokens)* | *9* | *68* | *1,912* | *5,526* | *10,905* | *(18.3× faster R5 TTFT on ROCm)* |

> **Unexplained:** on the 30B MoE, ROCm's median decode during the agent rounds (21.2 tok/s) is far below both its own short-prompt decode (110.7 tok/s) and Vulkan's agent-round decode (34.9 tok/s). The 26B MoE shows no such drop. Cause not investigated. **[unverified]**

---

## Results 2: `llama-bench`, Flash Attention on and off

`llama-bench -p 512,4096,16384 -n 128 -r 3 -fa 0,1`, single sequence (median tok/s). **[confirmed]**

**7B dense**

| Build | FA | pp512 | pp4096 | pp16384 | tg128 |
|---|---|---:|---:|---:|---:|
| ROCm | off | 1,324.27 | 799.25 | 217.40 | 78.90 |
| ROCm | **on** | **1,451.41** | **1,240.17** | **823.36** | 84.51 |
| Vulkan | **off** | 1,289.33 | 1,017.48 | 613.62 | **88.29** |
| Vulkan | on | 1,066.66 | 226.25 | 63.03 | 88.19 |

**26B MoE**

| Build | FA | pp512 | pp4096 | pp16384 | tg128 |
|---|---|---:|---:|---:|---:|
| ROCm | off | 2,237.35 | 1,993.60 | 218.17 | **117.04** |
| ROCm | **on** | **2,615.18** | **2,364.59** | **2,067.97** | 114.92 |
| Vulkan | **off** | 1,806.17 | 1,645.44 | 1,530.28 | 110.55 |
| Vulkan | on | 1,512.81 | 661.99 | 336.11 | 100.80 |

**ROCm vs Vulkan, both with Flash Attention on**

| Model | pp512 | pp4096 | pp16384 | tg128 |
|---|---:|---:|---:|---:|
| 7B dense | 1.36× | 5.48× | 13.06× | −4.2% |
| 26B MoE | 1.73× | 3.57× | 6.15× | **+14.0%** |

**Best setting for each build (ROCm with FA on vs Vulkan with FA off)**

| Model | pp512 | pp4096 | pp16384 | tg128 |
|---|---:|---:|---:|---:|
| 7B dense | +12.6% | +21.9% | +34.2% | −4.3% |
| 26B MoE | +44.8% | +43.7% | +35.1% | +4.0% |

**What this shows**

- **On Vulkan + RDNA2, Flash Attention hurts long prompts badly.** Turning it on makes prefill 4.5× slower at 4K and 9.7× slower at 16K (7B), and 2.5× / 4.6× slower on the MoE. **[confirmed]**
- **On ROCm + RDNA2, Flash Attention helps a lot.** It makes prefill at 16K 3.8× faster (7B) and 9.5× faster (MoE). **[confirmed]**
- **Even comparing each build at its best `llama-bench` setting,** ROCm processes prompts 13–45% faster. Generation is within ±5%. **[confirmed]**

---

## Results 3: `llama-server` with Flash Attention off (7B, `-c 32768`)

Same 4-leg interleaved HTTP plan on 7B (`-c 32768`), comparing `-fa on` vs `-fa off` inside `llama-server`. **[confirmed]**

| Build | FA | Decode (tok/s) | Cold Prefill ~4K (tok/s) | Cold Prefill ~16K (tok/s) | 6-round Agent Replay (total) |
|---|---|---:|---:|---:|---:|
| ROCm | **on** | **82.3** | **1,261.7** | **868.0** | **38.94 s** |
| ROCm | off | 69.2 | 144.1 | 26.6 | 1,114.18 s |
| Vulkan | **on** | **85.5** | **249.1** | **70.8** | **504.39 s** |
| Vulkan | off | 70.1 | 172.9 | 56.6 | 741.63 s |

Unlike single-sequence `llama-bench`, in stock `llama-server -c 32768`, turning Flash Attention off made **both** Vulkan and ROCm slower on every test.

---

## The "Flash Attention over K/V rows is assigned to device CPU" warning

Both builds log this when `llama-server` starts with Flash Attention on:

```text
resolve_fused_ops: layer 0 is assigned to device ROCm0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
```

**It does not mean attention runs on the CPU.** **[confirmed]**

- At start-up, `resolve_fused_ops` (`src/llama-context.cpp`, lines 644–705 at `b12921`) probes an optional "K/V rows" sparse form of Flash Attention used when the KV cache is unified (the `llama-server` default). Neither AMD backend supports it:
  - Vulkan rejects `op->src[5] != nullptr` outright (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, lines 17516–17520);
  - the HIP/CUDA backend only enables it on NVIDIA Turing or newer (`ggml/src/ggml-cuda/fattn.cu`, lines 769–772).
- The check turns off **only that optional form** and keeps normal Flash Attention enabled. Normal `ggml_flash_attn_ext` still runs on the GPU.
- Live check with `GGML_SCHED_DEBUG=2`: all 67 attention nodes on the 7B and all 30 on the 26B MoE ran on `ROCm0` / `Vulkan0`, with **0 on the CPU**. This held for `-fa on`, `-fa off`, and `-fa auto`, and for `f16`, `q8_0`, and `q4_0` KV cache.

Source: <https://github.com/ggml-org/llama.cpp/blob/b12921/src/llama-context.cpp#L644-L705>

---

## Side finding: `llama-server` can skip your cached prompt

In a multi-turn conversation, round 2 initially got **0 cached tokens** even though its prompt started with round 1's exact prompt. **[confirmed]**

- **Cause:** `llama-server` picks a slot by how much of the new prompt it already has cached. The default threshold, `slot_prompt_similarity`, is `0.1` (`common/common.h`, line 738). A short first message (86 tokens) followed by a large tool result (1,552 tokens) scores `86 / 1,552 = 0.055`, which is below `0.1`. The server therefore picks an empty slot via LRU and reprocesses everything (`tools/server/server-slot-sched.cpp`, lines 399–441 at `b12921`).
- **Fix:** send `"id_slot": 0` in the request (or run the server with one slot). Round 2 then reused 89 cached tokens on 7B (and 68–70 on the MoE models).

This can affect any client that sends a short first prompt followed by a large paste or tool output.

---

## Caveats

- **One GPU, one driver, one llama.cpp build:** RX 6800 XT, driver 26.9.1, `b12921`. RDNA3 and RDNA4 cards have matrix hardware that Vulkan's Flash Attention can use, so **don't assume the same gap on a 7900 XTX or 9070 XT.** **[unverified]**
- **16 GB VRAM context limits on ~12 GB MoE models:** At `f16` KV cache, the 26B and 30B MoE HTTP runs used `-c 20480`, which fit rounds 1–5 of the agent loop while round 6 exceeded 20,480 tokens. A `q8_0` KV cache should fit `-c 32768` in VRAM. **[unverified]**
- **Results 1 & 3 use `llama-server` with its default slots** (unified KV cache). With Flash Attention on, the server and `llama-bench` agree closely (7B 16K: ROCm 868 vs 823 tok/s, Vulkan 71 vs 63 tok/s; 26B MoE 16K: ROCm 1,975 vs 2,068 tok/s, Vulkan 300 vs 336 tok/s). With Flash Attention off they diverge sharply (next section).

## Open questions

- **Why ROCm decode drops to 21.2 tok/s in the 30B MoE agent rounds** (see the note under the MoE agent table).
- **Why `llama-server -c 32768` is so slow with Flash Attention off.** At 16K on 7B, Vulkan with FA off reached 56.6 tok/s in `llama-server` vs 613.6 tok/s in `llama-bench` (10.8× apart); ROCm reached 26.6 vs 217.4 (8.2×). Short-prompt generation in `llama-server` also dropped, from 85.5 to 70.1 tok/s on Vulkan and from 82.3 to 69.2 tok/s on ROCm.
  - Suspected cause: the default multi-slot unified KV cache + non-FA dense attention scratchpad at 32K. **[unverified]**
  - Until a run with one slot (`-np 1`) or `--no-kv-unified` is done, don't read the server results as "Vulkan can't be fixed by turning Flash Attention off".
  - If `-np 1` / `--no-kv-unified` closes that gap, single-user Vulkan setups on RDNA2 would be better off with Flash Attention **off**, narrowing ROCm's lead to roughly the 13–45% seen in `llama-bench`.

## Reproduce

```powershell
# ROCm build (ROCm runtime DLLs must be on PATH, e.g. C:\ROCm\7.12\libraries\bin)
$env:HIP_VISIBLE_DEVICES = "0"
.\llama-bench.exe -m <model.gguf> -p 512,4096,16384 -n 128 -r 3 -fa 0,1 -o json

# Vulkan build
$env:GGML_VK_VISIBLE_DEVICES = "0"
.\llama-bench.exe -m <model.gguf> -p 512,4096,16384 -n 128 -r 3 -fa 0,1 -o json

# Server (either build), for the HTTP tests
.\llama-server.exe -m <model.gguf> -c 32768 -ngl all -fa on --jinja --port 8080
```

For cold prefill over HTTP, send `"cache_prompt": false` and start each prompt with a unique string. For multi-turn cache-reuse tests where round 2 is >10× longer than round 1, include `"id_slot": 0`. Read `timings.prompt_per_second`, `timings.predicted_per_second`, and `timings.cache_n` from the response.
