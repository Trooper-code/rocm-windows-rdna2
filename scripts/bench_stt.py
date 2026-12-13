"""Time Whisper speech-to-text on your AMD GPU (fp16).

Usage, inside the activated ROCm environment:

    uv pip install transformers librosa soundfile
    python bench_stt.py C:\\path\\to\\speech.wav
    python bench_stt.py C:\\path\\to\\speech.wav openai/whisper-large-v3

The first run downloads the model. A warm-up pass runs before the timed pass.
Part of rocm-windows-rdna2 (MIT license).
"""
import os
import sys
import time

if len(sys.argv) < 2:
    print("Usage: python bench_stt.py <audio file> [model name]")
    print("Example: python bench_stt.py speech.wav openai/whisper-small")
    sys.exit(1)

import torch
import librosa
from transformers import pipeline

audio_path = sys.argv[1]
model_id = sys.argv[2] if len(sys.argv) > 2 else "openai/whisper-small"

if not torch.cuda.is_available():
    print("PyTorch cannot see a GPU. Run check-gpu.py first and fix that.")
    sys.exit(1)

# Whisper expects 16 kHz mono audio.
audio, _ = librosa.load(audio_path, sr=16000, mono=True)
seconds = len(audio) / 16000
print(f"Audio length: {seconds:.1f} s")
print(f"Model: {model_id}")

asr = pipeline(
    "automatic-speech-recognition",
    model=model_id,
    device="cuda:0",
    torch_dtype=torch.float16,
    chunk_length_s=30,
)

asr(audio)  # warm-up: the first call includes kernel setup
torch.cuda.synchronize()
start = time.perf_counter()
result = asr(audio)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print(f"GPU (fp16): {elapsed:.2f} s")
print(f"Real-time factor: {seconds / elapsed:.1f}x faster than real time")
print("Transcript (first 200 characters):")
print(result["text"][:200])

sys.stdout.flush()
# ROCm on Windows can hang while shutting down, so exit immediately.
os._exit(0)
