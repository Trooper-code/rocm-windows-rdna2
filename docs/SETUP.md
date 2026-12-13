# Setup

Tested on: Windows 11 Pro (build 26200), RX 6800 XT, AMD Adrenalin 26.9.1 (driver version `32.0.21045.9003`). See [TEST-REPORTS.md](TEST-REPORTS.md) for other machines.

## What you need

- A Windows 11 PC with an AMD RDNA2 Radeon card (RX 6000 series).
- A recent AMD graphics driver. The RCOm project asks for Adrenalin 26.1.1 or newer; 26.9.1 was used here.
- Several GB of free disk space. The ROCm SDK download alone is about 2.2 GB (core about 0.6 GB, devel about 1.55 GB), plus PyTorch.
- You do **not** need the AMD HIP SDK. It was not installed on the test machine.

## Part 1: PyTorch on the GPU

This part uses the scripts from [ssubedir/RCOm-windows-gfx1030](https://github.com/ssubedir/RCOm-windows-gfx1030). That repo has no license file that we could see, so we link to it instead of copying it.

1. **Install `uv`** (a Python package manager the setup script needs):

   ```powershell
   winget install --id=astral-sh.uv -e
   ```

   Then **close the terminal window completely and open a new one.** An already-open window can't see the new `uv`, and setup stops with "UV is not installed or not in PATH".

2. **Check that `uv` works** in the new window:

   ```powershell
   uv --version
   ```

3. **Clone the RCOm repo and run its setup:**

   ```powershell
   git clone https://github.com/ssubedir/RCOm-windows-gfx1030
   cd RCOm-windows-gfx1030
   .\scripts\setup-nightly.bat
   ```

   It creates a `.venv-nightly` environment with Python 3.12, installs the ROCm 7.12 nightly SDK for gfx103X, and installs PyTorch 2.10.0 and triton-windows. This takes several minutes and downloads multiple GB. Let it finish.

4. **Run its test:**

   ```powershell
   .\scripts\run-test.bat nightly
   ```

   You should see `All Tests Passed!` and your card's name.

5. **Activate the environment:**

   ```powershell
   .\activate.bat
   ```

   Your prompt should now start with `(.venv-nightly)`. This drops you into a cmd-style prompt, so set variables with `set NAME=value`, not `$env:NAME = "value"`.

6. **Run the deeper check** from this repo (fp16 matmul, fp16 convolution, attention):

   ```bat
   python path\to\rocm-windows-rdna2\scripts\check-gpu.py
   ```

### If you also have an integrated GPU

Ryzen CPUs with integrated graphics show up as a second device (for example `gfx1036`). Keep your work on the discrete card:

```bat
set HIP_VISIBLE_DEVICES=0
```

In PowerShell: `$env:HIP_VISIBLE_DEVICES = "0"`.

### Whisper speech-to-text test (optional)

Inside the activated environment:

```bat
uv pip install transformers librosa soundfile
python path\to\rocm-windows-rdna2\scripts\bench_stt.py C:\path\to\speech.wav
```

The first run downloads the Whisper model. After installing, check that PyTorch is still the ROCm build: `python -c "import torch; print(torch.__version__)"` should contain `+rocm`.

## Part 2: System-wide ROCm runtime (optional)

You only need this for **native Windows apps** that use ROCm outside Python, such as the llama.cpp ROCm build. The nightly Python packages already contain a complete user-mode ROCm runtime. This step copies it to a normal folder and puts it on your PATH.

> This changes **your user environment variables** (`PATH`, `ROCM_PATH`, `HIP_PATH`) and copies about 2.6 GB. A backup of your old `PATH` is saved first, and [`scripts/uninstall-system-runtime.ps1`](../scripts/uninstall-system-runtime.ps1) undoes it.

Run in PowerShell, pointing at the `site-packages` folder of the environment from Part 1:

```powershell
.\scripts\install-system-runtime.ps1 -SitePackages "C:\path\to\RCOm-windows-gfx1030\.venv-nightly\Lib\site-packages"
```

By default it copies to `C:\ROCm\7.12`. Pass `-Destination` to change that.

Then **open a new terminal** and check:

```powershell
hipInfo.exe
```

You should see your card listed, for example `AMD Radeon RX 6800 XT`, `gcnArchName: gfx1030`, about 15.98 GB. It should work from any folder.

## Part 3: llama.cpp with ROCm

1. Download the Windows ROCm zip from a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) and unzip it. It's the asset named like `llama-b12921-bin-win-rocm-10.0-x64.zip`.
   - **b12921** is the release all the benchmarks here used. **b13132** was also tested and works with the same runtime.
   - Newer models can need a newer release. For example, Qwen4 GGUFs fail on b12921 with `unknown pre-tokenizer type: 'qwen4'`; support arrived in b12969.
2. Make sure Part 2 is done. The zip includes `ggml-hip.dll`, `amdhip64_7.dll` and `amd_comgr.dll`, but **not** `rocblas.dll` or `hipblas.dll` (checked in the b12921 and b13171 zips). Part 2 puts those on your PATH.
3. Check that the GPU is found, from the folder you unzipped to:

   ```bat
   llama-cli --list-devices
   ```

   You should see a line like `Device 0: AMD Radeon RX 6800 XT, gfx1030 (0x1030) ... VRAM: 16368 MiB`. If it prints `(none)`, the runtime isn't on your PATH. Open a new terminal and recheck Part 2.
4. Run a model. This is an example, so adjust the model path and context to your setup:

   ```bat
   llama-server -m C:\path\to\model.gguf -ngl 99 -c 32768 -fa on --port 8000
   ```

   Keep Flash Attention on (`-fa on`) with the ROCm build: it made 16K-token prompts 3.8x to 9.5x faster in our tests. If you have a Ryzen CPU with integrated graphics, run `set HIP_VISIBLE_DEVICES=0` first so the iGPU is ignored.

**Set the context size on purpose.** At a 131,072-token context, a 7.98 GB model used 15.7 of 16 GB of VRAM, because the full context is reserved up front. Dropping to a smaller context (such as 32K) frees several GB.

## Undoing everything

- Part 2: run `.\scripts\uninstall-system-runtime.ps1` (see the script for options).
- Part 1: delete the `RCOm-windows-gfx1030` folder. Nothing else was installed system-wide except `uv`.
