# DeepSeek-OCR (Transformers backend) — Setup & Run Guide for NVIDIA GPU

This guide is for running `deepseek_ocr_transformers.py` — the version that
loads DeepSeek-OCR directly via Hugging Face `transformers`, with **no
Ollama required**. This path needs a real NVIDIA GPU because `flash-attn`
(a hard dependency) does not run on CPU.

---

## 0. Before you start

Make sure you actually have an NVIDIA GPU on this machine, with the
NVIDIA driver already installed. Check:

```bash
nvidia-smi
```

You should see your GPU listed along with a CUDA version number
(needs to be **11.8 or higher**). If this command fails or shows
nothing, stop here and fix the driver install first — nothing below
will work without this.

---

## 1. Create a clean virtual environment (recommended)

Keeping this in its own environment avoids version conflicts with
anything else installed on the machine — `flash-attn` in particular is
picky about exact torch/CUDA version matches.

```bash
python -m venv deepseek-ocr-env
```

Activate it:

```bash
# Windows
deepseek-ocr-env\Scripts\activate

# Linux / Mac
source deepseek-ocr-env/bin/activate
```

You should see `(deepseek-ocr-env)` appear at the start of your
terminal prompt once it's active. Every `pip install` below should be
run with this environment active.

---

## 2. Install PyTorch (CUDA build)

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
```

This installs the CUDA 11.8-compatible build of PyTorch specifically
— installing plain `pip install torch` instead can silently give you
a CPU-only build, which will break `flash-attn` later.

**Verify it can see your GPU** before moving on:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This should print `True` followed by your GPU's name. If it prints
`False`, stop and fix this before continuing — everything after this
step assumes GPU access works.

---

## 3. Install the core Python dependencies

```bash
pip install pymupdf pillow numpy
pip install transformers==4.46.3 tokenizers==0.20.3 einops addict easydict
```

---

## 4. Install flash-attn

```bash
pip install flash-attn==2.7.3 --no-build-isolation
```

This one compiles from source against your installed torch/CUDA
version, so it commonly takes several minutes and needs a compiler
present:

- **Windows:** install "Build Tools for Visual Studio" (the C++ build
  tools workload) if you don't already have it.
- **Linux:** make sure `gcc`/`build-essential` is installed
  (`sudo apt install build-essential` on Debian/Ubuntu).

If this step errors out, it's almost always one of:
- a torch/CUDA version mismatch (double-check step 2's output)
- missing compiler/build tools (see above)
- insufficient RAM during compilation (close other heavy programs, or
  add swap space, and retry)

---

## 5. Get the script and your input file ready

Put `deepseek_ocr_transformers.py` and the file you want OCR'd (PDF or
image) in the same folder, e.g.:

```
project/
├── deepseek_ocr_transformers.py
└── sample.pdf
```

---

## 6. Run it

```bash
python deepseek_ocr_transformers.py sample.pdf
```

or for a plain image:

```bash
python deepseek_ocr_transformers.py sample.png
```

### What you'll see

On the **first run only**, it prints:

```
Loading DeepSeek-OCR model (first run downloads weights)...
```

This downloads several GB of model weights from Hugging Face — how
long this takes depends entirely on your internet connection. After
this first download, the weights are cached locally and future runs
load quickly.

Then, per page, you'll see progress like:

```
Processing page 1
Grounding tags found in raw response: 6
Regions: 6  Numbers detected: 1
Done in 4.2 seconds
```

And at the very end:

```
Saved to: output/extracted_text.txt
```

---

## 7. Check the output before trusting a full batch

An `output/` folder is created next to wherever you ran the command,
containing:

| File | What it is |
|---|---|
| `extracted_text.txt` | **Main output** — the final transcription, one `===== PAGE N =====` block per page |
| `page_N_boxes.png` | Page image with detected regions boxed and labeled `text`/`number` |
| `page_N_raw.txt` | The model's raw grounding response, for debugging |
| `page_N_numbers.txt` | Any detected number regions: raw OCR guess + refined high-res re-OCR + coordinates |

Before running a large batch, open and check on page 1:

- **Does `extracted_text.txt` contain real, sensible text** (not
  garbled or repeating)?
- **Does `page_1_boxes.png` show boxes roughly where expected?**
- **Did the console print anything unusual** — an error, or an
  unexpectedly empty result?

If anything looks wrong, copy the exact console output and/or the
relevant file's content back to me — that's a specific, fixable issue
(e.g. a coordinate scale adjustment or a return-format mismatch in the
model call), not a reason to redo the whole setup.

---

## Troubleshooting quick reference

| Symptom | Likely cause | What to do |
|---|---|---|
| `nvidia-smi` fails | No/broken NVIDIA driver | Install/update the driver before anything else |
| `torch.cuda.is_available()` is `False` | Installed CPU-only torch, or driver/CUDA mismatch | Reinstall torch using the exact command in step 2 |
| `flash-attn` install fails | Missing compiler, or torch/CUDA mismatch | Install build tools (step 4) and re-check step 2's output |
| Script errors on model load | Out of VRAM, or model download interrupted | Close other GPU-using programs; re-run (download resumes/retries) |
| `extracted_text.txt` looks garbled | Known DeepSeek-OCR instability on some documents | Not fixable via config — report back what you see, may need a fallback OCR path |
| No boxes in `page_N_boxes.png` | Model didn't return grounding tags for that page | Check `page_N_raw.txt` — `extracted_text.txt` is unaffected either way |
