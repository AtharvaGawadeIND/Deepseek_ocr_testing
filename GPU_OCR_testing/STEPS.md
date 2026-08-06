# DeepSeek-OCR (Transformers backend) — Steps to Run on GPU PC

This is the full, current execution guide for `deepseek_ocr_transformers.py`
as it stands right now. It uses `attn_implementation="eager"` (not
flash-attn), so the setup is a bit simpler than earlier versions of this
guide — no flash-attn compile step needed.

---

## What this script currently does

Per page, it makes two independent model calls:

1. **Plain OCR call** (`"Free OCR."` prompt) → this is the ONLY source
   for `output/extracted_text.txt`, your main deliverable. Confirmed
   working in the last test run.
2. **Grounding call** (`"<|grounding|>..."` prompt) → used only to try
   to detect region boxes + numbers, written to `page_N_boxes.png` /
   `page_N_numbers.txt`. As of the last test, this call is NOT yet
   reliably returning tagged output, so boxes may not appear — this is
   still being diagnosed and does not affect extracted_text.txt.

Both calls also write full diagnostics into
`output/_infer_debug/pageN_plain/` and `output/_infer_debug/pageN_grounding/`
— console prints show exactly what `model.infer()` returned and what
files it wrote, for troubleshooting.

---

## Step 0 — Confirm the GPU is there

```bash
nvidia-smi
```

Confirm your GPU is listed with a CUDA version ≥ 11.8. If this fails,
stop and fix the driver install first.

---

## Step 1 — Create a clean virtual environment (recommended)

```bash
python -m venv deepseek-ocr-env

# Windows
deepseek-ocr-env\Scripts\activate

# Linux / Mac
source deepseek-ocr-env/bin/activate
```

---

## Step 2 — Install PyTorch (CUDA build)

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
```

Verify it sees your GPU before continuing:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Must print `True` + your GPU's name. If `False`, stop and fix this first.

---

## Step 3 — Install the remaining dependencies

```bash
pip install pymupdf pillow numpy
pip install transformers==4.46.3 tokenizers==0.20.3 einops addict easydict
```

**flash-attn is NOT required** — the script uses `attn_implementation="eager"`,
which works without it. (If you want to try squeezing out extra speed
later, flash-attn is still an optional upgrade — but get it working with
eager first.)

---

## Step 4 — Put your files in one folder

```
project/
├── deepseek_ocr_transformers.py
└── sample.pdf                      <- or your image file
```

---

## Step 5 — Run it

```bash
python deepseek_ocr_transformers.py sample.pdf
```

**First run only:** it prints `Loading DeepSeek-OCR model (first run
downloads weights)...` and pulls a few GB from Hugging Face — this
takes a few minutes depending on your connection, then caches locally.

You'll then see, per page:

```
Processing page 1
  [page1_plain] model.infer() returned: '...'
  [page1_plain] files written to output/_infer_debug/page1_plain: [...]
  [page1_grounding] model.infer() returned: '...'
  [page1_grounding] files written to output/_infer_debug/page1_grounding: [...]
Grounding tags found in raw response: N
Regions: N  Numbers detected: N
Done in X.X seconds
```

Ending with:

```
Saved to: output/extracted_text.txt
```

---

## Step 6 — Check the output

```
output/
├── extracted_text.txt              <- MAIN OUTPUT, check this first
├── page_1_boxes.png                <- may or may not have boxes yet
├── page_1_raw.txt                  <- raw grounding response, for debugging
├── page_1_numbers.txt              <- only appears if numbers were detected
└── _infer_debug/
    ├── page1_plain/                <- diagnostic files from the plain OCR call
    └── page1_grounding/            <- diagnostic files from the grounding call
```

**Open and check, in this order:**

1. `output/extracted_text.txt` — is the text correct and readable?
   (This should already be working based on the last test.)
2. `output/page_1_boxes.png` — are there red boxes with `text`/`number`
   labels, or is it just the plain page image with nothing drawn?
3. If no boxes: open `output/page_1_raw.txt` — does it contain any
   `<|ref|>` or `<|det|>` text, or does it look like plain paragraph text?
4. Copy the full console output, especially the `[page1_plain]` and
   `[page1_grounding]` diagnostic lines, and send it back — that pinpoints
   exactly what to fix next for the boxes feature specifically.

---

## Quick troubleshooting reference

| Symptom | What to do |
|---|---|
| `nvidia-smi` fails | Fix GPU driver before anything else |
| `torch.cuda.is_available()` is `False` | Reinstall torch with the exact command in Step 2 |
| Model load errors mentioning `attn_implementation` | Should already be fixed (script uses `"eager"`) — if you still see this, check you're running the exact file linked in this conversation, not an older copy |
| `extracted_text.txt` is empty/garbled | This was the main issue before `save_results=True` was added — should be fixed now; if it regresses, send console output |
| No boxes in `page_N_boxes.png` | Expected, currently being diagnosed — does NOT affect extracted_text.txt. Send the `[pageN_grounding]` console lines + `page_N_raw.txt` contents |
| Runs very slowly | `eager` attention is slower than flash-attn would be — expected trade-off for now. Speed can be revisited once boxes/grounding is confirmed working |
