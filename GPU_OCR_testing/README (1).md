# DeepSeek-OCR Pipeline — Transformers Backend (No Ollama)

Extracts text from a handwritten/typed PDF or image using DeepSeek-OCR
loaded directly via Hugging Face `transformers` — no Ollama server
required. Runs on an NVIDIA GPU.

---

## 1. What it does

Per page, two independent model calls are made:

1. **Plain OCR call** (prompt: `"Free OCR."`) — this is the *only*
   source for `output/extracted_text.txt`, your main output. Confirmed
   working: this call reliably returns real text.

2. **Grounding call** (prompt: `"<|grounding|>Convert the document to
   markdown."`) — used only to try to detect region boxes and flag
   number-like regions (page numbers, marks, roll numbers, dates) for a
   higher-resolution re-OCR pass. Written to separate files
   (`page_N_boxes.png`, `page_N_numbers.txt`). This call is still being
   verified — if it doesn't return usable output, it has **no effect**
   on `extracted_text.txt`.

Both calls print full diagnostics to the console and save their raw
output to `output/_infer_debug/`, so any issue can be pinpointed exactly
rather than guessed at.

**Attention implementation:** the script uses `attn_implementation="eager"`.
This model architecture (`DeepseekOCRForCausalLM`) does not support
`"sdpa"` — confirmed by a runtime error naming this exact limitation —
so `eager` is used as the universally-supported fallback. `flash-attn`
is optional, not required.

---

## 2. Installation

### 2.1 Confirm you have an NVIDIA GPU

```bash
nvidia-smi
```

Must show your GPU with CUDA version ≥ 11.8. If this fails, stop — this
script needs a real GPU (the model runs in bf16 and eager attention is
still meaningfully slower/impractical on CPU for this model size).

### 2.2 (Recommended) Create a clean virtual environment

```bash
python -m venv deepseek-ocr-env

# Windows
deepseek-ocr-env\Scripts\activate

# Linux / Mac
source deepseek-ocr-env/bin/activate
```

### 2.3 Install PyTorch (CUDA build) — do this first, separately

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
```

Verify:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Must print `True` and your GPU's name before continuing.

### 2.4 Install the rest

```bash
pip install -r requirements.txt
```

No `flash-attn` needed for normal operation — see `requirements.txt` for
the optional install command if you want to try it later.

---

## 3. Running it

Put the script and your input file in the same folder:

```
project/
├── deepseek_ocr_transformers.py
└── sample.pdf
```

Run:

```bash
python deepseek_ocr_transformers.py sample.pdf
```

or for a plain image (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`):

```bash
python deepseek_ocr_transformers.py sample.png
```

**First run only:** downloads the model weights (a few GB) from Hugging
Face — takes a few minutes depending on connection, then caches locally.

Per-page console output looks like:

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

## 4. Output file structure

```
output/
├── extracted_text.txt          <- MAIN OUTPUT: final transcription, all pages
├── page_1_boxes.png            <- page 1 with detected regions boxed/labeled (if grounding worked)
├── page_1_raw.txt              <- page 1's raw grounding response (for debugging)
├── page_1_numbers.txt          <- page 1's detected numbers, if any (raw + refined + coords)
├── page_2_boxes.png
├── page_2_raw.txt
├── ...                          <- one set per page
└── _infer_debug/
    ├── page1_plain/             <- diagnostic dump of the plain OCR call
    │   └── input.png
    └── page1_grounding/         <- diagnostic dump of the grounding call
        └── input.png
```

| File | Purpose | Appears when |
|---|---|---|
| `extracted_text.txt` | Your main deliverable | Always |
| `page_N_boxes.png` | Visual check of detected regions | Grounding call returns usable tags |
| `page_N_raw.txt` | Raw unparsed grounding response | Always (even if empty/no tags) |
| `page_N_numbers.txt` | Detected number regions, refined | Only if number regions were found |
| `_infer_debug/pageN_*/` | Diagnostic — what `model.infer()` returned/wrote | Always |

---

## 5. Checking your results (do this before trusting a full batch)

1. Open `output/extracted_text.txt` — is it real, readable text?
2. Open `output/page_1_boxes.png` — are there red labeled boxes, or just
   the plain page?
3. If no boxes, open `output/page_1_raw.txt` — any `<|ref|>`/`<|det|>`
   tags in there, or plain paragraph text only?
4. Keep the full console output handy — the `[pageN_plain]` and
   `[pageN_grounding]` diagnostic lines are the fastest way to pin down
   any issue precisely.

---

## 6. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `nvidia-smi` fails | No/broken NVIDIA driver | Fix driver install first |
| `torch.cuda.is_available()` is `False` | CPU-only torch installed, or driver mismatch | Reinstall using the exact command in 2.3 |
| Error mentioning `attn_implementation` / `scaled_dot_product_attention` | Model doesn't support `sdpa` | Already fixed — script uses `"eager"`. If you still see this, confirm you're running this exact file |
| `extracted_text.txt` empty or garbled | `model.infer()` returning nothing, or model instability on that page | Check the `[pageN_plain]` diagnostic line — was `res` empty? Were files written? Report back the exact printed values |
| No boxes in `page_N_boxes.png` | Grounding call not returning `<|ref|>`/`<|det|>` tags | Does NOT affect extracted_text.txt. Check `page_N_raw.txt` and the `[pageN_grounding]` diagnostic line, report back |
| Runs slowly | `eager` attention is slower than flash-attn | Expected trade-off currently; revisit once core functionality is confirmed |
| `flash-attn` install fails | Missing compiler / version mismatch | Not required — skip it, the script doesn't need it |

---

## 7. Known limitations

- DeepSeek-OCR has open, unresolved community reports of instability
  (hallucination/looping) on some document types, independent of this
  script. If a specific page's text looks wrong, that's a model
  limitation to work around (e.g. re-running that page, or falling back
  to the doctr-based line mode already included in the script), not
  something fixable through configuration alone.
- The grounding/number-detection layer is intentionally kept fully
  separate from the main text extraction specifically so that any issue
  with it can never degrade your actual output.
