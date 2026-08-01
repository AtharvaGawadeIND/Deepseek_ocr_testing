# DeepSeek OCR Pipeline

Turns a handwritten/typed PDF or image into a plain `.txt` transcription,
using a locally-running DeepSeek-OCR model (served via Ollama) — with an
optional layer that detects number-like regions (page numbers, marks, roll
numbers, dates) and re-OCRs just those at higher resolution for better
digit accuracy.

---

## 1. What this actually does

For every page of your input:

1. **Primary extraction (always runs, this is your main output):**
   The full page image is sent to DeepSeek-OCR once with the prompt
   `"Free OCR."` — the model's own documented prompt for plain text
   extraction, no custom instructions. This result is the *only* thing
   written to `extracted_text.txt`.

2. **Number detection layer (runs alongside, never touches the file above):**
   The same page is sent a second time with DeepSeek-OCR's
   `"<|grounding|>Convert the document to markdown."` prompt, which makes
   the model tag each region it finds with a type and a bounding box.
   Each region is checked — if it's short and mostly digits (page numbers,
   marks, dates, roll numbers), it's flagged as `"number"`, re-cropped
   from the full-resolution page at 3x zoom with extra contrast, and
   re-OCR'd on its own. Small digits get blurred out in a full-page pass;
   giving them a dedicated close-up look fixes that.

Because these two passes are independent, if the grounding pass fails,
returns nothing useful, or the model hallucinates on it — your main
`extracted_text.txt` is completely unaffected. Worst case you just don't
get boxes/number files for that page.

---

## 2. Requirements & installation

### 2.1 Python packages

```bash
pip install -r requirements.txt
```

`requirements.txt` contents:

```
pymupdf>=1.24.0
pillow>=10.0.0
numpy>=1.24.0
requests>=2.31.0

# only needed for CONFIG["mode"] = "lines"
torch>=2.0.0
python-doctr[torch]>=0.8.0
```

If you never plan to use `mode = "lines"`, you can skip `torch` and
`python-doctr` entirely — the default `"grounded"` mode and `"whole_page"`
mode don't need them.

### 2.2 Ollama (runs the OCR model locally)

1. Install Ollama: https://ollama.com (Windows/Mac/Linux installers)
2. Pull the model:
   ```bash
   ollama pull deepseek-ocr
   ```
3. Start the server — **leave this running in its own terminal window**
   the entire time you run the pipeline:
   ```bash
   ollama serve
   ```
   The script talks to it at `http://localhost:11434/api/generate`. If
   this terminal is closed, every OCR call in the script will fail.

---

## 3. Running it

In a **second** terminal (the first is busy running `ollama serve`):

```bash
python deepseek_ocr_pipeline.py sample.pdf
python deepseek_ocr_pipeline.py sample.png
```

Supported input types: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`,
`.tiff`, `.webp`.

Progress prints to the console per page: how many grounding regions were
found, how many were flagged as numbers, and timing. At the end:

```
Saved to: output/extracted_text.txt
```

---

## 4. File structure

Each run creates an `output/` folder next to wherever you ran the script,
containing everything for that input file. If you're running multiple
separate tests (like a `test1/`, `test2/`, `test3/` setup), keep each
input + script + output grouped in its own folder like this:

```
project/
├── test1/
│   ├── sample.pdf                     <- your input for this test
│   ├── deepseek_ocr_pipeline.py       <- copy of the script
│   └── output/                        <- generated automatically
│       ├── extracted_text.txt         <- MAIN OUTPUT — final transcription
│       ├── page_1_boxes.png           <- page 1 with labeled boxes drawn
│       ├── page_1_raw.txt             <- page 1's raw grounding response (debug)
│       ├── page_1_numbers.txt         <- page 1's detected numbers (if any)
│       ├── page_2_boxes.png
│       ├── page_2_raw.txt
│       ├── page_2_numbers.txt
│       └── ...                        <- one set of the above per page
│
├── test2/
│   ├── sample.pdf
│   ├── deepseek_ocr_pipeline.py
│   └── output/
│       └── ...
│
└── test3/
    ├── sample.pdf
    ├── deepseek_ocr_pipeline.py
    └── output/
        └── ...
```

Since `output/` is created relative to the current working directory,
running the script from inside each `testN/` folder naturally keeps
everything separated — no extra setup needed.

### What each output file is for

| File | Contents | When it appears |
|---|---|---|
| `extracted_text.txt` | The final transcription, one `===== PAGE N =====` block per page | Always |
| `page_N_boxes.png` | The page image with red boxes + `text`/`number` labels drawn on detected regions | Only in `"grounded"` mode |
| `page_N_raw.txt` | The model's raw, unparsed grounding response — for debugging whether tags were returned at all | Only in `"grounded"` mode |
| `page_N_numbers.txt` | For each detected number region: the raw OCR guess, the refined high-res re-OCR result, and its coordinates | Only in `"grounded"` mode, and only if any number regions were found |

---

## 5. Configuration (`CONFIG` dict at the top of the script)

| Key | Default | Meaning |
|---|---|---|
| `dpi` | `300` | Resolution PDF pages are rendered at before OCR |
| `output_dir` | `"output"` | Where all output files are written |
| `ollama_url` | `http://localhost:11434/api/generate` | Ollama's local API endpoint |
| `ollama_model` | `"deepseek-ocr"` | Model name as pulled via `ollama pull` |
| `mode` | `"grounded"` | `"grounded"` (default, described above) / `"whole_page"` (single plain OCR call, no boxes/numbers) / `"lines"` (old per-line-crop mode, debugging only) |
| `plain_prompt` | `"Free OCR."` | Prompt used for the primary, reliable text extraction |
| `grounding_prompt` | `"<|grounding|>Convert the document to markdown."` | Prompt used only for region/number detection |
| `coord_scale` | `1000` | Normalization scale of the model's bounding-box coordinates — see note below |
| `number_digit_ratio` | `0.6` | A region is classified `"number"` if ≥60% of its alphanumeric characters are digits |
| `number_max_chars` | `25` | Regions longer than this are never classified as `"number"`, even if digit-heavy |
| `number_upscale` | `3` | How much a flagged number region is enlarged before the refinement re-OCR |
| `number_padding` | `10` | Extra pixels added around a number region's box before cropping, so digits aren't cut off |

---

## 6. Known limitations / troubleshooting

- **DeepSeek-OCR is a young, sometimes unstable model.** There are open,
  unresolved reports of it hallucinating or looping on certain document
  types (forms, tables) even with correct prompts, both via Ollama and
  other runtimes. If `extracted_text.txt` looks garbled for a page, that
  is a model limitation, not something fixable by tweaking this script —
  the fallback at that point is trying a different OCR engine (e.g. the
  `doctr`-based `"lines"` mode already included) for that page.

- **No boxes appear in `page_N_boxes.png`:** check `page_N_raw.txt` for
  that page. If it has zero `<|ref|>`/`<|det|>` tags, the model ignored
  the grounding instruction and returned plain text instead — this
  doesn't affect `extracted_text.txt`, only the box/number layer.

- **Boxes look misaligned / off-position:** DeepSeek-OCR's coordinate
  system is normalized (documented as roughly 0–1000) but involves an
  internal dynamic-resize step before the model ever sees your image.
  This script assumes coordinates map linearly onto your page's pixel
  dimensions. If boxes are consistently offset or scaled wrong, adjust
  `CONFIG["coord_scale"]`.

- **It's slow:** each page in `"grounded"` mode makes at least 2 OCR
  calls (plain + grounding), plus one more per detected number region.
  `"whole_page"` mode is faster (1 call per page) if you don't need
  boxes or number refinement. Running Ollama on GPU instead of CPU is
  by far the biggest speed factor, if available on your machine.
