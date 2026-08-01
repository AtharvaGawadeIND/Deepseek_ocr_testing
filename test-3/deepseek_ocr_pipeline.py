"""
DeepSeek OCR Pipeline (Single File) — with text/number region classification

- Accepts a PDF or a single image (png/jpg/jpeg/bmp/tiff/webp) as input.

- Default mode "grounded": for each page, runs TWO independent OCR calls,
  kept strictly separate so the number/box feature can never touch or
  degrade your main extracted text:
    1. Plain OCR call ("Free OCR.") -> this is the ONLY thing written to
       extracted_text.txt. Same reliable call as whole_page mode.
    2. Grounding call ("<|grounding|>Convert the document to markdown.")
       -> used ONLY to detect region boxes and flag likely "number"
       regions (page numbers, marks, roll numbers, dates — short,
       mostly-digit text). Each flagged number region is re-cropped at
       higher resolution + contrast and re-OCR'd on its own for better
       digit accuracy. Results go to page_N_numbers.txt and the boxes
       get drawn on page_N_boxes.png — completely separate files.
       If this call fails or the model returns no tags, it changes
       NOTHING about extracted_text.txt.

- CONFIG["mode"] = "whole_page" -> skip grounding/classification entirely,
  one plain OCR call per page (fastest, no boxes/labels, no number pass).
- CONFIG["mode"] = "lines"      -> old doctr line-crop behaviour, kept
  only for debugging individual lines. DeepSeek-OCR was not trained on
  isolated single-line crops and can hallucinate on them.

NOTE ON COORDINATES: DeepSeek-OCR's <|det|> tags give coordinates
normalized to roughly a 0-1000 scale. Docs are not fully consistent on
the exact scale/reference frame because of an internal dynamic-resize
step the model applies before it ever sees your image. This script
assumes the coordinates map linearly onto the page image dimensions you
sent in. If boxes in page_N_boxes.png look offset, that's a scale-factor
issue (NORM_SCALE below) — check the first page's boxes before trusting
a full run.

Requirements

pip install pymupdf pillow numpy requests torch
pip install "python-doctr[torch]"   # only needed for mode="lines"

Install Ollama
https://ollama.com

Pull model

ollama pull deepseek-ocr

Start server

ollama serve

Run

python deepseek_ocr_pipeline.py sample.pdf
python deepseek_ocr_pipeline.py sample.png
"""

import os
import re
import sys
import ast
import time
import base64
import requests
import numpy as np

from io import BytesIO
from PIL import Image
from PIL import ImageOps
from PIL import ImageDraw
from PIL import ImageFont

import fitz


CONFIG = {

    "dpi": 300,

    "padding": 4,

    "output_dir": "output",

    "ollama_url": "http://localhost:11434/api/generate",

    "ollama_model": "deepseek-ocr",

    "min_box_area_ratio": 0.0004,

    # "grounded"    -> new default. Region-typed OCR + number refinement
    #                  (see module docstring above).
    # "whole_page"  -> one plain OCR call per page, no boxes/labels.
    # "lines"       -> old doctr line-crop behaviour, debugging only.
    "mode": "grounded",

    "pdf_extensions": {".pdf"},

    "image_extensions": {
        ".png", ".jpg", ".jpeg", ".bmp",
        ".tif", ".tiff", ".webp"
    },

    # DeepSeek-OCR is sensitive to prompt wording — it was trained on a
    # small set of short, exact instructions. Stick to the model's own
    # documented prompts rather than custom instruction paragraphs.
    "plain_prompt": "Free OCR.",
    "grounding_prompt": "<|grounding|>Convert the document to markdown.",

    # DeepSeek-OCR's <|det|> coordinates are normalized to this scale.
    # (See NOTE ON COORDINATES above — verify against page_N_boxes.png.)
    "coord_scale": 1000,

    # A region is classified "number" if at least this fraction of its
    # alphanumeric characters are digits, and it's short (page numbers,
    # marks, roll numbers, dates — not long numeric-heavy sentences).
    "number_digit_ratio": 0.6,
    "number_max_chars": 25,

    # How much to enlarge a number region crop before re-OCRing it.
    "number_upscale": 3,
    "number_padding": 10,

}


#############################################################
# Input Loading (PDF or Image) -> list of PIL Images
#############################################################

def pdf_to_images(pdf_path):
    doc = fitz.open(pdf_path)
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=CONFIG["dpi"])
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images


def image_file_to_images(image_path):
    img = Image.open(image_path).convert("RGB")
    return [img]


def load_input(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext in CONFIG["pdf_extensions"]:
        return pdf_to_images(path)

    if ext in CONFIG["image_extensions"]:
        return image_file_to_images(path)

    raise ValueError(
        f"Unsupported file type '{ext}'. "
        f"Supported: {sorted(CONFIG['pdf_extensions'] | CONFIG['image_extensions'])}"
    )


#############################################################
# Preprocessing
#############################################################

def preprocess(img):
    gray = ImageOps.grayscale(img)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    return gray.convert("RGB")


#############################################################
# DeepSeek OCR (Ollama)
#############################################################

class DeepSeekOCR:

    def __init__(self):
        self.url = CONFIG["ollama_url"]
        self.model = CONFIG["ollama_model"]

    def recognize(self, pil_image, prompt=None):
        if prompt is None:
            prompt = CONFIG["plain_prompt"]

        buffer = BytesIO()
        pil_image.save(buffer, format="PNG")
        image_b64 = base64.b64encode(buffer.getvalue()).decode()

        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
        }

        try:
            r = requests.post(self.url, json=payload, timeout=180)
        except requests.exceptions.RequestException as e:
            return f"[ERROR: {e}]"

        if r.status_code != 200:
            return f"[ERROR: HTTP {r.status_code}]"

        return r.json()["response"].strip()


#############################################################
# Grounding output parsing
#############################################################

# Matches: <|ref|>LABEL<|/ref|><|det|>[[x1,y1,x2,y2], ...]<|/det|>
GROUNDING_TAG_RE = re.compile(
    r"<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>",
    re.DOTALL,
)


def parse_grounding_output(raw_text):
    """
    Splits DeepSeek-OCR's grounded response into a list of regions:
        {"label": str, "coords": [x1,y1,x2,y2] or None, "text": str}
    in the order the model emitted them (which is its own reading order).
    The text of each region is whatever appears between the end of its
    <|det|> tag and the start of the next tag (or end of string).
    """
    matches = list(GROUNDING_TAG_RE.finditer(raw_text))

    if not matches:
        # No grounding tags at all — model fell back to plain text.
        # Treat the whole response as one untyped region.
        return [{"label": "text", "coords": None, "text": raw_text.strip()}]

    regions = []
    for i, m in enumerate(matches):
        label = m.group(1).strip().lower()
        coord_str = m.group(2).strip()

        coords = None
        try:
            parsed = ast.literal_eval(coord_str)
            # Sometimes wrapped as [[x1,y1,x2,y2]], sometimes [x1,y1,x2,y2]
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], (list, tuple)):
                coords = list(parsed[0])
            else:
                coords = list(parsed)
        except (ValueError, SyntaxError):
            coords = None

        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        text = raw_text[start:end].strip()

        regions.append({"label": label, "coords": coords, "text": text})

    return regions


#############################################################
# Text/Number classification
#############################################################

def classify_region(text):
    """
    Returns "number" if the text is short and mostly digits
    (page numbers, marks, roll numbers, dates), else "text".
    """
    stripped = text.strip()

    if not stripped or len(stripped) > CONFIG["number_max_chars"]:
        return "text"

    alnum = [c for c in stripped if c.isalnum()]
    if not alnum:
        return "text"

    digits = [c for c in alnum if c.isdigit()]
    digit_ratio = len(digits) / len(alnum)

    return "number" if digit_ratio >= CONFIG["number_digit_ratio"] else "text"


#############################################################
# Number region refinement
#############################################################

def coords_to_pixels(coords, page_w, page_h):
    scale = CONFIG["coord_scale"]
    x1, y1, x2, y2 = coords
    return (
        int(x1 / scale * page_w),
        int(y1 / scale * page_h),
        int(x2 / scale * page_w),
        int(y2 / scale * page_h),
    )


def refine_number_region(page_img, coords, deepseek):
    """
    Re-crops the number region at higher resolution + contrast and
    re-OCRs it alone. Returns the refined text, or the original text
    (passed in by the caller as a fallback) if refinement fails.
    """
    if coords is None or len(coords) != 4:
        return None

    w, h = page_img.size
    x1, y1, x2, y2 = coords_to_pixels(coords, w, h)

    pad = CONFIG["number_padding"]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = page_img.crop((x1, y1, x2, y2))

    scale = CONFIG["number_upscale"]
    crop = crop.resize(
        (max(1, crop.width * scale), max(1, crop.height * scale)),
        Image.LANCZOS,
    )

    crop = ImageOps.grayscale(crop)
    crop = ImageOps.autocontrast(crop, cutoff=1)
    crop = crop.convert("RGB")

    refined = deepseek.recognize(crop, prompt=CONFIG["plain_prompt"])

    if refined.startswith("[ERROR"):
        return None

    return refined.strip()


#############################################################
# Debug visualization (labeled boxes)
#############################################################

def draw_labeled_boxes(page_img, regions, path):
    img = page_img.copy()
    draw = ImageDraw.Draw(img)

    w, h = img.size

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    for region in regions:
        if region.get("coords") is None:
            continue

        x1, y1, x2, y2 = coords_to_pixels(region["coords"], w, h)
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)

        label = region.get("classified_as", region["label"])
        draw.text((x1, max(0, y1 - 24)), label, fill="red", font=font)

    img.save(path)


#############################################################
# Mode: grounded (default)
#############################################################

def process_grounded(pages, deepseek):
    """
    Two independent OCR calls per page, kept strictly separate so the
    box/number feature can never degrade the main extracted text:

      1. plain_text  <- CONFIG["plain_prompt"] ("Free OCR.")
         This is the ONLY source for what goes into extracted_text.txt.
         Same reliable call used in whole_page mode — nothing about the
         grounding/number logic below touches or replaces this.

      2. raw grounding response <- CONFIG["grounding_prompt"]
         Used ONLY to find region boxes and flag likely number regions
         for the high-res refinement pass. Written to its own file
         (page_N_numbers.txt) alongside the boxes image, never merged
         back into extracted_text.txt. If grounding fails or returns no
         tags, extracted_text.txt is completely unaffected.
    """
    document = []

    for pageno, page in enumerate(pages, start=1):
        print()
        print("Processing page", pageno)
        t = time.time()

        prepped = preprocess(page)

        # --- 1. Primary, reliable extraction (this is what goes in the .txt) ---
        plain_text = deepseek.recognize(prepped, prompt=CONFIG["plain_prompt"])

        # --- 2. Grounding pass, purely for boxes + number detection ---
        raw = deepseek.recognize(prepped, prompt=CONFIG["grounding_prompt"])

        raw_path = os.path.join(CONFIG["output_dir"], f"page_{pageno}_raw.txt")
        with open(raw_path, "w", encoding="utf8") as rf:
            rf.write(raw)

        tag_count = raw.count("<|det|>")
        print(f"Grounding tags found in raw response: {tag_count}")
        if tag_count == 0:
            print(
                "WARNING: model returned no <|ref|>/<|det|> tags for this "
                f"page — check {raw_path}. No boxes/number detection for "
                "this page, but extracted_text.txt is unaffected."
            )

        regions = parse_grounding_output(raw)

        detected_numbers = []

        for region in regions:
            text = region["text"]
            classification = classify_region(text)
            region["classified_as"] = classification

            if classification == "number" and region.get("coords") is not None:
                refined = refine_number_region(prepped, region["coords"], deepseek)
                detected_numbers.append({
                    "original": text,
                    "refined": refined or text,
                    "coords": region["coords"],
                })

        draw_labeled_boxes(
            prepped,
            regions,
            os.path.join(CONFIG["output_dir"], f"page_{pageno}_boxes.png"),
        )

        if detected_numbers:
            numbers_path = os.path.join(
                CONFIG["output_dir"], f"page_{pageno}_numbers.txt"
            )
            with open(numbers_path, "w", encoding="utf8") as nf:
                for n in detected_numbers:
                    nf.write(f"raw OCR: {n['original']!r}\n")
                    nf.write(f"refined: {n['refined']!r}\n")
                    nf.write(f"coords : {n['coords']}\n\n")

        print(
            f"Regions: {len(regions)}  "
            f"Numbers detected: {len(detected_numbers)}"
        )

        # extracted_text.txt gets ONLY the reliable plain_text — never
        # anything derived from the grounding pass.
        document.append([plain_text])

        print("Done in", round(time.time() - t, 2), "seconds")

    return document


#############################################################
# Mode: whole_page
#############################################################

def process_whole_page(pages, deepseek):
    document = []

    for pageno, page in enumerate(pages, start=1):
        print()
        print("Processing page", pageno)
        t = time.time()

        prepped = preprocess(page)
        text = deepseek.recognize(prepped, prompt=CONFIG["plain_prompt"])
        document.append([text])

        print(text)
        print("Done in", round(time.time() - t, 2), "seconds")

    return document


#############################################################
# Mode: lines (fallback / debugging)
#############################################################

def process_lines(pages, deepseek):
    from doctr.models import ocr_predictor

    detector_model = ocr_predictor(
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
        pretrained=True,
    )

    def detect(pil):
        w, h = pil.size
        result = detector_model([np.array(pil)])
        page = result.pages[0]
        boxes = []
        minimum = CONFIG["min_box_area_ratio"] * (w * h)

        for block in page.blocks:
            for line in block.lines:
                geom = np.array(line.geometry)
                if geom.shape == (2, 2):
                    (x0, y0), (x1, y1) = geom
                elif geom.shape == (4, 2):
                    x0, y0 = geom[:, 0].min(), geom[:, 1].min()
                    x1, y1 = geom[:, 0].max(), geom[:, 1].max()
                else:
                    continue

                x0, x1 = x0 * w, x1 * w
                y0, y1 = y0 * h, y1 * h

                if (x1 - x0) * (y1 - y0) < minimum:
                    continue

                boxes.append((x0, y0, x1, y1))

        return boxes

    def crop_lines(page, boxes):
        w, h = page.size
        pad = CONFIG["padding"]
        crops = []
        for (x0, y0, x1, y1) in boxes:
            x0 = max(0, int(x0) - pad)
            y0 = max(0, int(y0) - pad)
            x1 = min(w, int(x1) + pad)
            y1 = min(h, int(y1) + pad)
            crops.append(page.crop((x0, y0, x1, y1)))
        return crops

    def blank(img):
        arr = np.array(ImageOps.grayscale(img))
        return arr.std() < 8

    document = []

    for pageno, page in enumerate(pages, start=1):
        print()
        print("Processing page", pageno)
        t = time.time()

        prepped = preprocess(page)
        boxes = detect(prepped)
        print("Lines:", len(boxes))

        crops = crop_lines(prepped, boxes)

        lines = []
        for i, crop in enumerate(crops):
            if blank(crop):
                continue
            text = deepseek.recognize(crop, prompt=CONFIG["plain_prompt"])
            lines.append(text)
            print(i + 1, ":", text)

        document.append(lines)
        print("Done in", round(time.time() - t, 2), "seconds")

    return document


#############################################################
# Main Pipeline
#############################################################

def process(input_path):
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    pages = load_input(input_path)
    deepseek = DeepSeekOCR()

    mode = CONFIG["mode"]

    if mode == "grounded":
        document = process_grounded(pages, deepseek)
    elif mode == "whole_page":
        document = process_whole_page(pages, deepseek)
    elif mode == "lines":
        document = process_lines(pages, deepseek)
    else:
        raise ValueError(f"Unknown CONFIG['mode'] = {mode!r}")

    outfile = os.path.join(CONFIG["output_dir"], "extracted_text.txt")

    with open(outfile, "w", encoding="utf8") as f:
        for i, page_texts in enumerate(document, start=1):
            f.write(f"===== PAGE {i} =====\n\n")
            for text in page_texts:
                f.write(text + "\n")
            f.write("\n")

    print()
    print("Saved to:", outfile)

    return outfile


#############################################################
# Entry
#############################################################

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print()
        print("Usage")
        print()
        print("python deepseek_ocr_pipeline.py sample.pdf")
        print("python deepseek_ocr_pipeline.py sample.png")
        sys.exit()

    input_path = sys.argv[1]

    try:
        process(input_path)
    except (FileNotFoundError, ValueError) as e:
        print(e)
        sys.exit(1)