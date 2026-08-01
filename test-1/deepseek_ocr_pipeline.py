"""
DeepSeek OCR Pipeline (Single File)

- Accepts either a PDF or a single image (png/jpg/jpeg/bmp/tiff/webp) as input.
- Default mode ("whole_page") sends each full page to DeepSeek-OCR once,
  using the model's own documented short prompt ("Free OCR."). This is
  what the model was actually trained/evaluated on.
- Set CONFIG["mode"] = "lines" to fall back to the old per-line-crop
  behaviour (doctr line detection + one OCR call per line). Kept only
  for debugging — DeepSeek-OCR was NOT trained on isolated single-line
  crops and tends to hallucinate/echo generic training boilerplate on
  them (this is what caused the earlier garbled output).

Requirements

pip install pymupdf pillow numpy requests torch
pip install "python-doctr[torch]"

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
import sys
import fitz
import time
import base64
import requests
import numpy as np

from io import BytesIO
from PIL import Image
from PIL import ImageOps
from PIL import ImageDraw

from doctr.models import ocr_predictor


CONFIG = {

    "dpi": 300,

    "padding": 4,

    "output_dir": "output",

    "device": "cpu",

    "ollama_url": "http://localhost:11434/api/generate",

    "ollama_model": "deepseek-ocr",

    "min_box_area_ratio": 0.0004,

    # "whole_page"  -> send each full preprocessed page to DeepSeek-OCR once
    #                  (matches how the model was actually trained/used;
    #                  recommended default)
    # "lines"       -> old behaviour: doctr detects lines, each line-crop
    #                  is sent to DeepSeek-OCR separately. Kept only as a
    #                  fallback for debugging individual lines; DeepSeek-OCR
    #                  was not trained on isolated single-line crops and is
    #                  prone to hallucinating/looping on them.
    "mode": "whole_page",

    # File extensions treated as PDFs vs plain images
    "pdf_extensions": {".pdf"},

    "image_extensions": {
        ".png", ".jpg", ".jpeg", ".bmp",
        ".tif", ".tiff", ".webp"
    },

    # DeepSeek-OCR is sensitive to prompt wording — it was trained on a
    # small set of short, exact instructions. Long custom "rules" prompts
    # (like the original one this file had) fall outside that training
    # distribution and cause it to hallucinate/echo generic boilerplate
    # instead of reading the image. Stick to one of the model's own
    # documented prompts:
    #   "Free OCR."
    #   "Extract the text in the image."
    #   "<|grounding|>Convert the document to markdown."
    "prompt": "Free OCR."

}


#############################################################
# Input Loading (PDF or Image) -> list of PIL Images
#############################################################

def pdf_to_images(pdf_path):

    doc = fitz.open(pdf_path)

    images = []

    for page in doc:

        pix = page.get_pixmap(dpi=CONFIG["dpi"])

        img = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        images.append(img)

    doc.close()

    return images


def image_file_to_images(image_path):

    img = Image.open(image_path)

    # Flatten anything with alpha / palette / etc. to plain RGB
    img = img.convert("RGB")

    return [img]


def load_input(path):
    """
    Detects whether `path` is a PDF or an image based on its
    extension and returns a list of PIL RGB images (one per
    PDF page, or a single-item list for a plain image).
    """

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
# Line Detector
#############################################################

class LineDetector:

    def __init__(self):

        self.model = ocr_predictor(
            det_arch="db_resnet50",
            reco_arch="crnn_vgg16_bn",
            pretrained=True
        )

    def detect(self, pil):

        w, h = pil.size

        result = self.model([np.array(pil)])

        page = result.pages[0]

        boxes = []

        minimum = CONFIG["min_box_area_ratio"] * (w * h)

        for block in page.blocks:

            for line in block.lines:

                geom = np.array(line.geometry)

                if geom.shape == (2, 2):

                    (x0, y0), (x1, y1) = geom

                elif geom.shape == (4, 2):

                    x0 = geom[:, 0].min()
                    y0 = geom[:, 1].min()

                    x1 = geom[:, 0].max()
                    y1 = geom[:, 1].max()

                else:
                    continue

                x0 *= w
                x1 *= w

                y0 *= h
                y1 *= h

                area = (x1 - x0) * (y1 - y0)

                if area < minimum:
                    continue

                boxes.append((x0, y0, x1, y1))

        return boxes


#############################################################
# Crop Lines
#############################################################

def crop_lines(page, boxes):

    w, h = page.size

    crops = []

    for (x0, y0, x1, y1) in boxes:

        x0 = max(0, int(x0) - CONFIG["padding"])
        y0 = max(0, int(y0) - CONFIG["padding"])

        x1 = min(w, int(x1) + CONFIG["padding"])
        y1 = min(h, int(y1) + CONFIG["padding"])

        crops.append(page.crop((x0, y0, x1, y1)))

    return crops


#############################################################
# Blank Detector
#############################################################

def blank(img):

    arr = np.array(ImageOps.grayscale(img))

    return arr.std() < 8


#############################################################
# Save Debug Overlay
#############################################################

def debug(page, boxes, path):

    img = page.copy()

    draw = ImageDraw.Draw(img)

    for b in boxes:

        draw.rectangle(b, outline="red", width=2)

    img.save(path)


#############################################################
# DeepSeek OCR
#############################################################

class DeepSeekOCR:

    def __init__(self):

        self.url = CONFIG["ollama_url"]

        self.model = CONFIG["ollama_model"]

    def recognize(self, pil):

        buffer = BytesIO()

        pil.save(buffer, format="PNG")

        image = base64.b64encode(
            buffer.getvalue()
        ).decode()

        payload = {

            "model": self.model,

            "prompt": CONFIG["prompt"],

            "images": [image],

            "stream": False

        }

        try:
            r = requests.post(self.url, json=payload, timeout=120)
        except requests.exceptions.RequestException as e:
            return f"[ERROR: {e}]"

        if r.status_code != 200:

            return f"[ERROR: HTTP {r.status_code}]"

        return r.json()["response"].strip()


#############################################################
# Main Pipeline
#############################################################

def process_whole_page(pages, deepseek):

    document = []

    for pageno, page in enumerate(pages, start=1):

        print()
        print("Processing page", pageno)

        t = time.time()

        page = preprocess(page)

        page.save(
            os.path.join(
                CONFIG["output_dir"],
                f"page_{pageno}.png"
            )
        )

        text = deepseek.recognize(page)

        document.append([text])

        print(text)

        print(
            "Done in",
            round(time.time() - t, 2),
            "seconds"
        )

    return document


def process_lines(pages, deepseek):

    detector = LineDetector()

    document = []

    for pageno, page in enumerate(pages, start=1):

        print()

        print("Processing page", pageno)

        t = time.time()

        page = preprocess(page)

        boxes = detector.detect(page)

        print("Lines:", len(boxes))

        debug(
            page,
            boxes,
            os.path.join(
                CONFIG["output_dir"],
                f"page_{pageno}_boxes.png"
            )
        )

        crops = crop_lines(page, boxes)

        page_folder = os.path.join(
            CONFIG["output_dir"],
            f"page_{pageno}_lines"
        )

        os.makedirs(page_folder, exist_ok=True)

        lines = []

        for i, crop in enumerate(crops):

            if blank(crop):
                continue

            crop.save(
                os.path.join(
                    page_folder,
                    f"line_{i}.png"
                )
            )

            text = deepseek.recognize(crop)

            lines.append(text)

            print(i + 1, ":", text)

        document.append(lines)

        print(
            "Done in",
            round(time.time() - t, 2),
            "seconds"
        )

    return document


def process(input_path):

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    pages = load_input(input_path)

    deepseek = DeepSeekOCR()

    if CONFIG["mode"] == "whole_page":
        document = process_whole_page(pages, deepseek)
    elif CONFIG["mode"] == "lines":
        document = process_lines(pages, deepseek)
    else:
        raise ValueError(
            f"Unknown CONFIG['mode'] = {CONFIG['mode']!r}. "
            "Use 'whole_page' or 'lines'."
        )

    outfile = os.path.join(
        CONFIG["output_dir"],
        "extracted_text.txt"
    )

    with open(outfile, "w", encoding="utf8") as f:

        for i, page in enumerate(document, start=1):

            f.write(f"===== PAGE {i} =====\n\n")

            for line in page:

                f.write(line + "\n")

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
