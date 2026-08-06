"""
DeepSeek OCR Pipeline — Transformers backend (no Ollama)

Same two-pass architecture as the Ollama version:
  1. Plain OCR call ("Free OCR.") -> the ONLY thing written to
     extracted_text.txt. Reliable, never touched by the layer below.
  2. Grounding call ("<|grounding|>...") -> used ONLY to detect
     region boxes and flag/refine likely "number" regions. Written to
     separate files (page_N_boxes.png, page_N_numbers.txt). If this
     fails, extracted_text.txt is unaffected.

The only thing that changed from the Ollama version is HOW the model is
called: instead of an HTTP POST to a local Ollama server, the model is
loaded directly via Hugging Face `transformers` and called in-process.
This removes the "ollama serve" terminal requirement, but adds a real
requirement of its own: an NVIDIA GPU. DeepSeek-OCR's official
transformers path depends on flash-attn, which is GPU-only — this will
NOT run on a CPU-only machine the way the Ollama version could.

IMPORTANT — UNVERIFIED ASSUMPTION: I have not been able to run this
end-to-end myself (no GPU / model available in this environment), so
I can't confirm the exact return format of `model.infer(...)`. Per the
model's own published usage examples, it should return the generated
text directly. The recognize() method below has a fallback that scans
the output folder for a written result file if the return value is
empty, in case your installed version writes to disk instead of
returning text. Run it on ONE page first and check the console output
before trusting a full batch — if `res` printed is unexpectedly empty
or wrong, tell me exactly what got printed and I'll adjust the call.

Requirements

# NVIDIA GPU required (flash-attn does not support CPU)
pip install pymupdf pillow numpy
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.46.3 tokenizers==0.20.3 einops addict easydict
pip install flash-attn==2.7.3 --no-build-isolation
pip install "python-doctr[torch]"   # only needed for mode="lines"

The DeepSeek-OCR model weights (a few GB) download automatically from
Hugging Face on first run of this script — no separate pull step.

Run

python deepseek_ocr_transformers.py sample.pdf
python deepseek_ocr_transformers.py sample.png
"""

import os
import re
import sys
import ast
import time
import numpy as np

from PIL import Image
from PIL import ImageOps
from PIL import ImageDraw
from PIL import ImageFont

import fitz
import torch
from transformers import AutoModel, AutoTokenizer


CONFIG = {

    "dpi": 300,

    "output_dir": "output",

    "model_name": "deepseek-ai/DeepSeek-OCR",

    # "grounded"    -> default. Plain text + separate number detection.
    # "whole_page"  -> single plain OCR call per page, no boxes/numbers.
    # "lines"       -> old doctr line-crop behaviour, debugging only.
    "mode": "grounded",

    "pdf_extensions": {".pdf"},

    "image_extensions": {
        ".png", ".jpg", ".jpeg", ".bmp",
        ".tif", ".tiff", ".webp"
    },

    "plain_prompt": "Free OCR.",
    "grounding_prompt": "<|grounding|>Convert the document to markdown.",

    # DeepSeek-OCR's own resolution presets. "gundam" mode (the defaults
    # below) is what the official examples use for general documents.
    "base_size": 1024,
    "image_size": 640,
    "crop_mode": True,

    # <|det|> coordinates are normalized to roughly this scale.
    # Verify against page_N_boxes.png before trusting a full run.
    "coord_scale": 1000,

    "number_digit_ratio": 0.6,
    "number_max_chars": 25,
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
    return [Image.open(image_path).convert("RGB")]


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
# DeepSeek OCR (Transformers, in-process — no Ollama)
#############################################################

class DeepSeekOCR:

    def __init__(self):
        print("Loading DeepSeek-OCR model (first run downloads weights)...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG["model_name"], trust_remote_code=True
        )

        self.model = AutoModel.from_pretrained(
            CONFIG["model_name"],
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            # NOTE: DeepseekOCRForCausalLM does not support "sdpa" — confirmed
            # by a runtime error naming this exact limitation. flash_attention_2
            # is the fastest option if it installed successfully on your
            # machine; "eager" is the safe fallback that works everywhere
            # (including T4 on Colab) but runs somewhat slower.
            attn_implementation="eager",
        )
        self.model = self.model.eval().cuda()

        print("Model loaded.")

    def recognize(self, pil_image, prompt=None, debug_tag="call"):
        if prompt is None:
            prompt = CONFIG["plain_prompt"]

        full_prompt = f"<image>\n{prompt}"

        # Persistent (not temp) folder so results survive after the call
        # and can actually be inspected — this replaces the earlier
        # tempfile approach, which deleted everything before we could
        # see what the model produced.
        results_dir = os.path.join(
            CONFIG["output_dir"], "_infer_debug", debug_tag
        )
        os.makedirs(results_dir, exist_ok=True)

        image_path = os.path.join(results_dir, "input.png")
        pil_image.save(image_path)

        try:
            # save_results=True to match the model's own documented usage
            # example — earlier version had this False, which may be why
            # both text and boxes came back empty: this model's infer()
            # may only populate output when told to save results to disk.
            res = self.model.infer(
                self.tokenizer,
                prompt=full_prompt,
                image_file=image_path,
                output_path=results_dir,
                base_size=CONFIG["base_size"],
                image_size=CONFIG["image_size"],
                crop_mode=CONFIG["crop_mode"],
                save_results=True,
                test_compress=False,
            )
        except Exception as e:
            return f"[ERROR: {e}]"

        # Diagnostic: show exactly what got written, since the model's
        # exact output filenames aren't something I can verify without a
        # GPU to test against.
        written = [
            f for f in os.listdir(results_dir)
            if os.path.join(results_dir, f) != image_path
        ]
        print(f"  [{debug_tag}] model.infer() returned: {res!r}")
        print(f"  [{debug_tag}] files written to {results_dir}: {written}")

        text = (res or "").strip() if isinstance(res, str) else ""

        if not text:
            for fname in written:
                if fname.lower().endswith((".txt", ".mmd", ".md")):
                    with open(os.path.join(results_dir, fname), "r", encoding="utf8") as f:
                        content = f.read().strip()
                    if content:
                        text = content
                        break

        return text



#############################################################
# Grounding output parsing
#############################################################

GROUNDING_TAG_RE = re.compile(
    r"<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>",
    re.DOTALL,
)


def parse_grounding_output(raw_text):
    matches = list(GROUNDING_TAG_RE.finditer(raw_text))

    if not matches:
        return [{"label": "text", "coords": None, "text": raw_text.strip()}]

    regions = []
    for i, m in enumerate(matches):
        label = m.group(1).strip().lower()
        coord_str = m.group(2).strip()

        coords = None
        try:
            parsed = ast.literal_eval(coord_str)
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
    if coords is None or len(coords) != 4:
        return None

    w, h = page_img.size
    x1, y1, x2, y2 = coords_to_pixels(coords, w, h)

    pad = CONFIG["number_padding"]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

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
    document = []

    for pageno, page in enumerate(pages, start=1):
        print()
        print("Processing page", pageno)
        t = time.time()

        prepped = preprocess(page)

        # --- 1. Primary, reliable extraction ---
        plain_text = deepseek.recognize(
            prepped, prompt=CONFIG["plain_prompt"], debug_tag=f"page{pageno}_plain"
        )

        # --- 2. Grounding pass, purely for boxes + number detection ---
        raw = deepseek.recognize(
            prepped, prompt=CONFIG["grounding_prompt"], debug_tag=f"page{pageno}_grounding"
        )

        raw_path = os.path.join(CONFIG["output_dir"], f"page_{pageno}_raw.txt")
        with open(raw_path, "w", encoding="utf8") as rf:
            rf.write(raw)

        tag_count = raw.count("<|det|>")
        print(f"Grounding tags found in raw response: {tag_count}")
        if tag_count == 0:
            print(
                "WARNING: model returned no <|ref|>/<|det|> tags for this "
                f"page — check {raw_path}. extracted_text.txt is unaffected."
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
            numbers_path = os.path.join(CONFIG["output_dir"], f"page_{pageno}_numbers.txt")
            with open(numbers_path, "w", encoding="utf8") as nf:
                for n in detected_numbers:
                    nf.write(f"raw OCR: {n['original']!r}\n")
                    nf.write(f"refined: {n['refined']!r}\n")
                    nf.write(f"coords : {n['coords']}\n\n")

        print(f"Regions: {len(regions)}  Numbers detected: {len(detected_numbers)}")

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
        det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True
    )

    def detect(pil):
        w, h = pil.size
        result = detector_model([np.array(pil)])
        page = result.pages[0]
        boxes = []
        minimum = 0.0004 * (w * h)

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

    def crop_lines(page, boxes, pad=4):
        w, h = page.size
        crops = []
        for (x0, y0, x1, y1) in boxes:
            x0, y0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
            x1, y1 = min(w, int(x1) + pad), min(h, int(y1) + pad)
            crops.append(page.crop((x0, y0, x1, y1)))
        return crops

    def blank(img):
        return np.array(ImageOps.grayscale(img)).std() < 8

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
        print("python deepseek_ocr_transformers.py sample.pdf")
        print("python deepseek_ocr_transformers.py sample.png")
        sys.exit()

    input_path = sys.argv[1]

    try:
        process(input_path)
    except (FileNotFoundError, ValueError) as e:
        print(e)
        sys.exit(1)
