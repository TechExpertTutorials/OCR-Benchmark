# set OPENAI_API_KEY="your-openai-api-key"
# set ANTHROPIC_API_KEY="your-anthropic-api-key"
# set HF_TOKEN="your-hf-token"
# set GEMINI_API_KEY="your_api_key_here"
# set GEMINI_API_KEY=%GOOGLE_AI_STUDIO_API_KEY%
# set OLLAMA_API_KEY=104a12d17b23426b8e886ba3d29817f4.bxyfLbc__5QHldhLxKVWQ3Y_
# set OPENROUTER_API_KEY=your_openrouter_api_key

# conda create -n ocr-bench python=3.11 -y
# conda activate ocr-bench
# conda install -c conda-forge tesseract pillow -y
# python -m pip install --upgrade pip
# pip install aisuite pytesseract google-genai
# pip install openai
# REMOVE!!
# set TESSDATA_PREFIX=c:\users\techexpert\.conda\envs\cr-bench\share\tessdata
#
# ollama pull deepseek-v4.1-flash:cloud

import base64
import json
import mimetypes
import os
import time
import urllib.request
from pathlib import Path

import aisuite as ai

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# Optional: only needed if running Tesseract 5.5 locally alongside VLM calls
try:
    import pytesseract
    from PIL import Image
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False


# 1. Configure paths, test images, timeout, and target models
BASE_DIR = Path(__file__).resolve().parent
REQUEST_TIMEOUT_SEC = float(os.environ.get("OCR_BENCH_TIMEOUT_SEC", "300.0"))
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

IMAGES = [
    BASE_DIR / "utility1.jpg",
    BASE_DIR / "1011-receipt.jpg",
    BASE_DIR / "birthcert.jpg",
    BASE_DIR / "Document.jpg",
]

MODELS = {
    # "gemini_4": "google:gemini-4-carbon",
    # "qwen_3_8": "openrouter:qwen/qwen3.8-27b",
    # "deepseek_4_1": "ollama:deepseek-v4.1-flash:cloud",
    # "tesseract_5_5": "local:tesseract-5.5",
    "qwen_3_5": "ollama:qwen3.5:4b",
}

OUTPUT_DIR = BASE_DIR / "benchmark_outputs"
HINTS_DIR = BASE_DIR / "key_hints"


def normalize_key(key: str | None) -> str:
    if not key:
        return ""
    cleaned = str(key).lower().strip().replace("-", "_").replace(" ", "_")
    return "_".join(part for part in cleaned.split("_") if part)


def build_prompt_for_image(image_path: Path, hints_dir: Path = HINTS_DIR) -> str:
    hint_file = hints_dir / f"{image_path.stem}.json"
    expected_keys_block = '{\n    "snake_case_key": "string or null"\n  }'

    if hint_file.exists():
        hint_data = json.loads(hint_file.read_text(encoding="utf-8"))
        raw_keys = hint_data.get("expected_key_values") or []
        keys = [normalize_key(k) for k in raw_keys if normalize_key(k)]
        if keys:
            lines = [f'    "{k}": "string or null"' for k in keys]
            expected_keys_block = "{\n" + ",\n".join(lines) + "\n  }"

    return f"""Extract structured data from this document image and return ONLY a single valid JSON object. Do not include markdown fences or commentary outside the JSON.

Use this exact schema:
{{
  "document_type": "string or null",
  "extracted_text": "string",
  "key_values": {expected_keys_block},
  "checkboxes_and_marks": ["string"],
  "tables": [
    [
      {{
        "<Printed Header Text>": "string"
      }}
    ]
  ],
  "notes_or_uncertainties": ["string"]
}}

Rules:
1. "key_values": Use ONLY the listed snake_case keys above. Do not invent new keys or rename them. If a field is not on the document, is blank, or is illegible, set its value to null. Copy present values verbatim.
2. Blank, unchecked, crossed-out, or illegible fields/ink: Set a key_values entry to null rather than guessing or inventing text. Note illegible ink, smudges, or crossed-out text in "notes_or_uncertainties".
3. "checkboxes_and_marks": List only boxes, circles, checkmarks, or stamps that are visibly selected/marked. Omit unchecked boxes unless the label explicitly states unchecked.
4. "tables": Extract tables and aligned multi-column line-item lists (such as receipt items or billing line items) as a list of tables, where each table is a list of row objects. Use the exact printed column header text from the image as each key (for example, "Charge" or "Service Period", NOT generic placeholders like "column_1" and NOT synonym replacements like "amount"). Only infer concise column names when a borderless list has no printed headers; keep sub-lines/modifiers in a "Modifier" or "modifier" field when present, use "" for blank cells, and stop before summary totals unless inside a bordered table. Use [] if there are no tables or line-item lists.
5. "extracted_text": Include the full readable text of the document in reading order, or "" if completely blank/illegible.
"""

# Rule 4 "tables": Extract table rows only using the exact printed column headers verbatim (CURRENT ACTIVITY, SERVICE FROM / T, CHARGE). Do not rename, infer, or add keys, and omit any row or cell where the exact header wording is not present.
# Rule 4 "tables": Extract tables and aligned multi-column line-item lists (such as utility billing tables or receipt line items) as a list of tables, where each table is a list of row objects. Copy the exact printed column header text from the image as each key (for example, "CURRENT ACTIVITY", "SERVICE FROM / T", or "CHARGE"), preserving casing, spacing, slashes, and truncation. Never rename or normalize printed headers into generic or synonym keys like "item", "service_period", "amount", or "column_1". Only infer concise column names when a borderless list has no printed headers; use "" for blank cells and stop before summary totals unless inside a bordered table. Use [] if there are no tables or line-item lists.

def create_aisuite_client(timeout_sec: float = REQUEST_TIMEOUT_SEC) -> ai.Client:
    try:
        return ai.Client(
            provider_configs={
                "ollama": {"timeout": timeout_sec},
            }
        )
    except TypeError:
        return ai.Client()


def ensure_gemini_api_key() -> str:
    if not os.environ.get("GEMINI_API_KEY") and os.environ.get("GOOGLE_AI_STUDIO_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_AI_STUDIO_API_KEY"]

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or GOOGLE_AI_STUDIO_API_KEY). Set it before running Gemini models."
        )
    return api_key


def ensure_ollama_api_key() -> str:
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OLLAMA_API_KEY. Set it before running :cloud models.")
    return api_key


def ensure_openrouter_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY. Set it before running openrouter: models.")
    return api_key


def get_mime_type(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(image_path.name)
    return mime_type or "image/jpeg"


def encode_image_data_url(image_path: Path) -> str:
    mime_type = get_mime_type(image_path)
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def encode_image_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def parse_json_payload(raw_content: str) -> dict:
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()

    try:
        parsed = json.loads(cleaned)
        parse_ok = True
    except json.JSONDecodeError:
        parsed = {"raw_text_fallback": raw_content}
        parse_ok = False

    return {
        "valid_json": parse_ok,
        "extraction": parsed,
    }


def run_openrouter_vision_model(
    model_target: str,
    image_path: Path,
    prompt: str,
    timeout_sec: float = REQUEST_TIMEOUT_SEC,
) -> tuple[dict, float]:
    api_key = ensure_openrouter_api_key()
    model_id = model_target.split(":", 1)[1] if ":" in model_target else model_target
    data_url = encode_image_data_url(image_path)

    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": 0,
    }

    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_sec = round(time.perf_counter() - start, 3)

    choice = (body.get("choices") or [{}])[0]
    raw_content = ((choice.get("message") or {}).get("content")) or ""
    return parse_json_payload(raw_content), elapsed_sec


def run_ollama_cloud_vision_model(
    model_target: str,
    image_path: Path,
    prompt: str,
    timeout_sec: float = REQUEST_TIMEOUT_SEC,
) -> tuple[dict, float]:
    api_key = ensure_ollama_api_key()
    raw_model = model_target.split(":", 1)[1] if ":" in model_target else model_target
    cloud_model = raw_model[:-6] if raw_model.endswith(":cloud") else raw_model
    b64_image = encode_image_base64(image_path)

    payload = {
        "model": cloud_model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [b64_image],
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0,
        },
    }

    req = urllib.request.Request(
        "https://ollama.com/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_sec = round(time.perf_counter() - start, 3)

    raw_content = (body.get("message") or {}).get("content") or ""
    return parse_json_payload(raw_content), elapsed_sec


def run_gemini_vision_model(
    model_target: str,
    image_path: Path,
    prompt: str,
    timeout_sec: float = REQUEST_TIMEOUT_SEC,
) -> tuple[dict, float]:
    if not HAS_GENAI:
        raise RuntimeError("Install google-genai to run Gemini models: pip install google-genai")

    api_key = ensure_gemini_api_key()
    model_id = model_target.split(":", 1)[1] if ":" in model_target else model_target
    mime_type = get_mime_type(image_path)
    image_bytes = image_path.read_bytes()

    timeout_ms = max(15000, int(timeout_sec * 1000))
    http_options = genai_types.HttpOptions(timeout=timeout_ms)
    client = genai.Client(api_key=api_key, http_options=http_options)

    start = time.perf_counter()

    response = client.models.generate_content(
        model=model_id,
        contents=[
            genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=genai_types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )

    elapsed_sec = round(time.perf_counter() - start, 3)
    raw_content = response.text or ""
    return parse_json_payload(raw_content), elapsed_sec


def run_aisuite_vision_model(
    client: ai.Client,
    model_id: str,
    image_path: Path,
    prompt: str,
    timeout_sec: float = REQUEST_TIMEOUT_SEC,
) -> tuple[dict, float]:
    data_url = encode_image_data_url(image_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    start = time.perf_counter()

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=0,
            timeout=timeout_sec,
        )
    except TypeError:
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=0,
        )

    elapsed_sec = round(time.perf_counter() - start, 3)
    raw_content = response.choices[0].message.content or ""
    return parse_json_payload(raw_content), elapsed_sec


def run_tesseract_ocr(image_path: Path) -> tuple[dict, float]:
    if not HAS_TESSERACT:
        raise RuntimeError("Install pillow and pytesseract to run Tesseract 5.5.")

    start = time.perf_counter()
    with Image.open(image_path) as img:
        text = pytesseract.image_to_string(img, config="--oem 3 --psm 6")
    elapsed_sec = round(time.perf_counter() - start, 3)

    return {
        "valid_json": True,
        "extraction": {
            "document_type": None,
            "extracted_text": text.strip(),
            "key_values": {},
            "checkboxes_and_marks": [],
            "tables": [],
            "notes_or_uncertainties": ["Traditional OCR output; structured fields not parsed."],
        },
    }, elapsed_sec


def run_benchmark() -> None:
    client = create_aisuite_client(REQUEST_TIMEOUT_SEC)
    summary_rows = []

    for model_slug, model_target in MODELS.items():
        model_dir = OUTPUT_DIR / model_slug
        model_dir.mkdir(parents=True, exist_ok=True)

        for image_path in IMAGES:
            if not image_path.exists():
                print(f"[SKIP] Missing image: {image_path}")
                continue

            prompt = build_prompt_for_image(image_path, HINTS_DIR)
            out_file = model_dir / f"{image_path.stem}.json"
            print(f"Running {model_slug} ({model_target}) on {image_path.name} (timeout={REQUEST_TIMEOUT_SEC}s)...")

            try:
                if model_slug == "tesseract_5_5":
                    payload, latency_sec = run_tesseract_ocr(image_path)
                elif model_slug.startswith("gemini") or model_target.startswith("google:"):
                    payload, latency_sec = run_gemini_vision_model(
                        model_target,
                        image_path,
                        prompt,
                        timeout_sec=REQUEST_TIMEOUT_SEC,
                    )
                elif model_target.startswith("openrouter:"):
                    payload, latency_sec = run_openrouter_vision_model(
                        model_target,
                        image_path,
                        prompt,
                        timeout_sec=REQUEST_TIMEOUT_SEC,
                    )
                elif model_target.startswith("ollama:") and model_target.endswith(":cloud"):
                    payload, latency_sec = run_ollama_cloud_vision_model(
                        model_target,
                        image_path,
                        prompt,
                        timeout_sec=REQUEST_TIMEOUT_SEC,
                    )
                else:
                    payload, latency_sec = run_aisuite_vision_model(
                        client,
                        model_target,
                        image_path,
                        prompt,
                        timeout_sec=REQUEST_TIMEOUT_SEC,
                    )

                record = {
                    "model_slug": model_slug,
                    "model_target": model_target,
                    "image": image_path.name,
                    "latency_seconds": latency_sec,
                    "output_file": str(out_file),
                    **payload,
                }
                out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
                summary_rows.append(record)
                print(f"  -> Saved {out_file} ({latency_sec}s, valid_json={payload['valid_json']})")

            except Exception as exc:
                error_record = {
                    "model_slug": model_slug,
                    "model_target": model_target,
                    "image": image_path.name,
                    "error": str(exc),
                }
                out_file.write_text(json.dumps(error_record, indent=2), encoding="utf-8")
                summary_rows.append(error_record)
                print(f"  -> Error saved to {out_file}: {exc}")

    run_summary_path = OUTPUT_DIR / "run_summary.json"
    run_summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nDone. Wrote {len(summary_rows)} records and {run_summary_path}.")


if __name__ == "__main__":
    run_benchmark()