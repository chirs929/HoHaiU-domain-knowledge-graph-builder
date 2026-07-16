import json
import os
import re
import time
from pathlib import Path

import openai


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def get_client(config):
    model_cfg = config.get("model", {})
    api_key_env = model_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key. Set environment variable {api_key_env}.")
    return openai.OpenAI(api_key=api_key, base_url=model_cfg.get("base_url"))


def model_name(config):
    return config.get("model", {}).get("model_name", "deepseek-chat")


def temperature(config, default=0.2):
    return float(config.get("model", {}).get("temperature", default))


def top_p(config, default=0.95):
    return float(config.get("model", {}).get("top_p", default))


def chat_json(client, config, prompt, max_tokens=8000, retries=3):
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_name(config),
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature(config),
                top_p=top_p(config),
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
    return ""


def parse_json_object(text):
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def parse_json_array(text):
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, list):
            return data
    return []


def normalize_space(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def split_text(text, chunk_size=25000, overlap=500):
    text = text or ""
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def read_docx_paragraphs(path):
    from docx import Document

    doc = Document(path)
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def save_sentences_docx(items, path, heading):
    from docx import Document

    doc = Document()
    doc.add_heading(heading, level=1)
    for i, item in enumerate(items, 1):
        sentence = item.get("sentence", item) if isinstance(item, dict) else item
        doc.add_paragraph(f"{i}. {sentence}")
    doc.save(path)
