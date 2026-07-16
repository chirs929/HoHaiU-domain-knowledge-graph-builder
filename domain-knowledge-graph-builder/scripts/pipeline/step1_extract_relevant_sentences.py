import argparse
import json
import re
from pathlib import Path

import pdfplumber

from common import chat_json, ensure_dir, get_client, load_config, normalize_space, parse_json_object, save_sentences_docx, split_text


def extract_pdf_pages(pdf_path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"page": page_number, "text": text})
    return pages


def make_prompt(config, text):
    step = config["step1"]
    return f"""
You extract sentences for building a domain knowledge graph.

Domain: {config["domain_name"]}
Goal: {config["graph_goal"]}
Target concepts: {json.dumps(step.get("target_concepts", []), ensure_ascii=False)}
Relevant keywords: {json.dumps(step.get("include_keywords", []), ensure_ascii=False)}

Inclusion criteria:
{json.dumps(step.get("inclusion_criteria", []), ensure_ascii=False, indent=2)}

Exclusion criteria:
{json.dumps(step.get("exclusion_criteria", []), ensure_ascii=False, indent=2)}

Rules:
- Preserve original sentence wording and punctuation.
- Remove only inline citation markers such as [1], [1-3], or (Author, 2023).
- Do not paraphrase.
- Sentences must be meaningful for later knowledge graph construction.
- Return at most 25 of the most relevant sentences from this text chunk.
- Escape internal double quotes inside JSON strings.

Return strict JSON only:
{{
  "valid_sentences": ["sentence 1", "sentence 2"]
}}

Text:
{text}
"""


def make_repair_prompt(raw):
    return f"""
The following response was intended to be strict JSON but is invalid or truncated.
Extract only the complete valid sentence strings that are present and return strict JSON only.
Do not invent or complete unfinished sentences.

Required schema:
{{
  "valid_sentences": ["sentence 1", "sentence 2"]
}}

Invalid response:
{raw}
"""


def safe_parse_sentences(client, config, prompt, out_dir, context, max_retries=2):
    raw = ""
    for attempt in range(1, max_retries + 1):
        raw = chat_json(client, config, prompt, max_tokens=6000)
        try:
            data = parse_json_object(raw)
            sentences = data.get("valid_sentences", [])
            if isinstance(sentences, list):
                return sentences
        except Exception as exc:
            print(f"JSON parse failed for {context}, attempt {attempt}/{max_retries}: {exc}")
            prompt = make_repair_prompt(raw)

    failure_dir = Path(out_dir) / "step1_parse_failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", context)
    failure_path = failure_dir / f"{safe_name}.txt"
    failure_path.write_text(raw, encoding="utf-8")
    print(f"Skipping {context}; raw response saved to {failure_path}")
    return []


def process_pdf(client, config, pdf_path, chunk_size, overlap, out_dir):
    records = []
    pages = extract_pdf_pages(pdf_path)
    for page in pages:
        chunks = split_text(page["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk_index, chunk in enumerate(chunks, 1):
            context = f"{pdf_path.stem}_page_{page['page']}_chunk_{chunk_index}"
            print(f"Processing {pdf_path.name}, page {page['page']}, chunk {chunk_index}/{len(chunks)}")
            sentences = safe_parse_sentences(client, config, make_prompt(config, chunk), out_dir, context)
            for sentence in sentences:
                sentence = normalize_space(sentence)
                if sentence:
                    records.append(
                        {
                            "sentence": sentence,
                            "source_pdf": pdf_path.name,
                            "source_path": str(pdf_path),
                            "page": page["page"],
                        }
                    )
    return records


def dedupe(records):
    seen = set()
    output = []
    for record in records:
        key = (record["sentence"].casefold(), record.get("source_pdf", ""), record.get("page", ""))
        if key not in seen:
            seen.add(key)
            output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser(description="Step 1: extract domain-relevant sentences from PDFs.")
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--chunk-size", type=int, default=25000)
    parser.add_argument("--overlap", type=int, default=500)
    args = parser.parse_args()

    config = load_config(args.config)
    client = get_client(config)
    ensure_dir(args.out_dir)

    records = []
    for pdf_path in sorted(Path(args.pdf_dir).glob("*.pdf")):
        records.extend(process_pdf(client, config, pdf_path, args.chunk_size, args.overlap, args.out_dir))

    records = dedupe(records)
    json_path = Path(args.out_dir) / "step1_relevant_sentences.json"
    docx_path = Path(args.out_dir) / "step1_relevant_sentences.docx"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    save_sentences_docx(records, docx_path, "Step 1 - Relevant Sentences")
    print(f"Saved {len(records)} records to {json_path}")


if __name__ == "__main__":
    main()
