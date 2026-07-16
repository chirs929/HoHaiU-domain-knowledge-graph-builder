import argparse
import json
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

Return strict JSON only:
{{
  "valid_sentences": ["sentence 1", "sentence 2"]
}}

Text:
{text}
"""


def process_pdf(client, config, pdf_path, chunk_size, overlap):
    records = []
    pages = extract_pdf_pages(pdf_path)
    for page in pages:
        chunks = split_text(page["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk_index, chunk in enumerate(chunks, 1):
            print(f"Processing {pdf_path.name}, page {page['page']}, chunk {chunk_index}/{len(chunks)}")
            raw = chat_json(client, config, make_prompt(config, chunk), max_tokens=8000)
            data = parse_json_object(raw)
            for sentence in data.get("valid_sentences", []):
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
        records.extend(process_pdf(client, config, pdf_path, args.chunk_size, args.overlap))

    records = dedupe(records)
    json_path = Path(args.out_dir) / "step1_relevant_sentences.json"
    docx_path = Path(args.out_dir) / "step1_relevant_sentences.docx"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    save_sentences_docx(records, docx_path, "Step 1 - Relevant Sentences")
    print(f"Saved {len(records)} records to {json_path}")


if __name__ == "__main__":
    main()
