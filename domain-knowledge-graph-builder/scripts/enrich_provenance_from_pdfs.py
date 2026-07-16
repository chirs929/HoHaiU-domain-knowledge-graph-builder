import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def load_pdf_text(pdf_path):
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            pages.append({"page": i, "text": normalize(page.extract_text() or "")})
    return pages


def exact_match(sentence, pages):
    needle = normalize(sentence)
    for page in pages:
        if needle and needle in page["text"]:
            return {"page": page["page"], "score": 1.0, "method": "exact"}
    return None


def fuzzy_match(sentence, pages, threshold):
    needle = normalize(sentence)
    if not needle:
        return None

    best = None
    window_len = max(200, min(len(needle) + 100, 1200))

    for page in pages:
        text = page["text"]
        if not text:
            continue
        candidates = []
        if len(text) <= window_len:
            candidates.append(text)
        else:
            step = max(100, window_len // 2)
            for start in range(0, len(text), step):
                candidates.append(text[start : start + window_len])

        for candidate in candidates:
            score = SequenceMatcher(None, needle.casefold(), candidate.casefold()).ratio()
            if best is None or score > best["score"]:
                best = {"page": page["page"], "score": score, "method": "fuzzy"}

    if best and best["score"] >= threshold:
        return best
    return None


def build_pdf_index(pdf_dir):
    pdf_paths = sorted(Path(pdf_dir).glob("*.pdf"))
    index = []
    for pdf_path in pdf_paths:
        try:
            index.append({"path": str(pdf_path), "name": pdf_path.name, "pages": load_pdf_text(pdf_path)})
            print(f"Indexed {pdf_path.name}")
        except Exception as exc:
            print(f"Failed to index {pdf_path}: {exc}")
    return index


def find_source(sentence, pdf_index, threshold):
    for pdf in pdf_index:
        match = exact_match(sentence, pdf["pages"])
        if match:
            return {**match, "source_pdf": pdf["name"], "source_path": pdf["path"]}

    best = None
    for pdf in pdf_index:
        match = fuzzy_match(sentence, pdf["pages"], threshold)
        if match and (best is None or match["score"] > best["score"]):
            best = {**match, "source_pdf": pdf["name"], "source_path": pdf["path"]}
    return best


def main():
    parser = argparse.ArgumentParser(description="Add source PDF provenance to final graph JSON by matching evidence sentences against PDFs.")
    parser.add_argument("--json", required=True, help="Path to final graph JSON.")
    parser.add_argument("--pdf-dir", required=True, help="Directory containing original PDF papers.")
    parser.add_argument("--output", required=True, help="Output JSON path.")
    parser.add_argument("--threshold", type=float, default=0.82, help="Fuzzy match threshold from 0 to 1.")
    args = parser.parse_args()

    records = json.loads(Path(args.json).read_text(encoding="utf-8"))
    pdf_index = build_pdf_index(args.pdf_dir)

    enriched = []
    for i, record in enumerate(records, 1):
        new_record = dict(record)
        if not new_record.get("source_pdf"):
            match = find_source(new_record.get("sentence", ""), pdf_index, args.threshold)
            if match:
                new_record.update(match)
        enriched.append(new_record)
        print(f"Processed record {i}/{len(records)}")

    Path(args.output).write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved enriched JSON to {args.output}")


if __name__ == "__main__":
    main()
