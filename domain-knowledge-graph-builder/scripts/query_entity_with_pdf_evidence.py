import argparse
import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

from query_entity_influences import load_records, query, summarize
from report_traceable_pdf import build_traceable_pdf_report


def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def load_pdf_pages(pdf_path):
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            text = normalize(page.extract_text() or "")
            if text:
                pages.append({"page": page_number, "text": text})
    return pages


def build_pdf_index(pdf_dir):
    pdf_index = []
    for pdf_path in sorted(Path(pdf_dir).glob("*.pdf")):
        try:
            pages = load_pdf_pages(pdf_path)
            pdf_index.append({"source_pdf": pdf_path.name, "source_path": str(pdf_path), "pages": pages})
            print(f"Indexed {pdf_path.name} ({len(pages)} text pages)")
        except Exception as exc:
            print(f"Failed to index {pdf_path}: {exc}")
    return pdf_index


def sentence_windows(text, window_len, step):
    if len(text) <= window_len:
        yield text
        return
    for start in range(0, len(text), step):
        yield text[start : start + window_len]


def find_candidate_sources(sentence, pdf_index, top_k=5):
    needle = normalize(sentence)
    if not needle:
        return []

    candidates = []

    for pdf in pdf_index:
        for page in pdf["pages"]:
            page_text = page["text"]
            if needle in page_text:
                candidates.append(
                    {
                        "source_pdf": pdf["source_pdf"],
                        "source_path": pdf["source_path"],
                        "page": page["page"],
                        "score": 1.0,
                        "method": "exact",
                        "text_excerpt": make_excerpt(page_text, needle),
                    }
                )
                continue

            window_len = max(300, min(len(needle) + 250, 1600))
            step = max(150, window_len // 2)
            for window in sentence_windows(page_text, window_len, step):
                score = SequenceMatcher(None, needle.casefold(), window.casefold()).ratio()
                if score >= 0.65:
                    candidates.append(
                        {
                            "source_pdf": pdf["source_pdf"],
                            "source_path": pdf["source_path"],
                            "page": page["page"],
                            "score": round(score, 4),
                            "method": "fuzzy",
                            "text_excerpt": window,
                        }
                    )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]


def make_excerpt(page_text, sentence):
    index = page_text.find(sentence)
    if index == -1:
        return page_text[:1200]
    start = max(0, index - 300)
    end = min(len(page_text), index + len(sentence) + 300)
    return page_text[start:end]


def get_client():
    try:
        import openai
    except ImportError as exc:
        raise RuntimeError("Install openai to use --use-llm: python -m pip install openai") from exc

    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set DEEPSEEK_API_KEY or OPENAI_API_KEY to use --use-llm.")

    if os.environ.get("DEEPSEEK_API_KEY"):
        return openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com/v1"), "deepseek-chat"

    return openai.OpenAI(api_key=api_key), os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")


def llm_verify_and_explain(client, model, evidence_item, candidates):
    compact_candidates = [
        {
            "candidate_id": i + 1,
            "source_pdf": c["source_pdf"],
            "page": c["page"],
            "score": c["score"],
            "method": c["method"],
            "text_excerpt": c["text_excerpt"][:1800],
        }
        for i, c in enumerate(candidates)
    ]

    prompt = f"""
You verify source evidence for a literature-derived knowledge graph relation.

Relation:
- source entity: {evidence_item["other_entity"]["name"]} ({evidence_item["other_entity"].get("label", "")})
- relationship: {evidence_item["relationship"]}
- target entity: {evidence_item["target_entity"]["name"]} ({evidence_item["target_entity"].get("label", "")})

Evidence sentence from graph JSON:
{evidence_item["sentence"]}

Candidate PDF excerpts:
{json.dumps(compact_candidates, ensure_ascii=False, indent=2)}

Tasks:
1. Select the best candidate source for the evidence sentence.
2. Explain whether the excerpt supports the graph relation.
3. Briefly interpret how the source entity affects or relates to the target entity.

Return strict JSON only:
{{
  "best_candidate_id": 1,
  "confidence": "high|medium|low",
  "supports_relation": true,
  "source_explanation": "...",
  "relation_interpretation": "..."
}}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1200,
    )

    text = response.choices[0].message.content.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def enrich_evidence(matches, pdf_index, use_llm=False, max_llm_items=20):
    client = None
    model = None
    if use_llm:
        client, model = get_client()

    enriched = []
    for index, item in enumerate(matches, 1):
        new_item = dict(item)
        candidates = find_candidate_sources(item.get("sentence", ""), pdf_index)
        new_item["pdf_candidates"] = candidates

        if candidates:
            new_item["best_pdf_match"] = candidates[0]

        if use_llm and candidates and index <= max_llm_items:
            try:
                llm_result = llm_verify_and_explain(client, model, new_item, candidates)
                new_item["llm_source_verification"] = llm_result
                candidate_id = int(llm_result.get("best_candidate_id", 1)) - 1
                if 0 <= candidate_id < len(candidates):
                    new_item["best_pdf_match"] = candidates[candidate_id]
            except Exception as exc:
                new_item["llm_source_verification_error"] = str(exc)

        enriched.append(new_item)
        print(f"Processed evidence {index}/{len(matches)}")

    return enriched


def main():
    parser = argparse.ArgumentParser(description="Query entity relationships and trace evidence sentences back to original PDFs.")
    parser.add_argument("--json", required=True, help="Path to final graph JSON.")
    parser.add_argument("--target", required=True, help="Target entity name.")
    parser.add_argument("--pdf-dir", required=True, help="Directory containing original PDFs.")
    parser.add_argument("--incoming-only", action="store_true", help="Only return entities affecting the target.")
    parser.add_argument("--output", required=True, help="Output JSON path.")
    parser.add_argument("--report-pdf", help="Optional path to generate a traceable PDF report.")
    parser.add_argument("--report-max-evidence", type=int, default=30, help="Maximum evidence items included in the PDF report.")
    parser.add_argument("--use-llm", action="store_true", help="Use an LLM to verify source candidates and interpret relations.")
    parser.add_argument("--max-llm-items", type=int, default=20, help="Maximum evidence items sent to LLM.")
    args = parser.parse_args()

    records = load_records(args.json)
    matches = query(records, args.target, include_outgoing=not args.incoming_only)
    pdf_index = build_pdf_index(args.pdf_dir)
    enriched = enrich_evidence(matches, pdf_index, use_llm=args.use_llm, max_llm_items=args.max_llm_items)

    result = {
        "target": args.target,
        "summary": summarize(enriched),
        "evidence_count": len(enriched),
        "evidence": enriched,
    }

    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved result to {args.output}")
    if args.report_pdf:
        build_traceable_pdf_report(result, args.report_pdf, max_evidence=args.report_max_evidence)
        print(f"Saved traceable PDF report to {args.report_pdf}")


if __name__ == "__main__":
    main()
