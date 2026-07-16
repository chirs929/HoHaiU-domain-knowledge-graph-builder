import argparse
import csv
import json
import os
import time
from pathlib import Path

import openai


def build_prompt(row):
    return f"""
You evaluate whether one extracted knowledge-graph relation is supported by its source sentence.

Extracted relation:
head_entity: {row["head_entity"]}
relationship: {row["relationship"]}
tail_entity: {row["tail_entity"]}

Source sentence:
{row["evidence_sentence"]}

Use exactly one of these three categories:
1. 完全正确: the extracted head entity, tail entity, relationship type, direction, and level of detail are fully supported by the source sentence.
2. 部分正确: the core information is supported, but the extraction is not fully precise. Examples: relationship type is too broad or slightly too strong, direction is implicit but plausible, an important condition/range is missing, entity wording is slightly over-standardized, or the relation is correct but lacks detail. It must not contain fabricated information.
3. 错误: the extraction contains information not supported by the source sentence. Examples: wrong entity, wrong direction, wrong relationship type, causal claim where only unrelated co-occurrence is stated, or fabricated/unsupported content.

Additional rules:
- Judge only against the given source sentence, not outside knowledge.
- If a causal relationship is extracted but the sentence only states coexistence or measurement, mark 部分正确 or 错误 depending on support.
- If the sentence supports the entities but not the direction, mark 错误.
- If the relation is broadly correct but misses conditions such as dosage, time, shear rate, or mixture type, mark 部分正确.
- If abbreviations or canonical names are reasonable synonyms in context, do not penalize them.

Return strict JSON only:
{{
  "llm_score": "完全正确|部分正确|错误",
  "score_numeric": 2,
  "reason": "one concise Chinese explanation"
}}
"""


def parse_json(text):
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def score_to_numeric(score):
    return {"完全正确": 2, "部分正确": 1, "错误": 0}.get(score, "")


def main():
    parser = argparse.ArgumentParser(description="Use an LLM to score sampled KG relation evaluations.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-chat")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key. Set environment variable {args.api_key_env}.")

    client = openai.OpenAI(api_key=api_key, base_url=args.base_url)

    with Path(args.input).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    output_rows = []
    for index, row in enumerate(rows, 1):
        print(f"Scoring sample {index}/{len(rows)}")
        result = None
        prompt = build_prompt(row)
        for attempt in range(1, 4):
            try:
                response = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    top_p=0.9,
                    max_tokens=500,
                )
                result = parse_json(response.choices[0].message.content)
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                wait_seconds = 5 * attempt
                print(f"Retrying sample {index} in {wait_seconds}s: {exc}")
                time.sleep(wait_seconds)

        llm_score = str(result.get("llm_score", "")).strip()
        numeric = result.get("score_numeric", score_to_numeric(llm_score))
        if numeric not in [0, 1, 2]:
            numeric = score_to_numeric(llm_score)

        output_rows.append(
            {
                "sample_id": row.get("sample_id", ""),
                "source_pdf": row.get("source_pdf", ""),
                "page": row.get("page", ""),
                "head_entity": row.get("head_entity", ""),
                "relationship": row.get("relationship", ""),
                "tail_entity": row.get("tail_entity", ""),
                "evidence_sentence": row.get("evidence_sentence", ""),
                "llm_score": llm_score,
                "score_numeric": numeric,
                "llm_reason": str(result.get("reason", "")).strip(),
            }
        )

    fieldnames = [
        "sample_id",
        "source_pdf",
        "page",
        "head_entity",
        "relationship",
        "tail_entity",
        "evidence_sentence",
        "llm_score",
        "score_numeric",
        "llm_reason",
    ]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Saved {len(output_rows)} scored rows to {output_path}")


if __name__ == "__main__":
    main()
