import argparse
import json
from pathlib import Path

from common import chat_json, ensure_dir, get_client, load_config, parse_json_object, save_sentences_docx


def make_prompt(config, batch):
    step = config["step2"]
    return f"""
You evaluate and refine sentences for a domain knowledge graph.

Domain: {config["domain_name"]}
Goal: {config["graph_goal"]}

KG-worthy criteria:
{json.dumps(step.get("kg_worthy_criteria", []), ensure_ascii=False, indent=2)}

Refinement rules:
{json.dumps(step.get("refinement_rules", []), ensure_ascii=False, indent=2)}

For each input record:
- judge whether the sentence should be kept;
- if kept, refine it for clarity and standalone graph construction;
- preserve scientific meaning and all provenance fields.

Return strict JSON only:
{{
  "results": [
    {{
      "sentence": "original sentence",
      "is_kg_worthy": true,
      "refined_sentence": "refined sentence",
      "reason": "short reason"
    }}
  ]
}}

Input records:
{json.dumps(batch, ensure_ascii=False, indent=2)}
"""


def main():
    parser = argparse.ArgumentParser(description="Step 2: filter and refine extracted sentences.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()

    config = load_config(args.config)
    client = get_client(config)
    ensure_dir(args.out_dir)
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))

    output = []
    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        print(f"Processing Step 2 batch {start // args.batch_size + 1}")
        data = parse_json_object(chat_json(client, config, make_prompt(config, batch), max_tokens=8000))
        by_sentence = {item.get("sentence", ""): item for item in data.get("results", [])}
        for record in batch:
            item = by_sentence.get(record["sentence"], {})
            if item.get("is_kg_worthy"):
                new_record = dict(record)
                new_record["original_sentence"] = record["sentence"]
                new_record["sentence"] = item.get("refined_sentence") or record["sentence"]
                new_record["filter_reason"] = item.get("reason", "")
                output.append(new_record)

    json_path = Path(args.out_dir) / "step2_filtered_refined_sentences.json"
    docx_path = Path(args.out_dir) / "step2_filtered_refined_sentences.docx"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    save_sentences_docx(output, docx_path, "Step 2 - Filtered and Refined Sentences")
    print(f"Saved {len(output)} records to {json_path}")


if __name__ == "__main__":
    main()
