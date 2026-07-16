import argparse
import json
import time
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


def load_done_batches(checkpoint_path):
    done = {}
    if not checkpoint_path.exists():
        return done
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        done[int(item["batch_index"])] = item.get("records", [])
    return done


def append_checkpoint(checkpoint_path, batch_index, records):
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"batch_index": batch_index, "records": records}, ensure_ascii=False) + "\n")


def request_batch(client, config, batch, retries=5):
    prompt = make_prompt(config, batch)
    for attempt in range(1, retries + 1):
        try:
            return parse_json_object(chat_json(client, config, prompt, max_tokens=8000))
        except Exception as exc:
            if attempt == retries:
                raise
            wait_seconds = min(60, 10 * attempt)
            print(f"Step 2 request failed, retry {attempt}/{retries - 1} in {wait_seconds}s: {exc}")
            time.sleep(wait_seconds)


def process_batch(client, config, batch):
    data = request_batch(client, config, batch)
    by_sentence = {item.get("sentence", ""): item for item in data.get("results", [])}
    output = []
    for record in batch:
        item = by_sentence.get(record["sentence"], {})
        if item.get("is_kg_worthy"):
            new_record = dict(record)
            new_record["original_sentence"] = record["sentence"]
            new_record["sentence"] = item.get("refined_sentence") or record["sentence"]
            new_record["filter_reason"] = item.get("reason", "")
            output.append(new_record)
    return output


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

    out_dir = Path(args.out_dir)
    checkpoint_path = out_dir / "step2_filtered_refined_sentences.checkpoint.jsonl"
    done_batches = load_done_batches(checkpoint_path)
    output = []
    for start in range(0, len(records), args.batch_size):
        batch_index = start // args.batch_size + 1
        if batch_index in done_batches:
            print(f"Skipping Step 2 batch {batch_index} from checkpoint")
            output.extend(done_batches[batch_index])
            continue

        batch = records[start : start + args.batch_size]
        print(f"Processing Step 2 batch {batch_index}")
        batch_output = process_batch(client, config, batch)
        append_checkpoint(checkpoint_path, batch_index, batch_output)
        output.extend(batch_output)

    json_path = out_dir / "step2_filtered_refined_sentences.json"
    docx_path = out_dir / "step2_filtered_refined_sentences.docx"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    save_sentences_docx(output, docx_path, "Step 2 - Filtered and Refined Sentences")
    print(f"Saved {len(output)} records to {json_path}")


if __name__ == "__main__":
    main()
