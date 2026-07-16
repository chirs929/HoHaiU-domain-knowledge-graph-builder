import argparse
import json
import re
from pathlib import Path

from common import chat_json, ensure_dir, get_client, load_config, parse_json_object


def label_lines(config):
    labels = config["step3"].get("entity_labels", {})
    return "\n".join(f"- {label}: {desc}" for label, desc in labels.items())


def make_prompt(config, record):
    rels = config["step3"].get("relationship_types", [])
    return f"""
You construct Neo4j Cypher for a domain knowledge graph.

Domain: {config["domain_name"]}
Goal: {config["graph_goal"]}

Entity labels:
{label_lines(config)}

Allowed or preferred relationship types:
{json.dumps(rels, ensure_ascii=False)}

Rules:
- Use only knowledge supported by the sentence.
- Create nodes first using independent MERGE statements.
- Then create relationships using assigned variables.
- Do not merge nodes and relationships in one line.
- Always use double quotes for Cypher string properties.
- Escape internal double quotes.
- Relationships must be directed and semantically clear.
- If effect direction is stated, prefer specific relationship types such as INCREASES or DECREASES.

Return strict JSON only:
{{
  "cypher": "MERGE ...\\nMERGE ...",
  "entities": [
    {{"name": "Entity Name", "label": "Label"}}
  ]
}}

Sentence:
{record["sentence"]}
"""


def normalize_entities(entities):
    output = []
    for entity in entities if isinstance(entities, list) else []:
        if isinstance(entity, dict):
            name = str(entity.get("name", "")).strip()
            label = str(entity.get("label", "")).strip()
            if name:
                output.append({"name": name, "label": label})
        elif isinstance(entity, str):
            text = entity.strip()
            if text:
                output.append({"name": text, "label": ""})
    return output


def main():
    parser = argparse.ArgumentParser(description="Step 3: generate initial Cypher and entities.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    client = get_client(config)
    ensure_dir(args.out_dir)
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))

    output = []
    for index, record in enumerate(records, 1):
        print(f"Processing Step 3 record {index}/{len(records)}")
        try:
            data = parse_json_object(chat_json(client, config, make_prompt(config, record), max_tokens=8000))
            new_record = dict(record)
            new_record["cypher"] = data.get("cypher", "")
            new_record["entities"] = normalize_entities(data.get("entities", []))
            output.append(new_record)
        except Exception as exc:
            new_record = dict(record)
            new_record["cypher"] = ""
            new_record["entities"] = []
            new_record["error"] = str(exc)
            output.append(new_record)

    json_path = Path(args.out_dir) / "step3_initial_cypher_entities.json"
    json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(output)} records to {json_path}")


if __name__ == "__main__":
    main()
