import argparse
import json
import re
from pathlib import Path

from common import chat_json, ensure_dir, get_client, load_config, parse_json_array


def collect_entities(records):
    seen = {}
    for record in records:
        for entity in record.get("entities", []):
            name = str(entity.get("name", "")).strip()
            label = str(entity.get("label", "")).strip()
            if name:
                seen[(name.casefold(), label.casefold())] = {"name": name, "label": label}
    return sorted(seen.values(), key=lambda x: (x["name"].casefold(), x["label"].casefold()))


def chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def mapping_prompt(config, entities):
    return f"""
You standardize entity names for a domain knowledge graph.

Domain: {config["domain_name"]}
Canonical naming rules:
{json.dumps(config["step4"].get("canonical_rules", []), ensure_ascii=False, indent=2)}

Synonym examples:
{json.dumps(config["step4"].get("synonym_examples", []), ensure_ascii=False, indent=2)}

Return strict JSON array only:
[
  {{
    "canonical": "Canonical Entity Name",
    "label": "Label",
    "variants": ["raw variant 1", "raw variant 2"]
  }}
]

Every input entity name must appear in exactly one variants list.

Input entities:
{json.dumps(entities, ensure_ascii=False, indent=2)}
"""


def normalize_mapping(items):
    output = []
    for item in items:
        if not isinstance(item, dict):
            continue
        canonical = str(item.get("canonical", "")).strip()
        label = str(item.get("label", "")).strip()
        variants = item.get("variants", [])
        if isinstance(variants, str):
            variants = [variants]
        variants = [str(v).strip() for v in variants if str(v).strip()]
        if canonical:
            variants.append(canonical)
            output.append(
                {
                    "canonical": canonical,
                    "label": label,
                    "variants": sorted(set(variants), key=lambda x: x.casefold()),
                }
            )
    return output


def merge_mapping(mapping_lists):
    merged = {}
    for mapping in mapping_lists:
        for item in mapping:
            key = (item["canonical"].casefold(), item.get("label", "").casefold())
            bucket = merged.setdefault(
                key,
                {"canonical": item["canonical"], "label": item.get("label", ""), "variants": set()},
            )
            bucket["variants"].update(item.get("variants", []))
            bucket["variants"].add(item["canonical"])
    return [
        {"canonical": v["canonical"], "label": v["label"], "variants": sorted(v["variants"], key=lambda x: x.casefold())}
        for v in sorted(merged.values(), key=lambda x: (x["canonical"].casefold(), x["label"].casefold()))
    ]


def build_lookup(mapping):
    by_label = {}
    by_name_candidates = {}
    for item in mapping:
        canonical = item["canonical"]
        label = item.get("label", "")
        for variant in item.get("variants", []) + [canonical]:
            key = variant.casefold()
            by_label[(key, label.casefold())] = canonical
            by_name_candidates.setdefault(key, set()).add(canonical)
    by_name = {k: next(iter(v)) for k, v in by_name_candidates.items() if len(v) == 1}
    return by_label, by_name


def lookup_name(name, label, lookup):
    by_label, by_name = lookup
    return by_label.get((name.casefold(), label.casefold())) or by_name.get(name.casefold()) or name


def rewrite_cypher(cypher, lookup):
    pattern = re.compile(
        r'(\([A-Za-z_][A-Za-z0-9_]*\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\{[^{}]*?name\s*:\s*)(["\'])(.*?)(\3)',
        flags=re.IGNORECASE | re.DOTALL,
    )

    def repl(match):
        prefix = match.group(1)
        label = match.group(2)
        name = match.group(4)
        canonical = lookup_name(name, label, lookup).replace('"', '\\"')
        return f'{prefix}"{canonical}"'

    return pattern.sub(repl, cypher or "")


def main():
    parser = argparse.ArgumentParser(description="Step 4: standardize entities and unify Cypher names.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--chunk-size", type=int, default=120)
    args = parser.parse_args()

    config = load_config(args.config)
    client = get_client(config)
    ensure_dir(args.out_dir)
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))

    entities = collect_entities(records)
    mapping_lists = []
    for index, chunk in enumerate(chunks(entities, args.chunk_size), 1):
        print(f"Processing Step 4 entity chunk {index}")
        mapping_lists.append(normalize_mapping(parse_json_array(chat_json(client, config, mapping_prompt(config, chunk), max_tokens=8000))))

    chunk_mapping = merge_mapping(mapping_lists)
    print("Running global mapping alignment")
    final_mapping = normalize_mapping(parse_json_array(chat_json(client, config, mapping_prompt(config, chunk_mapping), max_tokens=8000)))
    if not final_mapping:
        final_mapping = chunk_mapping

    lookup = build_lookup(final_mapping)
    final_records = []
    for record in records:
        new_record = dict(record)
        new_record["cypher"] = rewrite_cypher(record.get("cypher", ""), lookup)
        new_entities = []
        for entity in record.get("entities", []):
            name = str(entity.get("name", "")).strip()
            label = str(entity.get("label", "")).strip()
            if name:
                new_entities.append({"name": lookup_name(name, label, lookup), "label": label})
        new_record["entities"] = new_entities
        final_records.append(new_record)

    Path(args.out_dir, "step4_entity_mapping.json").write_text(json.dumps(final_mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_dir, "step4_Final_Cypher_Entities.json").write_text(json.dumps(final_records, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_dir, "step4_Final_Cypher_Code.cypher").write_text(
        "\n\n".join(record.get("cypher", "") for record in final_records if record.get("cypher")),
        encoding="utf-8",
    )
    print(f"Saved final JSON and Cypher to {args.out_dir}")


if __name__ == "__main__":
    main()
