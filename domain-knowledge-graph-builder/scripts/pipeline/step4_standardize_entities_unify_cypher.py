import argparse
import json
import re
import time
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


def repair_prompt(raw):
    return f"""
The following response was intended to be a strict JSON array but is invalid.
Extract only the complete mapping objects that are present and return strict JSON array only.
Do not invent variants or canonical names.

Required object schema:
[
  {{
    "canonical": "Canonical Entity Name",
    "label": "Label",
    "variants": ["raw variant 1", "raw variant 2"]
  }}
]

Invalid response:
{raw}
"""


def parse_mapping_response(client, config, prompt, out_dir, context, retries=4):
    raw = ""
    current_prompt = prompt
    for attempt in range(1, retries + 1):
        try:
            raw = chat_json(client, config, current_prompt, max_tokens=8000)
            return normalize_mapping(parse_json_array(raw))
        except Exception as exc:
            if attempt == retries:
                break
            wait_seconds = min(60, 10 * attempt)
            print(f"Step 4 mapping parse failed for {context}, retry {attempt}/{retries - 1} in {wait_seconds}s: {exc}")
            current_prompt = repair_prompt(raw) if raw else prompt
            time.sleep(wait_seconds)

    failure_dir = Path(out_dir) / "step4_parse_failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    safe_context = re.sub(r"[^A-Za-z0-9_.-]+", "_", context)
    failure_path = failure_dir / f"{safe_context}.txt"
    failure_path.write_text(raw, encoding="utf-8")
    print(f"Step 4 mapping failed for {context}; raw response saved to {failure_path}")
    return []


def load_checkpoint(checkpoint_path):
    done = {}
    if not checkpoint_path.exists():
        return done
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        done[int(item["chunk_index"])] = item.get("mapping", [])
    return done


def append_checkpoint(checkpoint_path, chunk_index, mapping):
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"chunk_index": chunk_index, "mapping": mapping}, ensure_ascii=False) + "\n")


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

    out_dir = Path(args.out_dir)
    checkpoint_path = out_dir / "step4_entity_mapping_chunks.checkpoint.jsonl"
    done_chunks = load_checkpoint(checkpoint_path)

    entities = collect_entities(records)
    mapping_lists = []
    for index, chunk in enumerate(chunks(entities, args.chunk_size), 1):
        if index in done_chunks:
            print(f"Skipping Step 4 entity chunk {index} from checkpoint")
            mapping_lists.append(done_chunks[index])
            continue
        print(f"Processing Step 4 entity chunk {index}")
        chunk_result = parse_mapping_response(client, config, mapping_prompt(config, chunk), out_dir, f"chunk_{index}")
        append_checkpoint(checkpoint_path, index, chunk_result)
        mapping_lists.append(chunk_result)

    chunk_mapping = merge_mapping(mapping_lists)
    print("Running global mapping alignment")
    final_mapping = parse_mapping_response(client, config, mapping_prompt(config, chunk_mapping), out_dir, "global_alignment", retries=2)
    if not final_mapping:
        print("Global mapping alignment failed or returned empty output; using merged chunk mapping.")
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
