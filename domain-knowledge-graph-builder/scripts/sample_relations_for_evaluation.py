import argparse
import csv
import json
import random
import re
from pathlib import Path


NODE_PATTERN = re.compile(
    r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\{\s*name\s*:\s*\"([^\"]+)\"",
    re.I,
)
REL_PATTERN = re.compile(
    r"MERGE\s*\(([A-Za-z_][A-Za-z0-9_]*)\)\s*-\s*\[:([A-Za-z_][A-Za-z0-9_]*)\]\s*->\s*\(([A-Za-z_][A-Za-z0-9_]*)\)",
    re.I,
)


def parse_relationships(cypher):
    nodes = {}
    for var, label, name in NODE_PATTERN.findall(cypher or ""):
        nodes[var] = {"name": name, "label": label}

    relationships = []
    for source_var, relationship, target_var in REL_PATTERN.findall(cypher or ""):
        source = nodes.get(source_var)
        target = nodes.get(target_var)
        if source and target:
            relationships.append((source["name"], relationship, target["name"]))
    return relationships


def main():
    parser = argparse.ArgumentParser(
        description="Randomly sample entity-relation pairs from step4_Final_Cypher_Entities.json for evaluation."
    )
    parser.add_argument("--json", required=True, help="Path to step4_Final_Cypher_Entities.json.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260714)
    args = parser.parse_args()

    records = json.loads(Path(args.json).read_text(encoding="utf-8"))
    candidates = []

    for record in records:
        for head_entity, relationship, tail_entity in parse_relationships(record.get("cypher", "")):
            candidates.append(
                {
                    "source_pdf": record.get("source_pdf", ""),
                    "page": record.get("page", ""),
                    "head_entity": head_entity,
                    "relationship": relationship,
                    "tail_entity": tail_entity,
                    "evidence_sentence": record.get("sentence", ""),
                }
            )

    if not candidates:
        raise SystemExit("No parseable Cypher relationships found.")

    rng = random.Random(args.seed)
    sample_size = min(args.sample_size, len(candidates))
    sampled = rng.sample(candidates, sample_size)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_id",
        "source_pdf",
        "page",
        "head_entity",
        "relationship",
        "tail_entity",
        "evidence_sentence",
    ]
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, item in enumerate(sampled, 1):
            writer.writerow({"sample_id": f"{index:03d}", **item})

    print(f"records={len(records)}")
    print(f"relationships={len(candidates)}")
    print(f"sampled={sample_size}")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
