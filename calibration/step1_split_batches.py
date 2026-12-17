r"""
Plan A - Step 1: Deterministic 3-Way Disjoint Split of KG Relationships
---------------------------------------------------------------------
Splits all parseable Cypher relationships in step4_Final_Cypher_Entities.json into:
  1. batch1_manual_seed_200.csv   : 200 random triples for human annotation (Stage 1 calibration)
  2. batch2_val_disjoint_200.csv  : 200 strictly disjoint random triples for Stage-1 LLM eval + human correction
  3. batch3_remaining.csv         : All remaining triples for Stage-2 Final Calibrated LLM screening

"""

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


def parse_relationships(cypher: str):
    nodes = {}
    for var, label, name in NODE_PATTERN.findall(cypher or ""):
        nodes[var] = {"name": name, "label": label}

    relationships = []
    for source_var, relationship, target_var in REL_PATTERN.findall(cypher or ""):
        source = nodes.get(source_var)
        target = nodes.get(target_var)
        if source and target:
            relationships.append(
                (source["name"], source["label"], relationship, target["name"], target["label"])
            )
    return relationships


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Create 3 strictly disjoint KG evaluation batches.")
    parser.add_argument("--json", required=True, help="Path to step4_Final_Cypher_Entities.json")
    parser.add_argument("--out-dir", required=True, help="Directory to save split CSV files")
    parser.add_argument("--batch1-size", type=int, default=200)
    parser.add_argument("--batch2-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260714)
    args = parser.parse_args()

    records = json.loads(Path(args.json).read_text(encoding="utf-8"))
    all_rows = []
    pdfs = set()

    for rec_idx, record in enumerate(records, 1):
        pdf_name = record.get("source_pdf", "")
        if pdf_name:
            pdfs.add(pdf_name)
        for head, head_lbl, rel, tail, tail_lbl in parse_relationships(record.get("cypher", "")):
            all_rows.append(
                {
                    "global_id": f"R{len(all_rows)+1:05d}",
                    "record_index": rec_idx,
                    "source_pdf": pdf_name,
                    "page": record.get("page", ""),
                    "head_entity": head,
                    "head_label": head_lbl,
                    "relationship": rel,
                    "tail_entity": tail,
                    "tail_label": tail_lbl,
                    "evidence_sentence": record.get("sentence", ""),
                }
            )

    total = len(all_rows)
    if total < args.batch1_size + args.batch2_size:
        raise SystemExit(f"Not enough relationships ({total}) for requested batch sizes.")

    rng = random.Random(args.seed)
    indices = list(range(total))
    rng.shuffle(indices)

    b1_idx = indices[: args.batch1_size]
    b2_idx = indices[args.batch1_size : args.batch1_size + args.batch2_size]
    b3_idx = indices[args.batch1_size + args.batch2_size :]

    out_dir = Path(args.out_dir)

    base_fields = [
        "sample_id",
        "global_id",
        "source_pdf",
        "page",
        "head_entity",
        "relationship",
        "tail_entity",
        "evidence_sentence",
    ]
    human_fields = base_fields + [
        "human_score",       # Fill: 2 (完全正确), 1 (部分正确), 0 (错误)
        "human_error_type",  # Optional: direction_inverted | entity_error | wrong_rel | unsupported | missing_condition
        "human_reason",      # Brief explanation for calibration exemplars
    ]

    b1_rows = []
    for i, idx in enumerate(b1_idx, 1):
        r = all_rows[idx]
        b1_rows.append(
            {
                "sample_id": f"B1-{i:03d}",
                **{k: r[k] for k in base_fields if k != "sample_id"},
                "human_score": "",
                "human_error_type": "",
                "human_reason": "",
            }
        )

    b2_rows = []
    for i, idx in enumerate(b2_idx, 1):
        r = all_rows[idx]
        b2_rows.append(
            {
                "sample_id": f"B2-{i:03d}",
                **{k: r[k] for k in base_fields if k != "sample_id"},
            }
        )

    b3_rows = []
    for i, idx in enumerate(b3_idx, 1):
        r = all_rows[idx]
        b3_rows.append(
            {
                "sample_id": f"B3-{i:05d}",
                **{k: r[k] for k in base_fields if k != "sample_id"},
            }
        )

    p1 = out_dir / "batch1_manual_seed_200.csv"
    p2 = out_dir / "batch2_val_disjoint_200.csv"
    p3 = out_dir / "batch3_remaining.csv"

    write_csv(p1, b1_rows, human_fields)
    write_csv(p2, b2_rows, base_fields)
    write_csv(p3, b3_rows, base_fields)

    print("=" * 60)
    print(f"Source JSON       : {args.json}")
    print(f"Unique PDFs found : {len(pdfs)}")
    print(f"Total records     : {len(records)}")
    print(f"Total relations   : {total}")
    print(f"  -> Batch 1 (Seed Manual) : {len(b1_rows):5d} -> {p1}")
    print(f"  -> Batch 2 (Disjoint Val): {len(b2_rows):5d} -> {p2}")
    print(f"  -> Batch 3 (Remaining)   : {len(b3_rows):5d} -> {p3}")
    print(f"Overlap check     : {len(set(b1_idx) & set(b2_idx))} (B1&B2), {len(set(b1_idx) & set(b3_idx))} (B1&B3), {len(set(b2_idx) & set(b3_idx))} (B2&B3)")
    print("=" * 60)


if __name__ == "__main__":
    main()
