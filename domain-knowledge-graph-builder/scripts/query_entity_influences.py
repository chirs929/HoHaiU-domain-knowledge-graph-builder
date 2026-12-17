import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from report_traceable_pdf import build_traceable_pdf_report


NODE_RE = re.compile(
    r"MERGE\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\{\s*name\s*:\s*([\"'])(.*?)\3\s*\}\s*\)",
    re.IGNORECASE,
)
REL_RE = re.compile(
    r"MERGE\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*-\s*\[\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]\s*->\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
    re.IGNORECASE,
)


def norm(text):
    return re.sub(r"\s+", " ", str(text).strip()).casefold()


def load_records(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected final graph JSON to be a list of records.")
    return data


def parse_cypher(cypher):
    nodes = {}
    for var, label, _quote, name in NODE_RE.findall(cypher or ""):
        nodes[var] = {"name": name, "label": label}

    relationships = []
    for source_var, rel_type, target_var in REL_RE.findall(cypher or ""):
        if source_var in nodes and target_var in nodes:
            relationships.append(
                {
                    "source": nodes[source_var],
                    "relationship": rel_type,
                    "target": nodes[target_var],
                }
            )
    return relationships


def provenance(record):
    keys = ["source_pdf", "source_file", "paper_title", "doi", "page"]
    return {key: record.get(key) for key in keys if record.get(key) not in (None, "")}


def query(records, target, include_outgoing=True):
    target_key = norm(target)
    matches = []

    for index, record in enumerate(records, 1):
        for rel in parse_cypher(record.get("cypher", "")):
            source_name = rel["source"]["name"]
            target_name = rel["target"]["name"]
            direction = None

            if norm(target_name) == target_key:
                direction = "incoming"
                other = rel["source"]
            elif include_outgoing and norm(source_name) == target_key:
                direction = "outgoing"
                other = rel["target"]
            else:
                continue

            matches.append(
                {
                    "record_index": index,
                    "direction": direction,
                    "other_entity": other,
                    "target_entity": rel["target"] if direction == "incoming" else rel["source"],
                    "relationship": rel["relationship"],
                    "sentence": record.get("sentence", ""),
                    "provenance": provenance(record),
                    "cypher": record.get("cypher", ""),
                }
            )
    return matches


def summarize(matches):
    grouped = defaultdict(int)
    for item in matches:
        other = item["other_entity"]
        key = (item["direction"], other["name"], other.get("label", ""), item["relationship"])
        grouped[key] += 1

    summary = []
    for (direction, name, label, relationship), count in sorted(grouped.items()):
        summary.append(
            {
                "direction": direction,
                "other_entity": {"name": name, "label": label},
                "relationship": relationship,
                "evidence_count": count,
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Query entity influence relationships from final graph JSON.")
    parser.add_argument("--json", required=True, help="Path to step4_Final_Cypher_Entities.json")
    parser.add_argument("--target", required=True, help="Target entity name, e.g. Yield Stress")
    parser.add_argument("--incoming-only", action="store_true", help="Only return entities affecting the target.")
    parser.add_argument("--output", help="Optional path to save JSON results.")
    parser.add_argument("--report-pdf", help="Optional path to generate a traceable PDF report.")
    parser.add_argument("--report-max-evidence", type=int, default=30, help="Maximum evidence items included in the PDF report.")
    parser.add_argument("--max-evidence", type=int, default=50, help="Maximum evidence items printed to stdout. Full results are saved when --output is used.")
    args = parser.parse_args()

    records = load_records(args.json)
    matches = query(records, args.target, include_outgoing=not args.incoming_only)
    result = {"target": args.target, "summary": summarize(matches), "evidence": matches}

    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.report_pdf:
        build_traceable_pdf_report(result, args.report_pdf, max_evidence=args.report_max_evidence)

    display_result = {
        "target": args.target,
        "summary": result["summary"],
        "evidence_count": len(matches),
        "evidence": matches[: max(0, args.max_evidence)],
    }
    if args.output and len(matches) > args.max_evidence:
        display_result["note"] = f"Printed first {args.max_evidence} evidence items. Full results saved to {args.output}."
    if args.report_pdf:
        display_result["report_pdf"] = args.report_pdf

    print(json.dumps(display_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
