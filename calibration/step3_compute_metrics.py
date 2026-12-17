r"""
Plan A - Step 3: Compute Publication-Ready Verification Metrics
---------------------------------------------------------------
Reads:
  1. Batch 1 (200 human-annotated seed triples)
  2. Batch 2 (200 disjoint triples: Stage-1 LLM score vs. Human audit/correction)
  3. Batch 3 (Remaining triples scored by Stage-2 Final Calibrated LLM) [optional]

Outputs:
  - Exact counts & percentages for Score 2 / 1 / 0 at every stage
  - Batch 2 pre-correction Human-LLM agreement (%), Cohen's kappa, 3x3 confusion matrix, Macro-F1
  - Combined full-graph quality summary (400 expert-verified + remaining calibrated-LLM-evaluated)
  - A ready-to-cite JSON summary file for Section 2.2.3 & Response Letter

Usage:
  python step3_compute_metrics.py ^
      --batch1 "data\batch1_manual_seed_200.csv" ^
      --batch2-audited "data\batch2_stage1_assessment_report.csv" ^
      --batch3 "data\batch3_final_calibrated_report.csv" ^
      --out-json "data\planA_metrics_summary.json"
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABEL_TO_SCORE = {"完全正确": 2, "部分正确": 1, "错误": 0, "2": 2, "1": 1, "0": 0}


def parse_score(val):
    if val is None:
        return None
    s = str(val).strip()
    if s in LABEL_TO_SCORE:
        return LABEL_TO_SCORE[s]
    try:
        iv = int(float(s))
        if iv in (0, 1, 2):
            return iv
    except ValueError:
        pass
    return None


def load_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dist_summary(scores):
    n = len(scores)
    c = Counter(scores)
    return {
        "n": n,
        "score_2_fully_correct": c[2],
        "score_2_pct": round(c[2] / n * 100, 2) if n else 0.0,
        "score_1_partially_correct": c[1],
        "score_1_pct": round(c[1] / n * 100, 2) if n else 0.0,
        "score_0_incorrect": c[0],
        "score_0_pct": round(c[0] / n * 100, 2) if n else 0.0,
    }


def cohen_kappa(y_true, y_pred, labels=(2, 1, 0)):
    n = len(y_true)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    ct = Counter(y_true)
    cp = Counter(y_pred)
    pe = sum((ct[k] / n) * (cp[k] / n) for k in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)


def macro_f1(y_true, y_pred, labels=(2, 1, 0)):
    f1s = []
    for k in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == k and b == k)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != k and b == k)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == k and b != k)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def main():
    parser = argparse.ArgumentParser(description="Compute Plan A KG evaluation metrics.")
    parser.add_argument("--batch1", required=True)
    parser.add_argument("--batch2-audited", required=True)
    parser.add_argument("--batch3", default=None)
    parser.add_argument("--out-json", default="planA_metrics_summary.json")
    args = parser.parse_args()

    b1_rows = load_csv(Path(args.batch1))
    b1_scores = [parse_score(r.get("human_score")) for r in b1_rows]
    b1_scores = [s for s in b1_scores if s is not None]

    b2_rows = load_csv(Path(args.batch2_audited))
    y_human, y_llm = [], []
    for r in b2_rows:
        h = parse_score(r.get("human_score"))
        m = parse_score(r.get("score_numeric"))
        if h is not None and m is not None:
            y_human.append(h)
            y_llm.append(m)

    agree = sum(1 for a, b in zip(y_human, y_llm) if a == b)
    agree_pct = round(agree / len(y_human) * 100, 2) if y_human else 0.0
    kappa = round(cohen_kappa(y_human, y_llm), 4)
    mf1 = round(macro_f1(y_human, y_llm), 4)

    # 3x3 confusion matrix (rows=human 2/1/0, cols=llm 2/1/0)
    cm = {str(h): {str(m): 0 for m in (2, 1, 0)} for h in (2, 1, 0)}
    for a, b in zip(y_human, y_llm):
        cm[str(a)][str(b)] += 1

    summary = {
        "stage1_batch1_human_seed": dist_summary(b1_scores),
        "stage2_batch2_validation": {
            "n_audited": len(y_human),
            "pre_correction_agreement_count": agree,
            "pre_correction_agreement_pct": agree_pct,
            "disagreement_corrected_count": len(y_human) - agree,
            "cohens_kappa": kappa,
            "macro_f1": mf1,
            "confusion_matrix_rows_human_cols_llm": cm,
            "post_correction_human_dist": dist_summary(y_human),
            "pre_correction_llm_dist": dist_summary(y_llm),
        },
    }

    combined = list(b1_scores) + list(y_human)
    if args.batch3 and Path(args.batch3).exists():
        b3_rows = load_csv(Path(args.batch3))
        b3_scores = [parse_score(r.get("score_numeric")) for r in b3_rows]
        b3_valid = [s for s in b3_scores if s is not None]
        summary["stage3_batch3_remaining_llm"] = dist_summary(b3_valid)
        summary["stage3_api_errors"] = len(b3_scores) - len(b3_valid)
        combined.extend(b3_valid)
        summary["full_graph_combined"] = dist_summary(combined)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved metrics summary -> {out_path}")


if __name__ == "__main__":
    main()
