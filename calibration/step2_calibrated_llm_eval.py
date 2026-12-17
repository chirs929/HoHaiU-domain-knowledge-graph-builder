r"""
Plan A - Step 2: Iterative Skill-Calibrated LLM Relation Evaluator
------------------------------------------------------------------
Supports two stages of in-context rubric & exemplar calibration (no fake weight fine-tuning):
  - Stage 1 (--stage 1): Reads human-annotated Batch 1 CSV, distills rubric rules + balanced
                         few-shot exemplars (scores 2/1/0), and evaluates Batch 2 (200 disjoint triples).
                         Outputs a CSV with blank `human_score` & `human_reason` columns for manual audit.
  - Stage 2 (--stage 2): Reads Batch 1 CSV + manually audited/corrected Batch 2 CSV, automatically
                         injects the human-corrected disagreement cases into the Skill prompt,
                         and evaluates Batch 3 (all remaining relationships) with multi-threading
                         and incremental JSONL checkpointing (safe to stop and resume anytime).

Usage (Stage 1 - evaluate Batch 2):
  python step2_calibrated_llm_eval.py --stage 1 ^
      --batch1 "data\batch1_manual_seed_200.csv" ^
      --input  "data\batch2_val_disjoint_200.csv" ^
      --output "data\batch2_stage1_assessment_report.csv" ^
      --workers 8

Usage (Stage 2 - evaluate Batch 3 remaining):
  python step2_calibrated_llm_eval.py --stage 2 ^
      --batch1 "data\batch1_manual_seed_200.csv" ^
      --batch2-audited "data\batch2_stage1_assessment_report.csv" ^
      --input  "data\batch3_remaining.csv" ^
      --output "data\batch3_final_calibrated_report.csv" ^
      --workers 10
"""

import argparse
import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai

SCORE_MAP_TO_LABEL = {2: "完全正确", 1: "部分正确", 0: "错误"}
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


def select_few_shot_exemplars(batch1_rows, max_per_class=(4, 6, 10)):
    """Select balanced, error-type-stratified human-annotated exemplars (Score 2, 1, 0) from Batch 1."""
    buckets = {2: [], 1: [], 0: []}
    for r in batch1_rows:
        sc = parse_score(r.get("human_score"))
        if sc in buckets:
            buckets[sc].append(r)

    chosen = []
    for sc, limit in zip((2, 1, 0), max_per_class):
        pool = buckets[sc]
        if sc == 2:
            chosen.extend((sc, r) for r in pool[:limit])
            continue
        # Round-robin across error types so every failure mode is represented
        by_type = {}
        for r in pool:
            et = str(r.get("human_error_type", "")).strip() or "general"
            by_type.setdefault(et, []).append(r)
        picked = []
        type_keys = list(by_type.keys())
        idx = 0
        while len(picked) < limit and any(by_type.values()):
            k = type_keys[idx % len(type_keys)]
            if by_type[k]:
                picked.append((sc, by_type[k].pop(0)))
            idx += 1
            if idx > limit * len(type_keys) + 20:
                break
        chosen.extend(picked)
    return chosen


def select_batch2_corrections(batch2_audited_rows, max_corrections=15):
    """Extract stratified cases where Stage-1 LLM disagreed with human audit in Batch 2."""
    by_pair = {}
    for r in batch2_audited_rows:
        h = parse_score(r.get("human_score"))
        m = parse_score(r.get("score_numeric"))
        if h is not None and m is not None and h != m:
            by_pair.setdefault((m, h), []).append((m, h, r))

    # Prioritize critical error transitions first: (2->0 missed errors), (0->2 false alarms), (1->0), (1->2), (0->1), (2->1)
    priority_pairs = [(2, 0), (0, 2), (1, 0), (1, 2), (0, 1), (2, 1)]
    chosen = []
    idx = 0
    while len(chosen) < max_corrections and any(by_pair.values()):
        pair = priority_pairs[idx % len(priority_pairs)]
        if by_pair.get(pair):
            chosen.append(by_pair[pair].pop(0))
        idx += 1
        if idx > max_corrections * len(priority_pairs) + 20:
            break
    return chosen


def build_base_system_prompt():
    """Uncalibrated Stage-0 baseline prompt (matching original score_relation_evaluation_with_llm.py)."""
    return (
        "You evaluate whether one extracted knowledge-graph relation is supported by its source sentence.\n"
        "Use exactly one of these three categories:\n"
        "1. 完全正确 (score_numeric=2): the extracted head entity, tail entity, relationship type, direction, and level of detail are fully supported by the source sentence.\n"
        "2. 部分正确 (score_numeric=1): the core information is supported, but the extraction is not fully precise.\n"
        "3. 错误 (score_numeric=0): the extraction contains information not supported by the source sentence.\n"
        'Return STRICT JSON only: {"llm_score": "完全正确|部分正确|错误", "score_numeric": 2, "error_type": "none|direction_inverted|entity_error|wrong_rel|unsupported|missing_condition", "reason": "one concise Chinese explanation"}'
    )


def build_system_prompt(batch1_exemplars, batch2_corrections=None):
    lines = [
        "You are a calibrated domain-expert evaluator for a cement-based materials rheology knowledge graph.",
        "Your task is to judge whether an extracted triple (head_entity, relationship, tail_entity) is faithfully supported by its verbatim source sentence.",
        "",
        "### Three-Tier Evaluation Rubric",
        "- Score 2 (完全正确): Head entity, tail entity, relationship type, causal/logical direction, and core scope are all explicitly supported by the source sentence without fabrication.",
        "- Score 1 (部分正确): The core association is supported by the sentence, but with minor imprecision—e.g., relationship wording is too broad/generic (such as DEFINES for 'measures/contains/evaluates' or USED_IN for a material property), minor granularity mismatch, cross-sentence pronoun inference, or omission of an important boundary/co-blending/non-monotonic condition (dosage, time, shear rate, co-additive). No fabricated facts or reversed direction.",
        "- Score 0 (错误): Unsupported or contradictory extraction—including reversed causal direction (e.g., sentence says 'A increases with increasing B' meaning B->INCREASES->A, but triple extracted A->INCREASES->B), opposite physical sign (e.g., 'resist sagging' extracted as INCREASES Sagging), direct negation ('did not influence' extracted as AFFECTS), numeric value extracted as an entity node (e.g., '0.8505'), self-referential tautology, abbreviation mis-disambiguation unsupported by the sentence (e.g., '15% SP' expanded to Superplasticizer), fabricated causal link from mere co-occurrence/comparison, or hallucinated content.",
        "",
        "### Strict Judgment Rules",
        "1. Rely ONLY on the provided source sentence, never external background knowledge.",
        "2. Check causal/monotonic DIRECTION carefully: 'X increases/decreases with increasing Y' means Y affects X (head=Y, tail=X), NOT X affects Y. If inverted -> Score 0.",
        "3. Check SIGN and NEGATION carefully: 'did not influence', 'resist', 'decrease X leads to Y', 'when gap is too small' -> verify whether the predicate matches the true sign. If reversed or contradicted -> Score 0.",
        "4. Standalone numeric values (e.g., '0.8505') or ungrounded abbreviation expansions not present in the sentence -> Score 0.",
        "5. Schema-constrained generic relations (e.g., DEFINES for 'measures/contains', USED_IN for 'property of material', missing dosage/co-additive condition) where core association holds -> Score 1.",
        "6. Reasonable domain abbreviations explicitly supported by the sentence (e.g., NS <-> nano-silica, OP <-> oyster powder) should NOT be penalized.",
        "",
        "### Stage-1 Human-Annotated Calibration Exemplars (from Batch 1)",
    ]

    for idx, (sc, r) in enumerate(batch1_exemplars, 1):
        reason = str(r.get("human_reason", "")).strip() or f"Expert verified as {SCORE_MAP_TO_LABEL[sc]}."
        err_tag = str(r.get("human_error_type", "")).strip()
        tag_str = f" [{err_tag}]" if err_tag else ""
        lines.append(
            f"[Ex {idx}] Triple: ({r['head_entity']}) -[{r['relationship']}]-> ({r['tail_entity']})\n"
            f"  Sentence: {r['evidence_sentence']}\n"
            f"  Expert Score: {sc} ({SCORE_MAP_TO_LABEL[sc]}){tag_str} | Reason: {reason}"
        )

    if batch2_corrections:
        lines.append("")
        lines.append("### Stage-2 Refined Boundary Rules (Distilled from Batch-2 Human Error Correction)")
        lines.append("- Do NOT falsely mark logically equivalent inverse phrasing as direction_inverted: e.g., 'a decrease in w/b increases yield stress' IS equivalent to (w/b)-[:DECREASES]->(yield stress) -> Score 2; 'higher slump leads to smaller voids' IS (slump)-[:DECREASES]->(void) -> Score 2.")
        lines.append("- Legitimate Material/Model -[:USED_IN]-> System and Material -[:HAS_PARAMETER]-> Property/Dosage triples supported by the sentence are Score 2 (only penalize reversed ownership like Property -[:USED_IN]-> Material or standalone numeric values).")
        lines.append("- Still strictly mark Score 0 when 'X decreases with time' is inverted to (X)-[:DECREASES]->(Time), when 'reduces Y' is mis-extracted as CAUSES Y, or when 'reduction in X promotes Y' is mis-extracted as (X)-[:PROMOTES]->(Y).")
        lines.append("")
        lines.append("### Stage-2 Human-Corrected Boundary Cases (Mistakes made by Stage-1 Evaluator on Batch 2 — DO NOT REPEAT)")
        for idx, (m_sc, h_sc, r) in enumerate(batch2_corrections, 1):
            reason = str(r.get("human_reason", "")).strip() or "Corrected by domain expert during Stage-2 audit."
            lines.append(
                f"[Corr {idx}] Triple: ({r['head_entity']}) -[{r['relationship']}]-> ({r['tail_entity']})\n"
                f"  Sentence: {r['evidence_sentence']}\n"
                f"  Stage-1 Wrong Score: {m_sc} -> Expert Corrected Score: {h_sc} ({SCORE_MAP_TO_LABEL[h_sc]}) | Reason: {reason}"
            )

    lines.append("")
    lines.append(
        'Return STRICT JSON only: {"llm_score": "完全正确|部分正确|错误", "score_numeric": 2, "error_type": "none|direction_inverted|entity_error|wrong_rel|unsupported|missing_condition", "reason": "one concise Chinese explanation"}'
    )
    return "\n".join(lines)


def build_user_prompt(row):
    return (
        f"Extracted triple:\n"
        f"  head_entity: {row['head_entity']}\n"
        f"  relationship: {row['relationship']}\n"
        f"  tail_entity: {row['tail_entity']}\n\n"
        f"Source sentence:\n"
        f"  {row['evidence_sentence']}\n\n"
        f"Evaluate strictly according to the rubric and calibration exemplars. Return JSON only."
    )


def parse_json_response(text: str):
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def score_single_row(client, model, system_prompt, row):
    user_prompt = build_user_prompt(row)
    for attempt in range(1, 5):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=300,
            )
            parsed = parse_json_response(resp.choices[0].message.content)
            num = parse_score(parsed.get("score_numeric"))
            if num is None:
                num = parse_score(parsed.get("llm_score"))
            if num is None:
                raise ValueError(f"Invalid score in response: {parsed}")
            return {
                **row,
                "llm_score": SCORE_MAP_TO_LABEL[num],
                "score_numeric": num,
                "llm_error_type": str(parsed.get("error_type", "")).strip(),
                "llm_reason": str(parsed.get("reason", "")).strip(),
            }
        except Exception as exc:
            if attempt == 4:
                return {
                    **row,
                    "llm_score": "ERROR",
                    "score_numeric": "",
                    "llm_error_type": "api_error",
                    "llm_reason": f"Failed after 4 attempts: {exc}",
                }
            time.sleep(3 * attempt)


def main():
    parser = argparse.ArgumentParser(description="Iterative Skill-calibrated LLM evaluator for KG triples.")
    parser.add_argument("--stage", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--batch1", help="Human-annotated Batch 1 CSV (required for stage 1 and 2)")
    parser.add_argument("--batch2-audited", help="Required for --stage 2: Human-audited Batch 2 CSV")
    parser.add_argument("--input", required=True, help="Input CSV to score (Batch 2 for stage 0/1, Batch 3 for stage 2)")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key. Set environment variable {args.api_key_env}.")

    if args.stage == 0:
        system_prompt = build_base_system_prompt()
        print("Stage 0: Using uncalibrated base LLM evaluator prompt.")
    else:
        if not args.batch1:
            raise SystemExit("--stage 1 and 2 require --batch1.")
        batch1_rows = load_csv(Path(args.batch1))
        b1_labeled = [r for r in batch1_rows if parse_score(r.get("human_score")) is not None]
        if len(b1_labeled) < 10:
            raise SystemExit(
                f"Batch 1 only has {len(b1_labeled)} human_score entries. Please finish annotating Batch 1 first!"
            )
        b1_exemplars = select_few_shot_exemplars(b1_labeled)
        print(f"Loaded {len(b1_labeled)} annotated Batch 1 rows -> selected {len(b1_exemplars)} stratified calibration exemplars.")

        b2_corrections = None
        if args.stage == 2:
            if not args.batch2_audited:
                raise SystemExit("--stage 2 requires --batch2-audited.")
            b2_rows = load_csv(Path(args.batch2_audited))
            b2_corrections = select_batch2_corrections(b2_rows)
            print(f"Loaded Batch 2 audit -> extracted {len(b2_corrections)} human-corrected error cases for Stage-2 calibration.")

        system_prompt = build_system_prompt(b1_exemplars, b2_corrections)

    # Save exact calibration prompt for reproducibility / Supplementary Material
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    input_rows = load_csv(Path(args.input))

    # Incremental JSONL checkpoint so large Stage-2 runs (10,300+ rows) can resume seamlessly
    ckpt_path = out_path.with_suffix(".checkpoint.jsonl")
    done_map = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("score_numeric") in (0, 1, 2):
                done_map[obj["sample_id"]] = obj
        print(f"Resuming from checkpoint: {len(done_map)}/{len(input_rows)} already scored.")

    todo_rows = [r for r in input_rows if r["sample_id"] not in done_map]
    client = openai.OpenAI(api_key=api_key, base_url=args.base_url)
    write_lock = threading.Lock()
    t0 = time.time()

    with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(score_single_row, client, args.model, system_prompt, row): row["sample_id"]
                for row in todo_rows
            }
            completed = len(done_map)
            for fut in as_completed(futures):
                res = fut.result()
                done_map[res["sample_id"]] = res
                with write_lock:
                    ckpt_file.write(json.dumps(res, ensure_ascii=False) + "\n")
                    ckpt_file.flush()
                completed += 1
                if completed % 25 == 0 or completed == len(input_rows):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = (completed - (len(input_rows) - len(todo_rows))) / elapsed
                    print(f"[Stage {args.stage}] Progress: {completed}/{len(input_rows)} ({completed/len(input_rows)*100:.1f}%) | ~{rate:.1f} rows/s")

    # Preserve original row order
    final_rows = [done_map[r["sample_id"]] for r in input_rows]

    fieldnames = [
        "sample_id",
        "global_id",
        "source_pdf",
        "page",
        "head_entity",
        "relationship",
        "tail_entity",
        "evidence_sentence",
        "llm_score",
        "score_numeric",
        "llm_error_type",
        "llm_reason",
    ]
    if args.stage == 1:
        # Add empty columns so human expert can audit & correct Batch 2 directly in Excel
        fieldnames += ["human_score", "human_error_type", "human_reason"]
        for r in final_rows:
            r.setdefault("human_score", "")
            r.setdefault("human_error_type", "")
            r.setdefault("human_reason", "")

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(final_rows)

    print(f"Done! Saved {len(final_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
