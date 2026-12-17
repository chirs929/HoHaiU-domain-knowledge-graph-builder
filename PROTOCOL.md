# Procedures and data dictionary

## Bingham fit

Supply a numeric UTF-8 CSV with one row per measurement. Use the following header.

~~~text
time_min,ns_g,op_g,wb,elapsed_s,shear_rate_s_inv,shear_stress_Pa
~~~

Use one specimen per combination. time_min is the ramp start at 4, 21, 38 or 55 minutes. elapsed_s is measured from the same time origin. The descending window starts after 60 s and ends at 120 s from the ramp start. Only measured rates from 20 to 80 per second inclusive enter ordinary least squares. The intercept gives yield stress and the slope gives plastic viscosity. The tool uses the supplied measurements only. It does not fill missing branches.

~~~sh
python analysis/fit_bingham.py local/descending.csv
~~~

## Retrieval and evidence

Obtain the corresponding papers using data/qa/corpus.csv and check file hashes. Supply local/pages.json as a JSON object mapping each PDF identifier to an ordered array of page text strings. The first string represents page 1. PDF layout or extractor changes may alter offsets. Retain page breaks. The reference_page column is one-based. The offset cuts the last included page before text normalization.

~~~sh
python analysis/retrieve.py
~~~

The script normalizes page text, checks the recorded graph evidence locations and rebuilds TF–IDF passage rankings, node candidates and one example graph search. It uses unigram and bigram features, sublinear term frequency and up to five distinct pages. The original extraction produced 26,760 candidate passages. For each PDF locator, start and length refer to the lowercased alphanumeric text after NFKC normalization, with all characters outside a–z and 0–9 removed. Offsets start at zero. The fingerprint is the first 16 hexadecimal characters of SHA-256 of the normalized passage. Full article texts and extra scope descriptions are omitted, so node rankings may differ.

For Agent+RAG, select graph nodes, inspect direct and two-hop paths, optionally refine once, and retain up to three graph evidence sentences in selection order. Preserve a chosen two-hop path. Fill the remaining positions to five with nonduplicate ranked passages. See combine() in analysis/retrieve.py. Web-only uses one search per question and search summaries. For new model runs use question text only plus the corresponding evidence and the relevant prompt in data/qa/prompts.json. The archived evidence positions and responses allow analysis without re-running paid providers. Search summaries cannot be reconstructed from sanitized URLs alone. No browser bridges or live API orchestration for the nine groups are included.

## Graph construction and evaluation

These optional commands start a fresh study. PDF extraction and automated scoring call external services. Use authorized documents only. The template reads DEEPSEEK_API_KEY from the environment. Review the model and endpoint in the template and the separate evaluator options first. Calibration uses in-context examples. Keep all generated files local.

~~~sh
python domain-knowledge-graph-builder/scripts/pipeline/run_pipeline.py --pdf-dir local/pdfs --config domain-knowledge-graph-builder/assets/domain_config_template.json --out-dir local/kg
python calibration/step1_split_batches.py --json local/kg/step4_Final_Cypher_Entities.json --out-dir local/batches --seed 20260714
~~~

Sampling operates on parseable directed relationships in input order. Confirm the total before using any denominator. Review the first 200 relationships against the source sentences and fill human_score, human_error_type and human_reason. Score 2 for faithful entities, relation, direction and qualifiers. Score 1 for a supported central relation with an imprecise or omitted qualifier such as dosage or time. Score 0 for unsupported relations, wrong entities or reversed direction. Use the cited evidence, not an assumed typical material response.

~~~sh
python calibration/step2_calibrated_llm_eval.py --stage 1 --batch1 local/batches/batch1_manual_seed_200.csv --input local/batches/batch2_val_disjoint_200.csv --output local/batches/audit.csv
~~~

Have domain experts review the second 200 disjoint examples, complete all manual columns in audit.csv and retain the original model scores. Check that all rows have valid labels before recalibration. Run the following on the remainder only after that review.

~~~sh
python calibration/step2_calibrated_llm_eval.py --stage 2 --batch1 local/batches/batch1_manual_seed_200.csv --batch2-audited local/batches/audit.csv --input local/batches/batch3_remaining.csv --output local/batches/final.csv
python calibration/step3_compute_metrics.py --batch1 local/batches/batch1_manual_seed_200.csv --batch2-audited local/batches/audit.csv --batch3 local/batches/final.csv --out-json results/assessment.json
~~~

For the full graph use the two reviewed sets and final scores for the remainder. Check missing values and failed calls before calculating proportions. Retention is the fraction scored 1 or 2. Only score 2 counts as fully correct. Quality and evidence ratings in the QA experiment use separate criteria in prompts.json.
