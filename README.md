# Cement paste rheology · reproducibility materials

[中文说明](README.zh-CN.md)

This branch provides the model inputs, fixed train/test partitions, question set, structured graph for the retrieval experiment, final answers, independent AI ratings and analysis code. It supports reanalysis of the archived experiments. The complete construction graph, its matched expert calibration sheets and the original instrument curves are unavailable in this release.

## Quick start

Run from the root of this branch with Python 3.10 or later. The first two commands work offline with the standard library.

~~~sh
python analysis/reproduce.py
python analysis/graph.py
~~~

The first command checks file integrity and writes results/counts.csv and results/metrics.csv. The second creates a Skill-compatible graph with empty evidence strings for structural queries. For a new Python environment, install the optional packages before retraining and plotting.

~~~sh
python -m pip install -r requirements.txt
python analysis/refit.py
python analysis/plot.py
python domain-knowledge-graph-builder/scripts/query_entity_influences.py --json results/qa_graph.json --target "Plastic Viscosity" --output results/query.json --max-evidence 2
~~~

The local refit was tested with Python 3.13.10, NumPy 2.3.5, scikit-learn 1.8.0 and XGBoost 3.1.2. Plots show the archived observations and ratings. They use their own layout.

## What is included

| Location | Purpose |
| --- | --- |
| data/ml/ys.csv and pv.csv | Yield stress in Pa and plastic viscosity in Pa·s. Each target has 81 training rows and 27 test rows. |
| analysis/refit.py | Fits a training-only StandardScaler and a separate XGBRegressor per outcome using fixed parameters. |
| data/qa/questions.csv | 130 English questions with reference criteria, acceptable alternatives, critical errors and literature locators. Fields for adjudication must stay out of answer prompts. |
| data/qa/responses | 1,170 final answers with the two AI raters' categorical scores. |
| data/qa/corpus.csv | 70 bibliographic records, PDF identifiers, SHA-256 digests and end-of-body offsets. The comparison corpus combines 37 locally matched documents with 33 supplementary sources. |
| data/qa/graph.csv | 3,972 screened directed edges used for retrieval. Each has a document and page locator. |
| data/qa/locators.csv | Five evidence positions per answer. PDF evidence uses positions and fingerprints. Web records use public URLs with query strings removed and fingerprints. |
| data/qa/prompts.json | Graph selection, answer generation, search and assessment instructions. |
| domain-knowledge-graph-builder/ | Agent Skill, configuration template, four extraction steps, graph queries and optional provenance reports. |
| calibration/ | Disjoint sampling, in-context evaluator calibration and scoring summaries. See [protocol](PROTOCOL.md). |

## Experimental design and limits

**Modeling.** Inputs in order are elapsed time in minutes, nanosilica in grams, oyster powder in grams and water-to-binder ratio. The original SP column denotes OP. Total content was constant at 200 g and is omitted. Feature selection did not use the graph. Row numbers are local to each split and target. Do not join the two files by row. The splits differ by target and share nine test combinations. Each file contains 108 observations and 107 unique input combinations. At 55 min with 3 g NS and 60 g OP, w/b 0.45 appears twice and 0.35 is absent. Values are preserved as recorded. The training script reproduces the fitted configuration. The grid-search history is unavailable. Prediction error is prediction minus measurement. The metrics include both signed and absolute errors.

**Question answering.** D, G and Q indicate deepseek-flash, gpt-6-sol and Qwen/Qwen3.5-35B-A3B. Suffixes 1, 2 and 3 indicate Agent+RAG, passage-only RAG and Web-only. DeepSeek Flash and Qwen independently scored anonymized answers. Shared labels are counted directly. Disagreements remain a separate category with all 130 questions in the denominator. Answers with no linked evidence have their own category. Both judges also contributed answers, which can bias the results. This exploratory comparison reused development questions. No independent human adjudication is claimed.

**Graph scope.** The 3,972 edges support the question-answering comparison. Reproducing the full 10,706-relationship construction assessment requires the matching full graph, source texts, manual labels, second-stage corrections and final scores. Those materials cannot be inferred from the retrieval graph. No source PDFs, extracted article text collections, private reviewer files, credentials, run logs or execution checkpoints are distributed.

**External services.** Offline scripts do not call an API. The optional extraction and scoring scripts may send text to a configured provider and incur charges. Review the configuration and permissions for the input documents before opting in. Model versions and web search results can change. Exact regeneration of all responses is not guaranteed.
