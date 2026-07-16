---
name: domain-knowledge-graph-builder
description: Build, adapt, and inspect literature-derived knowledge graphs from PDF papers using a four-step LLM pipeline. Use when the user wants to customize prompts for a new domain, run Step A1-A4 style notebooks/scripts to generate Neo4j Cypher and final graph JSON, query an existing final JSON for what entities influence a target entity and how, or trace entity relationships back to source sentences and papers.
---

# Domain Knowledge Graph Builder

Use this skill to support three workflows:

1. Build a domain knowledge graph from PDF literature by adapting prompts in a four-step pipeline.
2. Query a final graph JSON for entities that influence a target entity, including relationship direction and sentence evidence.
3. Trace evidence sentences back to source papers when provenance fields exist, or by searching a supplied PDF folder.

## Core Workflow

For graph construction, use either the bundled generic pipeline scripts or the user's existing four notebook/script stages.

Bundled generic pipeline:

```powershell
python scripts/pipeline/run_pipeline.py --pdf-dir "C:\path\papers" --config "C:\path\domain_config.json" --out-dir "C:\path\kg_output"
```

Start from [assets/domain_config_template.json](assets/domain_config_template.json). Copy it to the user's project folder and edit domain-specific fields before running.

The pipeline produces:

```text
step1_relevant_sentences.json
step2_filtered_refined_sentences.json
step3_initial_cypher_entities.json
step4_entity_mapping.json
step4_Final_Cypher_Entities.json
step4_Final_Cypher_Code.cypher
```

Existing notebook stages:

1. `A.1 extract_relevant_sentences`: PDF text extraction and domain-relevant sentence extraction.
2. `A.2 filter_and_refine_sentences`: sentence filtering and refinement for graph construction.
3. `A.3 initial_cypher_and_entities`: initial Cypher generation and entity extraction.
4. `A.4 entity_standardization_and_cypher_unification`: entity standardization and Cypher name unification.

When adapting to a new domain, preserve the pipeline and file flow. Modify only the domain-specific prompt sections unless the user asks for structural code changes.

Read [references/four-step-workflow.md](references/four-step-workflow.md) when modifying the pipeline or prompts. Read [references/final-json-schema.md](references/final-json-schema.md) when inspecting final JSON structure. Read [references/prompt-customization.md](references/prompt-customization.md) when adapting the skill to a new domain.

## Construction Guidance

- Keep input and output formats close to the existing notebooks when the user is iterating on their established workflow.
- Require source provenance for future runs if the user needs paper-level traceability. Carry `source_pdf`, `paper_title`, or equivalent fields from Step 1 through Step 4.
- Do not embed API keys in notebooks or scripts. Use environment variables such as `DEEPSEEK_API_KEY`.
- In Cypher generation, require independent `MERGE` statements for nodes first, then relationships between assigned variables.
- Require double quotes for Cypher string properties.
- Prefer entity outputs shaped as `{ "name": "...", "label": "..." }`, not flat strings.

## Domain Config

The domain config is a JSON file that externalizes what changes between research domains:

- `domain_name`: the research area.
- `graph_goal`: what the knowledge graph should capture.
- `step1`: extraction targets, keywords, inclusion and exclusion criteria.
- `step2`: KG-worthiness criteria and refinement rules.
- `step3`: entity labels and relationship types.
- `step4`: canonical naming and synonym rules.
- `model`: model name, API base URL, and environment variable used for the API key.

Use the config instead of editing script logic whenever possible.

## Query Existing Graph JSON

Use `scripts/query_entity_influences.py` to answer questions like:

```powershell
python scripts/query_entity_influences.py --json "C:\path\step4_Final_Cypher_Entities.json" --target "Yield Stress"
```

This script parses `cypher`, `entities`, and `sentence` fields and reports incoming and outgoing relationships involving the target. Incoming relationships answer "what affects this entity"; outgoing relationships answer "what this entity affects".

If the user asks for a detailed explanation, use the script output as evidence, then explain each relationship using the source sentence. Do not invent paper titles when the JSON lacks provenance.

## Query With Original PDF Evidence

When the user wants to know which paper supports a relationship, prefer `scripts/query_entity_with_pdf_evidence.py` if original PDFs are available:

```powershell
python scripts/query_entity_with_pdf_evidence.py --json "C:\path\step4_Final_Cypher_Entities.json" --target "Yield Stress" --pdf-dir "C:\path\papers" --incoming-only --output "C:\path\yield_stress_pdf_evidence.json"
```

This script:

1. queries the final graph JSON for relationships involving the target entity;
2. converts PDFs to text with `pdfplumber`;
3. matches each evidence sentence against the PDF text;
4. stores candidate source PDF, page, score, and excerpt.

If the user explicitly wants large-model verification or detailed interpretation from PDF excerpts, add `--use-llm`. This requires `DEEPSEEK_API_KEY` or `OPENAI_API_KEY`:

```powershell
python scripts/query_entity_with_pdf_evidence.py --json "C:\path\step4_Final_Cypher_Entities.json" --target "Yield Stress" --pdf-dir "C:\path\papers" --incoming-only --use-llm --max-llm-items 20 --output "C:\path\yield_stress_pdf_evidence.json"
```

Use `--use-llm` selectively because it sends PDF excerpts and evidence sentences to the model and costs more time/tokens.

## Trace Source Papers

If final JSON already contains `source_pdf`, `source_file`, `paper_title`, `doi`, or similar fields, cite those fields directly.

If final JSON lacks provenance but the user supplies the original PDF folder, use `scripts/enrich_provenance_from_pdfs.py`:

```powershell
python scripts/enrich_provenance_from_pdfs.py --json "C:\path\step4_Final_Cypher_Entities.json" --pdf-dir "C:\path\papers" --output "C:\path\step4_Final_Cypher_Entities_with_sources.json"
```

This attempts to match each evidence sentence back to PDF text. Treat fuzzy matches as provisional and say so.

## Manual Hallucination Risk Assessment

Use the source-tracing workflow to support manual evaluation of hallucination risk in the relationship extraction stage. This assessment focuses on generated entity-relation pairs because this stage is the most likely point for unsupported or fabricated information to enter the graph.

Recommended procedure:

1. Randomly sample 200 generated entity-relation pairs from the final graph JSON or Cypher output.
2. For each pair, trace the evidence sentence back to the original source text using provenance fields or PDF sentence matching.
3. Compare the generated Cypher relationship with the original source text, including entity names, relationship direction, relationship type, and level of detail.
4. Assign each pair to one of three predefined categories:
   - `Fully correct`: extracted entities, relationship, and detail level are fully consistent with the source text.
   - `Partially correct`: the core information is correct, but the extraction lacks full precision; no fabricated content is present.
   - `Incorrect`: the extraction contains information not supported by the source text, including fabricated entities, relationships, direction, or details.
5. Report the counts and percentages for each category, and explicitly state the severe hallucination rate as the proportion of `Incorrect` samples.


Script workflow:

```powershell
python scripts/sample_relations_for_evaluation.py --json "C:\path\step4_Final_Cypher_Entities.json" --output "C:\path\manual_eval_sample.csv" --sample-size 200 --seed 20260714
python scripts/score_relation_evaluation_with_llm.py --input "C:\path\manual_eval_sample.csv" --output "C:\path\manual_eval_sample_llm_scored.csv"
```

The sampling script outputs these columns only:

```text
sample_id, source_pdf, page, head_entity, relationship, tail_entity, evidence_sentence
```

The LLM scoring script appends:

```text
llm_score, score_numeric, llm_reason
```

Scores use `完全正确 = 2`, `部分正确 = 1`, and `错误 = 0`. The scoring script reads the API key from `DEEPSEEK_API_KEY` by default and uses the OpenAI-compatible DeepSeek endpoint.
Reporting template:

```text
This study focused on the knowledge relationship extraction stage, because it is the workflow stage most prone to unsupported or fabricated information. A random sample of {sample_size} entity-relation pairs was manually verified by comparing the generated Cypher code with the original source text. Each pair was classified into one of three predefined categories: fully correct, partially correct, or incorrect. The results showed that {fully_correct_count} pairs ({fully_correct_percent}%) were fully correct, {partially_correct_count} pairs ({partially_correct_percent}%) were partially correct, and {incorrect_count} pairs ({incorrect_percent}%) were incorrect. Severe hallucinations, defined as fabricated information unsupported by the source text, occurred in {severe_hallucination_rate}% of the validation sample.
```

Do not reuse fixed numbers such as 170 fully correct, 28 partially correct, and 2 incorrect unless those are the actual results of the current manual validation sample. Treat those values only as an example from a specific validation run.

When presenting this assessment, make clear that it is a manual validation procedure supported by source tracing, not an automatic proof of correctness. If PDF matching is fuzzy or no exact source sentence is found, mark the evidence as provisional and exclude or separately flag the pair during manual scoring.

## Expected Final JSON

The final graph JSON should be a list of records shaped like:

```json
{
  "sentence": "Original or refined evidence sentence.",
  "cypher": "MERGE ...",
  "entities": [
    {"name": "Yield Stress", "label": "RheologicalProperty"}
  ],
  "source_pdf": "optional.pdf"
}
```

If fields differ, inspect a few records and adapt parsing or explanation accordingly.

