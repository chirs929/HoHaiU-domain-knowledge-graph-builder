# Four-Step Knowledge Graph Workflow

## Step 1: Extract Domain-Relevant Sentences

Input: PDF literature corpus.

Output: domain-relevant sentences, preferably `.docx` plus optional structured JSON.

Modify the prompt for:

- domain name,
- target concepts,
- inclusion criteria,
- exclusion criteria,
- sentence cleaning rules.

For provenance, Step 1 should record the PDF filename for each extracted sentence whenever possible.

Recommended structured item:

```json
{
  "sentence": "...",
  "source_pdf": "paper.pdf",
  "page": 3
}
```

## Step 2: Filter and Refine Sentences

Input: Step 1 sentences.

Output: filtered and refined sentences.

The prompt should combine:

- KG-worthiness judgment,
- domain relevance,
- standalone scientific meaning,
- grammatical/refinement cleanup.

Preserve scientific meaning, values, units, and technical terms. If provenance fields exist, carry them forward unchanged.

## Step 3: Generate Initial Cypher and Entities

Input: Step 2 refined sentences.

Output: initial Cypher, entity list, and complete JSON.

Prompt rules:

- Create nodes first using independent `MERGE` statements.
- Create relationships after nodes using assigned variables.
- Do not merge nodes and relationships in one statement.
- Use double quotes for Cypher string properties.
- Output entities as objects with `name` and `label`.
- Use domain-specific labels and relationship types.

## Step 4: Standardize Entities and Unify Cypher Names

Input: Step 3 complete JSON and extracted entities.

Output: final entity mapping, final Cypher, final graph JSON.

Recommended logic:

1. Collect unique entities with labels.
2. Resolve entity variants in chunks.
3. Run a second global alignment pass over canonical names.
4. Build a label-aware variant lookup.
5. Replace only `name` property literals in Cypher; preserve labels, variables, relationship types, and directions.

## Adapting to a New Domain

Keep the code shape and file flow stable. Change the prompts:

- Step 1: what counts as relevant literature evidence.
- Step 2: what counts as KG-worthy knowledge.
- Step 3: domain labels and relationship types.
- Step 4: synonym rules and canonical naming conventions.

When using the bundled generic scripts, make these changes in `domain_config.json` instead of editing Python scripts.
