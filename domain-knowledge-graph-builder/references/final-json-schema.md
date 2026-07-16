# Final JSON Schema

The preferred final JSON is a list of records. Each record represents one source sentence and the graph fragment extracted from it.

```json
[
  {
    "sentence": "Evidence sentence.",
    "cypher": "MERGE (a:Label {name: \"A\"})\nMERGE (b:Label {name: \"B\"})\nMERGE (a)-[:AFFECTS]->(b)",
    "entities": [
      {"name": "A", "label": "Label"},
      {"name": "B", "label": "Label"}
    ],
    "source_pdf": "optional paper filename",
    "page": 1
  }
]
```

## Required Fields

- `sentence`: evidence sentence used to generate the graph fragment.
- `cypher`: Neo4j Cypher code containing node and relationship `MERGE` statements.
- `entities`: extracted entities. Prefer object format with `name` and `label`.

## Optional Provenance Fields

Use any of these when available:

- `source_pdf`
- `source_file`
- `paper_title`
- `doi`
- `page`
- `chunk_id`
- `source_text`

## Query Semantics

For a target entity:

- incoming relationship: `X -[:REL]-> target`, interpreted as "X affects/relates to target" depending on `REL`;
- outgoing relationship: `target -[:REL]-> Y`, interpreted as "target affects/relates to Y".

Always include the evidence sentence in user-facing answers. Include source paper only if available or recovered by PDF search.
