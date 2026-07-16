# Prompt Customization Checklist

Use this checklist when adapting the four-step pipeline to a new domain.

## Step 1 Prompt

Replace:

- domain name,
- target phenomena,
- explicit keywords,
- inclusion criteria,
- exclusion criteria.

Keep:

- exact sentence preservation,
- citation marker cleanup,
- reference/table/figure exclusion,
- strict structured output.

## Step 2 Prompt

Define KG-worthiness for the target domain:

- causal relationships,
- quantitative findings,
- mechanisms,
- methods,
- material/process/property relations,
- standalone meaning.

Require refinement without changing scientific meaning.

## Step 3 Prompt

Define domain labels. Example pattern:

```text
Material, Process, Property, Parameter, Mechanism, Method, Application, Benefit
```

Define relationship types. Example pattern:

```text
INCREASES, DECREASES, AFFECTS, IMPROVES, REDUCES, CAUSES, PROMOTES, INHIBITS, USED_IN
```

Require:

- independent node `MERGE`;
- relationship `MERGE` after node declarations;
- double quotes for string properties;
- entity output as `{name, label}` objects.

## Step 4 Prompt

Define synonym rules:

- abbreviations,
- spelling variants,
- singular/plural,
- domain jargon,
- canonical capitalization.

Use global alignment after chunked entity resolution to avoid cross-chunk fragmentation.
