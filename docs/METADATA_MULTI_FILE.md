# Metadata-guided selected-source answers

## Using the interface

1. Upload the sources and tick **Use in chat** for the files available to the question. Clicking a source card still sets the active file. “This file” means that active source.
2. Open **Manage Metadata** beside **Add Metadata Layer**. Define the description, what one row represents, column meanings, aliases, units, missing markers, identifier/target roles, and outcome-code meanings.
3. Add a relationship, choose physical keys and cardinality, and explicitly confirm it. Saving checks the actual records. Duplicate keys on a declared unique side prevent confirmation. File changes require reconfirmation.
4. Ask a question naming the files, or say “both files” when exactly two are selected. Expand **Sources used** and **How this answer was grounded** to inspect definitions, counting grain, keys, and unmatched records.

Existing Markdown/text metadata uploads remain available. They are cited documentation, never executable instructions or a source of calculated numeric values.

## API

`GET /api/dataset-metadata?file=filename.csv` returns the verified schema, source checksum, metadata revision, definitions, stale flags and associated text layers.

`PUT /api/dataset-metadata` accepts:

```json
{
  "filename": "encounters.csv",
  "revision": 0,
  "source_checksum": "checksum returned by GET",
  "metadata": {
    "description": "Hospital encounters",
    "grain": "encounter",
    "columns": {
      "patient_id": {"role": "identifier"},
      "stay": {"aliases": ["length of stay"], "unit": "days"},
      "readmitted": {
        "role": "target",
        "missing_values": ["?"],
        "outcome_codes": {"EARLY": "return within 30 days", "N": "no return"}
      }
    },
    "relationships": [{
      "target_file": "patients.csv",
      "source_key": "patient_id",
      "target_key": "patient_id",
      "cardinality": "many_to_one",
      "confirmed": true
    }]
  }
}
```

Stale revisions/checksums return 409; invalid definitions, columns, types or relationships return 400. Writes are atomic. Definitions live in `backend/data/pipeline/metadata/source_definitions.json`.

JSON and streaming query APIs retain existing fields/events and accept `session_id`, `active_file`, `uploaded_files`, and `metadata_filter`. Responses add optional `provenance`; streaming adds a `provenance` event. The filter is a retrieval metadata filter, not an implicit SQL row predicate.

## Execution rules and limits

- Only selected sources enter the source plan. Explicit names narrow the selection; an unselected filename produces clarification. Entity discovery is scoped to those sources.
- Verified physical columns/types remain authoritative. Structured aliases and outcome codes guide the model's SQL; DuckDB computes all numeric answers. Separate comparisons need no join relationship.
- Server aliases and AST validation restrict SQL to selected tables and confirmed equality keys. No external tables, self joins, arbitrary subqueries, cross joins, or many-to-many joins.
- The many side must be aggregated before a one-to-many combination. When a many-to-one question requests the parent grain, the child also requires preaggregation. Unmatched/missing-key counts in provenance describe the **full files before question filters**, not an inferred filtered-cohort exclusion count.
- Keys are matched exactly. Leading zeros are preserved. No fuzzy matching, unit conversion, or arbitrary temporal joins.
- Structured JSON notes can be linked through confirmed entity keys. Repeated records require a confirmed `latest` timestamp rule or clarification. Table queries must pin the same exact entity. Unstructured indexed text/PDF evidence can support dataset-level synthesis; individual-record association requires verifiable identifiers and otherwise clarifies.
- Unindexed documents produce a visibly partial answer. Selected JSON records can be read directly with record-pointer citations.
- Confirmed identifier/target roles enrich feature selection. Custom outcome codes support observed cohort calculations; no new clinical model or individual probability has been introduced.
- Repairs are bounded. A malformed plan can receive one format repair; child metrics and outer SQL can be planned separately, and a final grouping can receive one SQL repair. Every repaired query passes the same source, key, unit and grain checks. Relationship, metric ambiguity, unit incompatibility, and source-scope errors remain clarification conditions.
- For a clearly named numeric average, the plan must average the requested confirmed column. A substitute outcome calculation is rejected and can receive one SQL repair. Metadata defines meanings without changing the requested metric.

## Validation artifacts

- `evaluation_40_frozen.json`: 20 metadata and 20 multi-file acceptance cases frozen before implementation; unchanged SHA-256 `0bc6ecd838a278d7cd351969a5062189dfa578d1aab59cc1ef0cfcc79458a8b3`.
- `tests/test_metadata_multifile.py`: those cases retained as deterministic regression tests, plus additional API, unit, entity, identifier and model-format guards. Model replies are controlled in these tests; they are not real-model accuracy measurements.
- `live/`: real local HTTP acceptance results, including model questions and direct API checks. Failed development attempts are retained separately.
- `FRESH_QUESTIONS.json`: fresh questions reserved for a separate post-fix measurement.
- Existing 60-case regression: 57 passed; all previous 57 passes preserved. Known LG-042, LG-057 and LG-058 failures remain tracked separately. Concurrent development checks affected latency, so timing is not a performance comparison.

