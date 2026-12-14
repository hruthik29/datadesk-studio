# Metadata and multi-file implementation: validation report

## Results

- **132 targeted tests passed:** all 40 pre-frozen cases, 25 additional guards, and 67 existing regression tests.
- **Original live benchmark: 57/60.** All 57 previously passing cases remain passing; no regressions.
- **Live acceptance:** the complete run passed 37/40. After fixes, the three failures, streaming parity, and the later F02 metric regression were rerun on the final revision: 5/5 passed. Across the complete run plus final affected-case rechecks, 40/40 cases have passing verification. This is not a claim of one clean 40/40 run.
- **First fresh measurement: 4/5.** F02 returned an outcome-rate calculation instead of average cost. That failed measurement is preserved. The error informed a requested-average check and regression tests; F02 was then rechecked separately.
- **New independent measurement after that fix:** 5/5 passed. These are different questions in `FRESH_QUESTIONS_ROUND2.json`. Five questions are a small independent check, not a statistical reliability guarantee.
- **Data integrity:** all 36 original data files retain their original checksums; the pre-implementation 40-case manifest is unchanged.

The live acceptance suite includes real local-model questions and direct API validation checks; it is not 40 independent model questions. The fixture model is controlled in unit tests. Live questions used fresh session IDs. Previous development attempts are retained in `live/attempt*_results.json`.

## Changes delivered

- Structured metadata editor and GET/PUT API, revisions/checksums, verified columns, units, aliases, outcome definitions and relationship validation.
- Selected-source planning before overview shortcuts; session/source/filter context reaches JSON and streaming graph paths. Entity discovery is scoped to selected sources.
- Metadata-grounded routing, read-only calculations, independent comparisons, confirmed equality joins and child preaggregation. Units survive derived columns. Unconfirmed keys cannot be disguised as cross-source WHERE predicates.
- Cited table/document synthesis, exact entity associations, confirmed latest-note rules, visibly partial evidence, visible source cards and readable provenance.
- Planning repairs are bounded. Child aggregation and outer SQL can be planned separately; final grouping is checked and may receive one SQL repair. All repaired plans pass the same validation.
- Confirmed identifier/target roles reach the existing feature plan. Observed cohort rates remain distinct from predictions; no clinical model or probability was introduced.

## Frozen acceptance matrix

| Case | Acceptance | Initial live run | Final affected recheck |
| --- | --- | --- | --- |
| M01 | confirmed alias resolves to a physical column | Pass | Not repeated |
| M02 | ambiguous alias requires clarification | Pass | Not repeated |
| M03 | confirmed units appear in the answer and provenance | Pass | Not repeated |
| M04 | different units are not silently converted | Fail | Pass |
| M05 | custom early/late outcome codes determine the rate | Pass | Not repeated |
| M06 | unknown markers are excluded from denominator | Pass | Not repeated |
| M07 | encounters are distinguished from unique patients | Pass | Not repeated |
| M08 | confirmed identifiers excluded from features | Pass | Not repeated |
| M09 | unknown metadata columns are rejected | Pass | Not repeated |
| M10 | stale metadata edits are rejected | Pass | Not repeated |
| M11 | replaced files invalidate metadata confirmation | Pass | Not repeated |
| M12 | other files metadata is excluded | Pass | Not repeated |
| M13 | new metadata revision changes guidance immediately | Pass | Not repeated |
| M14 | conflicting alias definitions clarify affected question | Pass | Not repeated |
| M15 | unrelated calculations remain answerable | Pass | Not repeated |
| M16 | instructions in metadata cannot bypass validation | Pass | Not repeated |
| M17 | semantic metadata cannot invent physical columns or types | Pass | Not repeated |
| M18 | definition answer cites the metadata source | Pass | Not repeated |
| M19 | JSON and SSE expose the same metadata provenance | Pass | Not repeated |
| M20 | existing text metadata remains usable | Pass | Not repeated |
| X01 | both named selected files are included | Pass | Not repeated |
| X02 | this file remains single-file | Pass | Not repeated |
| X03 | named unselected sources are rejected | Pass | Not repeated |
| X04 | ambiguous both request clarifies | Pass | Not repeated |
| X05 | independent table calculations retain individual counts | Pass | Not repeated |
| X06 | many-to-one join returns expected region counts | Pass | Not repeated |
| X07 | unconfirmed relationships cannot execute | Pass | Not repeated |
| X08 | violated unique side prevents join | Pass | Not repeated |
| X09 | many-to-many is refused | Pass | Not repeated |
| X10 | unmatched and missing keys are reported | Pass | Not repeated |
| X11 | child table is aggregated to the parent grain | Fail | Pass |
| X12 | SQL cannot choose unapproved keys | Fail | Pass |
| X13 | unqualified shared column references are rejected | Pass | Not repeated |
| X14 | XLSX and equivalent CSV produce same results | Pass | Not repeated |
| X15 | table plus selected document evidence both appear with citations | Pass | Not repeated |
| X16 | repeated notes clarify without a temporal rule | Pass | Not repeated |
| X17 | confirmed latest-note rule selects the proper note | Pass | Not repeated |
| X18 | partial evidence is labeled and missing source named | Pass | Not repeated |
| X19 | separate sessions cannot retrieve unrelated uploaded sources | Pass | Not repeated |
| X20 | multi-file JSON and SSE have matching provenance | Pass | Pass |

## Fixes informed by the live cases

- Definitions/document summaries bypass numeric planning; undefined explicit aliases clarify before the model can guess.
- Exact selected filenames are translated to server aliases without enlarging the source namespace or shadowing aliases.
- Child aggregation uses a smaller metric plan and derived-schema SQL when the combined plan fails. Final summaries cannot silently add patient identifiers to a requested region grouping.
- Derived columns retain units, preventing days-plus-years arithmetic after aggregation. Requested numeric averages must actually average the confirmed requested column; a different outcome metric is rejected and receives one bounded SQL repair.
- Explicit unapproved ON keys clarify before planning. AST checks also reject unapproved cross-source predicates moved into WHERE.
- Row/column ordering is not graded when the request does not specify an order. Group labels and numeric values remain independently checked. The original attempts are preserved.

## Existing known failures, tracked separately

- **LG-042:** “How many line items” adds an incorrect `unit = line item` filter; returns 0 instead of 108.
- **LG-057:** an unspecified average in the legacy path guesses a metric instead of asking.
- **LG-058:** an unspecified highest value in the legacy path uses knowledge retrieval instead of clarification.

## Scope and practical limits

- CSV/XLSX calculations, separate comparisons, verified equality joins, and selected document evidence are supported. Complex unsupported SQL, arbitrary temporal/fuzzy joins, many-to-many joins and LLMRouter remain deferred.
- Structured JSON notes support exact confirmed entity/time keys. Unstructured text/PDF can support dataset-level answers; record-level association requires verifiable identifiers and otherwise clarifies.
- Unmatched/missing-key counts describe full source files before question filters; they are labeled as such. SQL results are capped at 200 displayed rows.
- Several tables may be joined for a document-supported calculation via a validated table SQL plan. Individual record synthesis across several tables uses separate exact-entity queries; arbitrary temporal association is not inferred.
- Existing clinical prediction models remain unvalidated and were not expanded. Semantic SQL planning and narrative synthesis still depend on the local model; these test results do not establish universal accuracy.
- The 60-case benchmark overlapped some development work, so its latency is not a performance comparison.
- A final source-scope guard defaults the graph schema to a resolved source when the active file is unselected. It was added after the independent questions; those questions all used selected active files, so that guard does not alter their execution path.

## Artifacts

- `evaluation_40_frozen.json`, SHA-256 `0bc6ecd838a278d7cd351969a5062189dfa578d1aab59cc1ef0cfcc79458a8b3`.
- `tests/test_metadata_multifile.py`; also retained as `backend/tests/test_metadata_multifile.py` in the Downloads project.
- `live/results.json`, `live/affected/results.json`, `live/fresh_results.json`, `live/fresh_round2_results.json`, and both frozen fresh-question manifests.
- `integrity_audit.json`, `release_hashes.json`, `FINAL_SUMMARY.json`, `metadata_changes.patch`.
- `IMPLEMENTATION.md`; project guide: `docs/METADATA_MULTI_FILE.md`.
