# Independent automated report validation

**PASS**

- Detectors**:** 24
- Generator runs**:** 15
- Banks**:** 21
- Exact metric records**:** 1,344
- Numerical source comparisons**:** 1,912
- Rounded cells compared**:** 1,085
- Rendered table cells equal**:** 5,014
- Chapters**:** 21
- Display omml equations**:** 37
- Inline and display omml objects**:** 96
- Tables**:** 41
- Figures png and svg**:** 36
- Source hash checks**:** 308
- Archive hash matches**:** 14
- Complexity source hash checks**:** 7
- Complexity validation checks**:** 271
- Original paper references**:** 6
- Test training or inference operations**:** 0

The validator reads frozen aggregate records independently of the report generators. It verifies rational values, confusion-count identities, per-seed threshold and checkpoint identity, sample SD, source and archive hashes, cross-format table cells, editable OMML objects, figure payloads, offline dependencies and workbook row counts.

All tracked paths outside the report directory agree with the frozen starting commit. No experiment entry point is imported or invoked. The reporting scripts use existing aggregate outputs and avoid per-video predictions, checkpoint tensors and face data.

The visual QA record is in audit/validation_logs. Source fields that could not be established are indexed in data/missing_data_registry.csv.
