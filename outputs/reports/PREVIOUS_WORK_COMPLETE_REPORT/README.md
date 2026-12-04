# GPAT-TransferBench v1.0 previous-work compendium

Open [the offline HTML report](Previous_Work_Complete_Report.html) with its sibling folders in place, or open [the Word report](Previous_Work_Complete_Report.docx). Word’s contents field is updateable. [The Excel workbook](tables/xlsx/Previous_Work_Verified_Tables.xlsx) and CSV exports contain the full machine-readable tables. The reports preview high-volume evidence tables, with full details in the package.

- [Figure manifest](figures/figure_manifest.json) indexes 300-DPI PNG and vector SVG versions.
- [Table manifest](tables/table_manifest.json) records captions, scope and source table IDs.
- [Experiment registry](data/experiment_registry.json) contains the 24 detector identities and binds M10 to M11.
- [Exact metric export](data/all_verified_metrics.csv) covers pooled video, frame, dataset, attack macro and SiW-Mv2 raw-type rates.
- [Provenance registry](data/source_provenance.json) records source SHA256 values, the immutable snapshot, and figure, table, method, equation and claim mappings.
- [M12 archive](claude_m12_analysis/README.md) indexes byte-identical copies and inactive drafts.
- [Complexity analysis](complexity/COMPLEXITY_ANALYSIS.md) (Chapter 21, T35–T41, F32–F36) is generated from the hardware-independent complexity registry in `complexity/`, with its own protocol, raw profiler records and [independent audit](complexity/audit/COMPLEXITY_INDEPENDENT_AUDIT.md).
- [Validation](audit/REPORT_VALIDATION.md) and [missing-data register](data/missing_data_registry.csv) document the checks and remaining gaps.

## Rebuild

Use Python 3.11+ with PyYAML, openpyxl, NumPy, Matplotlib, python-docx, lxml and Pillow. Install Pandoc on PATH or set PANDOC to its executable. Run each script from the repository checkout with the frozen source evidence present.

    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/scripts/collect_complexity_results.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/scripts/validate_complexity_results.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/scripts/collect_verified_results.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/scripts/generate_figures.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/scripts/generate_html_report.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/scripts/generate_docx_report.py
    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/scripts/validate_complete_report.py

The procedure reads committed aggregate records and reconstructs only the report-level summaries. It requires no GPU, raw image, TEST score file or model checkpoint. E04 is a CONTROLLED_ADAPTATION, and E06b is the secondary native track. M11 table filenames remain in provenance and are distinct from the local T01–T41 identifiers.

`generate_figures.py` redraws every figure; to add or refresh only F32–F36, run `scripts/generate_complexity_figures.py`, which merges them into the figure manifest. Re-profiling the models (`complexity/scripts/run_profiling_host.sh`) needs the GPU host, the frozen method environments and the production clones; the report rebuild itself only reads the committed raw profiler records.
