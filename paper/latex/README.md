# MUG-GNN paper — LaTeX project

English research manuscript, based on the original proposal and two evidence archives supplied by the author. Main text follows the agreed systematic study framing rather than a chronological list of debugging attempts. The manuscript distinguishes verified aggregate evidence, controlled labels, and original proposed components.

## Windows / VS Code

1. Extract the **entire ZIP** into a local folder, e.g. `C:\Users\user\Documents\MUG-GNN-Paper`.
2. Install a TeX distribution (TeX Live is recommended, or MiKTeX with Perl for latexmk) and the VS Code extension LaTeX Workshop.
3. Open the extracted `MUG-GNN-Paper` folder using File > Open Folder. Open `main.tex` and select the LaTeX Workshop build recipe. The included `main.pdf` is a ready-made preview.
4. Or, in PowerShell opened at that folder, run `latexmk -pdf main.tex`. If latexmk is unavailable, use:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

`references.bib` is the editable bibliography; `main.bbl` is the included generated bibliography. The source was successfully compiled with PDFLaTeX and BibTeX. On the build machine the standard `bibtex` symlink did not resolve, so the installed `bibtex.original` executable was used. This is not a requirement on Windows.

## Project contents

- `main.tex`: root manuscript, author and formatting.
- `sections/`: abstract, introduction, related work, mathematical formulation, early experiments, empirical provenance, datasets, models, results, statistics, efficiency, discussion and conclusion.
- `references.bib`: independent bibliography with URLs and available DOIs.
- `tables/`: LaTeX tables derived from aggregate CSVs.
- `figures/`: compiled vector PDFs; architectural schematics use TikZ directly in the source.
- `data/`: selected aggregate research outputs; `source_manifest.json` preserves archive checksums. The full-precision Step 152 terminal CSV export is now included, together with an independent event-level arithmetic check and Holm sensitivity analysis. The old rounded log extract is retained only for provenance.
- `scripts/generate_figures.py`: redraws data figures from the included files. No experiment training is required. Install `pandas`, `numpy`, `matplotlib` in Python before running `python scripts/generate_figures.py`.
- `TO_FILL.md`: narrow verification checklist and server commands.

## Evidence and limitations

All 1,036 files listed across both supplied manifests passed SHA256 verification. This is an integrity check, not independent replication. The draft does not assert a verified first real-world misinformation origin, a universally superior GNN, or full realization of the initial joint uncertain-genealogy architecture. The early and middle experiments are synthesized by research objective; not every variant has a separate detailed result in the main manuscript. Additional archived aggregates allow further expansion without fabricating results. The original author should verify the course format, affiliation, bibliography and final scientific interpretation before submission.


## Revision 2
Added early architecture equations, exact feature weighting, matched generator examples, event-level results, all 28 paired contrasts, Holm sensitivity analysis, and an explicit path-sharing proof. Run `python scripts/audit_statistics.py` and `python scripts/generate_figures.py` to reproduce the new aggregate checks and figures. The manuscript is not an independent rerun of the training experiments. See `SUBMISSION_CHECKLIST.md` before submitting.


## Submission formatting
Title and author only, no contents page, abstract followed immediately by Introduction, and no appendices in the manuscript. Data provenance is integrated into the dataset section; environment and training settings are integrated into Implementation Details. Research results and bibliography are unchanged.

## Original source mapping (project documentation only)


The supplied archives contain 765 early and 271 late evidence files excluding manifests. SHA256 of every listed item was checked against the archive manifest when preparing this paper. This verifies archive byte integrity, not independent replication of experimental claims. The `data/` folder contains selected original aggregate files with path separators encoded as double underscores. The original source archive manifests are combined in `data/source_manifest.json`. Primary data and trained checkpoints are not redistributed in this paper package.
| Analysis | Original source files |
|---|---|
| V1 missing edges | `scripts/05_evaluate_missing_edges_v1.py`; `results/missing_edges_v1_summary.csv` |
| V2 recovery | `scripts/10_evaluate_event_oracle_v2.py`; `results/edge_recovery_v2_summary.csv` |
| E7-AJ | `scripts/64_mug_e7aj_graph_necessity.py`; `results/mug_e7aj/aj_summary.csv` |
| E7-AR | `scripts/72_mug_e7ar_reliability.py`; `results/mug_e7ar/ar_edge_summary.csv`; `ar_origin_summary.csv` |
| Frozen evaluation | `scripts/94_mug_freeze_audit.py`; `results/mug_research_final/frozen_report.md` |
| Stance | `step145_build_stance_gold.py`; `step146_gold_integrity.py`; `step147_train_baselines.py`; `step148_graph_necessity.py` |
| Controlled tasks | `step149_mutation_reasoning.py`; `step150_full_graph_origin.py`; per-step `mean_metrics.csv` |
| Natural language | `step151_natural_language_graph.py`; `step151_natural_language_graph_resume.py`; `step151/event/mean_metrics.csv`; `step151/event_type_template_resume/mean_metrics.csv` |
| Statistics | `step152_final_analysis.py`; `step152_final/final_model_summary.csv`; `step152_final/paired_statistical_results.csv`; `event_level_results.csv`; `generalization_gap.csv` |
| Scaling | `step153_graph_scalability.py`; `step154_path_complexity.py`; per-step `speedup_summary.csv` |
| Trade-off | `step155_accuracy_efficiency.py`; `step155/final_tradeoff.csv`; `step155/final_audit.json` |
Late scripts reside in `experiments/mug_gnn_real/`, late output files in `outputs/mug_gnn_real/`. Early scripts and results reside in the original MUG-GNN project. To reproduce rather than merely replot, the original data, model checkpoint and environment must be available. No experiment has been rerun in producing this manuscript.


## Original revision metadata

The late repository HEAD reported by the author is `05ec642f7998a06da8bb12c30e2fe8d1b6d1e382`; untracked experiment scripts may not be represented by that commit.


The full-precision Step 152 terminal export is retained in three machine-readable CSV files under `data/`: the paired statistics, event-level results and generalization gap (all prefixed `step152`). The event-level check and Holm sensitivity analysis are reproducible with `scripts/audit_statistics.py`. The revised figures can be regenerated with `scripts/generate_figures.py`. The supporting source files permit verification of the reported aggregate arithmetic; they do not substitute for all raw predictions or original dataset bytes. No new model training was performed for this revision.

