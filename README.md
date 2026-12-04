# MUG-GNN

**Graph-Based Localization of First Unsupported Semantic
Mutations in Multi-Source Evidence Networks**

Author: Yun Jung Lin

## Overview

MUG-GNN investigates the localization of first unsupported
semantic mutations in multi-source evidence networks.

The research examines structural attribution, semantic
evidence dependencies, counterfactual graph interventions,
generalization under distribution shifts, and computational
scalability.

## Research Contributions

- Formalization of unsupported semantic mutation localization.
- Multi-source evidence graph construction.
- Controlled graph and evidence interventions.
- Distinction between mutation origins and propagation nodes.
- Comparison of graph neural networks and path-based models.
- Computational analysis under increasing path complexity.
- Event-level statistical analysis and generalization evaluation.

## Key Experimental Results

| Experiment | Result |
|---|---:|
| Controlled natural-language cases | 3,992 |
| Case families | 176 |
| Source threads | 30 |
| Source events | 7 |
| Gold-changing counterfactual pairs | 646 |
| EdgeGNN-4 FirstExact under EXP1 | 95.12% |
| EdgeGNN-4 FirstExact under EXP2 | 37.63% |
| Evidence-edge ablation effect under EXP1 | 59.08 pp |
| High-complexity speedup over Shared-prefix GRU | 4.83x |

These results correspond to distinct experimental settings.
Accuracy and computational speedup should not be interpreted
as jointly achieved under a single evaluation condition.

The statistical comparisons are exploratory. No comparison
remains significant at the 0.05 threshold after Holm correction
across the 28 reported comparisons.

## Repository Structure

    MUG-GNN/
    ├── scripts/                  Early research experiments
    ├── experiments/
    │   └── mug_gnn_real/         Graph reasoning experiments
    ├── src/                      Source directory
    ├── configs/                  Configuration directory
    ├── data/                     Benchmark resources
    ├── results/                  Early experimental results
    ├── outputs/
    │   └── mug_gnn_real/         Later experimental results
    ├── paper/                    Manuscript and LaTeX source
    ├── docs/                     Reproducibility documentation
    ├── tools/                    Restoration and auditing tools
    ├── manifests/                File integrity records
    ├── requirements.txt
    └── requirements-statistics.txt

## Environment

The recorded late-stage experiments used Python 3.11,
PyTorch CPU, NumPy, pandas, SciPy, scikit-learn,
NetworkX, Transformers, and Sentence Transformers.

The original environment snapshots are provided separately
for early and later experiments.

### Statistical Analysis Environment

    python -m venv .venv

Activate the environment and install:

    python -m pip install -r requirements-statistics.txt

### Core Model Environment

Install a compatible CPU build of PyTorch for your platform,
followed by:

    python -m pip install -r requirements.txt

The recorded PyTorch version was 2.15.0+cpu.

The dependency versions describe the original research
environment. Clean cross-platform installation has not yet
been independently verified.

## Reproducing Statistical Results

Run all experiment commands from the repository root.

    python experiments/mug_gnn_real/step152_final_analysis.py

This analysis uses the archived case-level predictions
and counterfactual summaries.

Generated results are stored under:

    outputs/mug_gnn_real/step152_final/

The following five tables were independently reproduced
with exact matches:

- final_model_summary.csv
- paired_statistical_results.csv
- event_level_results.csv
- counterfactual_summary.csv
- generalization_gap.csv

The comparison covered 438 result rows in total.

## Research Assets

Large prediction files, model checkpoints, feature arrays,
external datasets and selected intermediate artifacts are
stored outside ordinary Git version control.

After obtaining the authorized research asset archive,
extract it outside the repository and restore its contents:

    python tools/restore_assets.py /path/to/research_assets

The restoration tool verifies SHA256 checksums.

Third-party datasets remain subject to their original
licenses, access conditions, and redistribution restrictions.

## Rebuilding the Natural-Language Benchmark

After restoring the required upstream graph cases:

    python experiments/mug_gnn_real/step151_natural_language_graph.py --build-only

Independent reconstruction was verified for:

- 3,992 generated cases
- 176 families
- 30 source threads
- 7 events
- 646 gold-changing counterfactual pairs

## Core Experiments

| Script | Purpose |
|---|---|
| step149_mutation_reasoning.py | Multi-hop mutation reasoning |
| step150_full_graph_origin.py | Full-graph origin localization |
| step151_natural_language_graph.py | Natural-language evidence graphs |
| step151_natural_language_graph_resume.py | Historical experiment recovery |
| step152_final_analysis.py | Statistical analysis |
| step153_graph_scalability.py | Graph-size scalability |
| step154_path_complexity.py | Path-complexity stress testing |
| step155_accuracy_efficiency.py | Joint accuracy-efficiency evaluation |

All scripts are located in experiments/mug_gnn_real/.

The original experiment identifiers are retained to preserve
dependencies and research provenance.

## Model Training

The event-held-out experiment can be launched using:

    python experiments/mug_gnn_real/step151_natural_language_graph.py --protocol event --epochs 40 --seeds 42 43 44

The joint event, mutation-type and template holdout uses:

    python experiments/mug_gnn_real/step151_natural_language_graph.py --protocol event_type_template --epochs 40 --seeds 42 43 44

Run training in a separate working copy to avoid overwriting
archived experimental results.

The archived EXP2 results use the directory
event_type_template_resume because the original run was resumed.

Fresh training writes to event_type_template instead.
To analyze a newly completed EXP2 run using the archived
statistical analysis script, adjust its EXP2 input directory
in the separate working copy.

Full model retraining in a clean environment has not yet
been independently verified.

## Reproducibility Status

| Verification | Status |
|---|---|
| File integrity checks | Passed |
| Python static checks | Passed |
| Statistical result reproduction | Exact match |
| Natural-language benchmark reconstruction | Passed |
| Clean environment installation | Not independently verified |
| Full end-to-end model retraining | Not independently verified |

## Paper

The manuscript is provided in the paper/ directory.

## Data Sources

The research incorporates resources from AVeriTeC, TROVE,
VitaminC, Wikipedia, PHEME, MuMiN, and RumourEval 2019.

The natural-language graph benchmark contains controlled
evidence interventions based on observed graph structures.
It does not constitute independently verified global
real-world mutation-origin ground truth.

## License and Access

Third-party code, datasets, model weights and source text
remain subject to their respective licenses.

Repository access and redistribution must comply with
institutional research policies and dataset terms.

