# Model Extraction of Vision Foundation Models

Research artifacts supporting a pilot-scale empirical study
of model extraction strategies, classification configurations,
attack stealth and defensive utility.

## Repository structure

- code/recovered_components/: recovered Python components.
- results/classification/: original classification measurements.
- results/extraction/original/: original extraction evidence.
- results/defense/simulation/: simulated defensive utility.
- results/statistical_analysis/: statistical verification.
- figures/: recovered manuscript figures.

## Main extraction experiment

Eight strategies were evaluated across five seeds with
a nominal budget of 1,000 victim queries per run.

The original extraction ledger contains 198 records.
The selected main experiment contains 40 records.

## Statistical verification

Paired comparisons use recovered recorded seed-level fidelity.

Holm correction is applied to five main strategy comparisons
against the random reference.

Four lightweight baseline comparisons are reported separately
as nominal comparisons.

## Baseline scope

ASPKD-lite and Stealix-lite are lightweight adaptations,
not certified reproductions of published implementations.

Equal nominal query budgets do not establish equal
computational costs.

## Evidence interpretation

Original measurements, simulated utility evidence,
manuscript-derived verification and recomputed statistics
are distinguished.

Simulated defensive utility results do not represent
observations from a deployed production service.

## Reproducibility limitations

Recovered Python components may require notebook context,
external datasets, model weights and supporting functions.

Standalone end-to-end execution has not been certified.

Raw prediction vectors and complete historical runtime
environments have not been independently verified.

Private datasets, credentials, internal archives and model
checkpoints are excluded from the intended public release.

## Analysis environment

Install numerical analysis dependencies using:

    pip install -r requirements-analysis.txt

These dependencies support numerical analysis only.
They do not constitute a complete training environment.


## Statistical reproducibility script

Run from the repository root:

    python reproducibility/verify_extraction_statistics.py

This script independently recalculates nine paired
statistical comparisons from the recovered extraction
ledger and checks them against the stored results.

It does not train models or issue victim queries.

Numerical reproducibility of the recovered results
does not establish end-to-end experimental reproducibility.


## Historical notebook candidates

The notebooks directory contains sanitized historical
research notebooks.

Review REPRODUCIBILITY_LIMITATIONS.md before executing
the notebooks or distributing this package.

## Figure provenance

Figure 01 is a historical strategy comparison; its protocol has not been reconciled with the 40-record main experiment. Do not use it as a plot of the five-seed means. See the recomputed extraction tables for those means.

## Release scope

The historical notebooks are reference source, not a tested standalone pipeline. Install required dependencies and configure data paths manually. The existing MIT license is retained; confirm rights to redistribute all recovered components before publication.
