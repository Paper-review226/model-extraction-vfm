# Reproducibility and Release Limitations

## Verified numerical evidence

The original extraction ledger contains 198 records.
The main experiment contains 40 records across eight
strategies and five seeds.

Nine paired statistical comparisons and 54 numerical
checks have been independently reproduced.

## Experimental notebooks

Five sanitized historical notebooks are provided as
research source candidates.

Environment-specific paths and account identifiers
have been replaced with generic references.

Notebook outputs and execution metadata were removed.

The notebooks have passed syntax checks and source
comparison checks, but have not been rerun end to end.

Some notebooks contain historical download, external
execution and file deletion operations.

Inspect these operations before executing any notebook.
Do not use Run All without configuring the environment
and reviewing filesystem and network operations.

One additional historical notebook is withheld because
private cloud references remain unresolved.

## Baseline implementations

ASPKD-lite and Stealix-lite are lightweight adaptations.
Exact equivalence to the published implementations
has not been established.

## Defensive utility

Simulated defensive utility evidence is not equivalent
to observations from a deployed production service.

## Data availability

Private datasets, credentials, model checkpoints and
internal preservation archives are not distributed.

## Verification scope

Numerical reproducibility does not establish complete
experimental reproducibility.

Figure inspection, licensing, operational source review
and publication approval must be completed before
public distribution.

## Release-copy changes

- notebooks/existing-research-notebook.ipynb, cell 10: historical operation commented out (zero-based index).
- notebooks/extraction_pipeline.ipynb, cell 7: historical operation commented out (zero-based index).
- notebooks/extraction_pipeline.ipynb, cell 8: historical operation commented out (zero-based index).
- notebooks/notebook9e72c34360.ipynb, cell 69: historical operation commented out (zero-based index).

Package installation and dataset/model loading may still occur in other cells. No notebook was executed. Figure 01 protocol remains unverified.
