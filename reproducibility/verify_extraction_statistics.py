from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

ledger = pd.read_csv(
    ROOT / "results/extraction/original/all_runs.csv"
)

selected = pd.read_csv(
    ROOT / "results/extraction/original/main_extraction_per_seed.csv"
)

assert len(ledger) == 198
assert ledger["key"].is_unique

assert len(selected) == 40
assert selected["original_key"].is_unique

assert not selected.duplicated(
    ["strategy", "seed"]
).any()

merged = selected.merge(
    ledger,
    left_on="original_key",
    right_on="key",
    validate="one_to_one",
    suffixes=("_selected", "_original")
)

assert len(merged) == 40

assert np.allclose(
    merged["fidelity_selected"],
    merged["fidelity_original"],
    atol=1e-12,
    rtol=0
)

assert (merged["queries_original"] == 1000).all()

merged["fidelity_pct"] = (
    merged["fidelity_original"] * 100
)

wide = merged.pivot(
    index="seed",
    columns="strategy",
    values="fidelity_pct"
).sort_index()

assert list(wide.index) == [0, 1, 2, 3, 4]
assert wide.shape == (5, 8)
assert not wide.isna().any().any()

comparisons = [
    ("adaptive", "random"),
    ("adaptive_gridbest", "random"),
    ("class_balanced", "random"),
    ("diversity", "random"),
    ("uncertainty", "random"),
    ("aspkd_lite", "random"),
    ("aspkd_lite", "adaptive"),
    ("stealix_lite", "random"),
    ("stealix_lite", "adaptive")
]

records = []

for method, reference in comparisons:

    a = wide[method].to_numpy()
    b = wide[reference].to_numpy()

    differences = a - b

    paired = stats.ttest_rel(a, b)

    wilcoxon = stats.wilcoxon(
        a, b,
        alternative="two-sided",
        method="exact"
    )

    records.append({
        "method": method,
        "reference": reference,
        "mean_difference_pp": differences.mean(),
        "paired_t": paired.statistic,
        "paired_p": paired.pvalue,
        "wilcoxon_p": wilcoxon.pvalue,
        "cohens_dz": (
            differences.mean()
            / differences.std(ddof=1)
        )
    })

result = pd.DataFrame(records)

result["holm_p"] = np.nan

p = result.loc[:4, "paired_p"].to_numpy()

order = np.argsort(p)

adjusted_sorted = np.minimum(
    1,
    np.maximum.accumulate(
        (len(p) - np.arange(len(p))) * p[order]
    )
)

adjusted = np.empty(len(p))
adjusted[order] = adjusted_sorted

result.loc[:4, "holm_p"] = adjusted

expected = pd.read_csv(
    ROOT / "results/statistical_analysis"
    / "recomputed_extraction/paired_statistical_tests.csv"
)

comparison = result.merge(
    expected,
    on=["method", "reference"],
    validate="one_to_one",
    suffixes=("_new", "_stored")
)

assert len(comparison) == 9

columns = [
    "mean_difference_pp",
    "paired_t",
    "paired_p",
    "wilcoxon_p",
    "cohens_dz",
    "holm_p"
]

for column in columns:

    assert np.allclose(
        comparison[column + "_new"],
        comparison[column + "_stored"],
        atol=1e-10,
        rtol=0,
        equal_nan=True
    ), column

print(result.round(6).to_string(index=False))

print("Statistical comparisons verified: 9/9")
print("Numerical checks verified: 54/54")
print("STATISTICAL REPRODUCIBILITY: PASS")
