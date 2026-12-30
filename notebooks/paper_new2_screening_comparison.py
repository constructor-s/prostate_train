# %% [markdown]
# # How does calibration change the disagreement screen?
# Use all eligible volume pairs before PSA filtering. Pool individual ProstateX
# and JDMI examinations with equal weight per exam. Keep JDMI Extended and
# PI-CAI out of calibration. Preserve the manuscript's primary screen.

# %%
from pathlib import Path
import json

import numpy as np
import pandas as pd

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(p for p in (start, *start.parents) if (p / "pyproject.toml").exists())
source = root / "results/paper_new2"
out = source / "screening_comparison"
out.mkdir(exist_ok=True)
cases = pd.read_csv(source / "case_audit.csv", float_precision="round_trip")
names = {"prostatex": "ProstateX", "toronto_manual": "JDMI",
         "toronto_surrogate": "JDMI Extended", "picai_RUMC": "RUMC",
         "picai_ZGT": "ZGT", "picai_PCNN": "PCNN"}
group = cases.cohort.map(names)
assert group.notna().all()
e, a = cases.clinical_volume_ml, cases.nnunet274_volume_ml
diff = pd.DataFrame({"ml": e - a, "percent": 100 * (e - a) / ((e + a) / 2)})
assert np.isfinite(diff).all().all()
manual = group.isin(["ProstateX", "JDMI"])
assert cases.gt_volume_ml.notna().equals(manual)
gain = (e - cases.gt_volume_ml).abs() - (a - cases.gt_volume_ml).abs()

# %% [markdown]
# Estimate 95% limits as mean ± 1.96 sample SD. Round endpoints before
# testing. Equality stays inside. Both tests must flag the same examination.

# %%
limits, counts = [], []
primary = json.loads((source / "screening_limits.json").read_text())
groups = {name: group.eq(name) for name in names.values()}
groups["All except PCNN"] = group.ne("PCNN")
groups["All including PCNN"] = group.notna()
for label, fit in [("ProstateX", groups["ProstateX"]), ("JDMI", groups["JDMI"]),
                   ("Pooled", manual)]:
    mean = diff[fit].mean()
    margin = 1.96 * diff[fit].std(ddof=1)
    low, high = (mean - margin).round(2), (mean + margin).round(2)
    outside = (diff < low) | (diff > high)
    flag = outside.all(axis=1)
    for unit in diff:
        limits.append([label, fit.sum(), unit, mean[unit], low[unit], high[unit],
                       high[unit] - low[unit]])
        if label == "Pooled" and unit == "percent":
            assert [low[unit], high[unit]] == primary[unit]
            assert outside.percent.equals(cases.flag_relative)
    if label == "ProstateX":
        original = flag.copy()
    for name, mask in groups.items():
        hit = mask & flag
        added = hit & ~original
        lost = mask & original & ~flag
        change = gain[added & manual]
        counts.append([label, name, mask.sum(), *outside[mask].sum(), hit.sum(),
                       100 * hit.sum() / mask.sum(), added.sum(), lost.sum(),
                       change.size, (change > 0).sum(), (change < 0).sum(), (change == 0).sum()])

limits = pd.DataFrame(limits, columns="fit n unit bias lower upper width".split())
counts = pd.DataFrame(counts, columns=(
    "fit cohort n absolute relative both rate_pct added lost added_manual "
    "added_auto_closer added_ellipsoid_closer added_tied").split())
limits.to_csv(out / "limits.csv", index=False, float_format="%.6f")
counts.to_csv(out / "screening.csv", index=False, float_format="%.6f")
print(limits.round(2).to_string(index=False))
print(counts.pivot(index="cohort", columns="fit", values="both"))
print(counts[counts.cohort == "All including PCNN"].round(2).to_string(index=False))

# %% [markdown]
# Added and lost counts use ProstateX as baseline. Compare absolute errors
# against manual planimetry only where available. Calibration cohorts are
# included in the totals, so flag rates describe workload, not sensitivity.

# %% [markdown]
# ## Relative limits alone
# Keep the same rounded percentage endpoints. Compare each screen with
# its own dual rule to isolate the effect of removing the mL requirement.
# Positive gain means automated volume has smaller absolute error in mL.

# %%
rows = []
for limit in limits[limits.unit == "percent"].itertuples():
    absolute = limits[(limits.fit == limit.fit) & (limits.unit == "ml")].iloc[0]
    relative = ~diff.percent.between(limit.lower, limit.upper)
    dual = relative & ~diff.ml.between(absolute.lower, absolute.upper)
    for name, mask in {**groups, "Manual": manual}.items():
        flagged = relative & mask
        extra = flagged & ~dual
        measured = gain[flagged & manual]
        new = gain[extra & manual]
        rows.append([limit.fit, name, mask.sum(), (mask & dual).sum(), flagged.sum(),
                     100 * flagged.sum() / mask.sum(), extra.sum(), measured.size,
                     (measured > 0).sum(), (measured < 0).sum(), (measured == 0).sum(),
                     new.size, (new > 0).sum(), (new < 0).sum(), (new == 0).sum()])
relative_counts = pd.DataFrame(rows, columns=(
    "fit cohort n both relative rate_pct extra manual auto_closer ellipsoid_closer "
    "tied extra_manual extra_auto_closer extra_ellipsoid_closer extra_tied").split())
check = relative_counts[relative_counts.cohort != "Manual"]
assert check[["fit", "cohort", "both", "relative"]].reset_index(drop=True).equals(
    counts[["fit", "cohort", "both", "relative"]])
relative_counts.to_csv(out / "relative_only.csv", index=False, float_format="%.6f")
print(relative_counts.pivot(index="cohort", columns="fit", values="relative"))
print(relative_counts[relative_counts.cohort.isin(["Manual", "All except PCNN"])].round(2).to_string(index=False))

# %% [markdown]
# ## PSAD consequences of selective substitution
# For the same positive PSA, the symmetric relative PSAD difference is
# exactly the negative of the symmetric relative volume difference.
# Compare exact category matches with manual PSAD. Leave one site out by
# applying the other site's relative limits to each manual cohort.

# %%
cuts = [.10, .15, .20]
eligible = cases.psad_evaluable & group.ne("PCNN")
assert cases.loc[eligible, ["clinical_psad", "nnunet274_psad"]].notna().all().all()
assert cases.loc[eligible & manual, "gt_psad"].notna().all()
ec, ac, rc = [np.digitize(cases[k + "_psad"], cuts) for k in ("clinical", "nnunet274", "gt")]
positive = eligible & cases.psa_ng_ml.gt(0)
pe, pa = cases.clinical_psad[positive], cases.nnunet274_psad[positive]
np.testing.assert_allclose(200 * (pe - pa) / (pe + pa), -diff.percent[positive], atol=1e-9)
screens = {"Original": original}
for row in limits[limits.unit == "percent"].itertuples():
    screens[row.fit] = ~diff.percent.between(row.lower, row.upper)
screens["Other site"] = (groups["JDMI"] & screens["ProstateX"]) | (groups["ProstateX"] & screens["JDMI"])
screens["All automated"] = group.notna()
results = []
for label, screen in screens.items():
    for cohort in ["All except PCNN", "Manual", "ProstateX", "JDMI"]:
        if label == "Other site" and cohort == "All except PCNN":
            continue
        population = manual if cohort == "Manual" else groups[cohort]
        hit = population & screen
        q = hit & eligible
        ref = q & manual
        biopsy = q & cases.pirads_3
        results.append([label, cohort, population.sum(), hit.sum(), (population & eligible).sum(),
                        q.sum(), (q & (ec != ac)).sum(), ref.sum(), (ref & (ec == rc)).sum(),
                        (ref & (ac == rc)).sum(), (ref & (ec != rc) & (ac == rc)).sum(),
                        (ref & (ec == rc) & (ac != rc)).sum(), (population & eligible & cases.pirads_3).sum(),
                        biopsy.sum(), (biopsy & (ec < 2) & (ac >= 2)).sum(),
                        (biopsy & (ec >= 2) & (ac < 2)).sum()])
impact = pd.DataFrame(results, columns=("screen cohort n flags psa flagged_psa shifts ref "
    "e_match a_match corrected introduced pi3 flagged_pi3 added removed").split())
assert (impact.a_match - impact.e_match == impact.corrected - impact.introduced).all()
impact.to_csv(out / "psad_impact.csv", index=False)
print(impact.to_string(index=False))
