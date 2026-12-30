# %% [markdown]
# # Whole-gland overlap and study flow
# First run python notebooks/paper_new_results.py --paper-new2.
# Use native-grid public measurements and the refreshed Toronto workbook linkage audit.
# Keep median reader volumes for JDMI volumetry. For spatial overlap use the
# selected reader mask from reconcile_manual_segmentations.py.

# %%
from pathlib import Path
import matplotlib.pyplot as plt
from itertools import product
import nibabel as nib
import hashlib
import json
import numpy as np
import pandas as pd

start = Path(globals().get("__file__", Path.cwd())).resolve()
root = next(p for p in (start, *start.parents) if (p / "notebooks/paper_new_results.py").exists())

out = root / "results/paper_new2"
out.mkdir(exist_ok=True)
jdmi = root / "data_internal/hlab20260928"

# %% [markdown]
# Link the Toronto volumes to the workbook export. Verify both the workbook
# and the audit against the original export hashes. Retain source fields for
# review, but suppress unreliable PSA before selecting either available value.

# %%
volumes = pd.read_csv(out / "toronto_volumes.csv", dtype={"amrn": str, "aano": str}, float_precision="round_trip")
input_sha256 = json.loads((out / "toronto_inputs.json").read_text())
for name, expected in input_sha256.items():
    with (root / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Source changed, refresh Toronto volumes first: {name}")
audit_dir = root / 'results/toronto_jdmi_4111_clinical_volume'
hashes = json.loads((audit_dir / 'run_metadata.json').read_text())['input_sha256']
workbook_path = jdmi / 'PROSATELLMVOL20260703-12-WorkingBillShi.xlsx'
audit_path = audit_dir / 'workbook_key_audit.csv'
for path in [workbook_path, audit_path]:
    expected, = [h for name, h in hashes.items() if Path(name).name == path.name]
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if expected != actual:
        raise ValueError(f'Stale workbook audit: {path.name}')
    input_sha256[str(path.relative_to(root))] = actual
workbook = pd.read_csv(audit_path, dtype=str, keep_default_na=False)
assert np.array_equal(workbook.source_excel_row.astype(int), np.arange(2, len(workbook)+2))
reader_fields = ['p_axt2_ch_vol', 'p_axt2_ah_vol', 'p_axt2_dd_vol', 'p_axt2_ao_vol',
                 'p_axt2_chepg_vol', 'p_axt2_epgch_vol', 'p_axt2_epg_vol']
fields = ['aano', 'amrn', 'psa_report_ref', 'psa', 'reportmaxpirads_ref', 'CSCANCER', *reader_fields]
assert workbook.columns.is_unique and set(fields) <= set(workbook), 'Workbook lacks required clinical fields'
clinical = workbook[fields].copy()
clinical['source_excel_row'] = np.arange(2, len(clinical)+2)
clinical['aano'] = clinical.aano.astype('string').str.strip()
clinical['workbook_amrn'] = clinical.pop('amrn').astype('string').str.strip().str.removeprefix('AIPR_')
assert clinical.aano.notna().all() and clinical.aano.ne('').all() and clinical.aano.is_unique, 'Invalid workbook accession keys'
clinical = volumes.merge(clinical, on='aano', how='left', validate='one_to_one', indicator='workbook_match')
assert clinical.workbook_match.eq('both').all() and clinical.amrn.eq(clinical.workbook_amrn).all(), 'Workbook linkage mismatch'
for field in ['psa_report_ref', 'psa', 'reportmaxpirads_ref', *reader_fields]:
    raw = clinical[field].astype('string')
    clinical[f'{field}_censored'] = raw.str.contains('>', regex=False, na=False)
    clinical[f'{field}_numeric'] = pd.to_numeric(raw.str.replace(',', '.', regex=False).str.replace('>', '', regex=False), errors='coerce').astype(float)
clinical['psa_correction_applied'] = clinical.aano.eq('333abfe652a8889') & ~clinical.ignore_psa
alternative = clinical.psa_numeric.mask(clinical.psa_correction_applied, 28.9)
reported = clinical.psa_report_ref_numeric
valid_report = ~clinical.ignore_psa & np.isfinite(reported) & reported.gt(0)
valid_alternative = ~clinical.ignore_psa & np.isfinite(alternative) & alternative.gt(0)
clinical['psa_ng_ml'] = reported.where(valid_report, alternative.where(valid_alternative))
clinical['psa_source'] = np.select([valid_report, valid_alternative], ['psa_report_ref', 'psa'], default='unavailable')
clinical['psa_selected_censored'] = np.where(valid_report, clinical.psa_report_ref_censored,
    clinical.psa_censored & ~clinical.psa_correction_applied & valid_alternative)
pirads = clinical.reportmaxpirads_ref_numeric
clinical['pirads_3'] = (np.isfinite(pirads) & pirads.eq(3))
status = clinical.CSCANCER.astype('string').str.strip().str.upper()
missing = status.isin(['', 'NA', 'N/A', '#N/A', '#NA', 'NAN', 'NONE', 'NULL', '<NA>', 'UNKNOWN',
                     'NOT AVAILABLE', 'NOT KNOWN', 'NOT BIOPSIED', 'NO BIOPSY'])
initial = status.mask(missing).str[0]
clinical['outcome'] = initial.where(initial.isin(['Y', 'N']))
clinical['outcome_known'] = clinical.outcome.notna()
clinical['outcome_definition'] = 'CSCANCER (Y/N)'
readers = clinical[[f'{f}_numeric' for f in reader_fields]].copy()
readers.loc[readers.p_axt2_ch_vol_numeric.eq(0), 'p_axt2_ch_vol_numeric'] = np.nan
clinical['invalid_reader_volume'] = (readers.notna() & (~np.isfinite(readers) | readers.le(0))).any(axis=1)
clinical['workbook_reference_volume_ml'] = readers.median(axis=1)
assert not clinical.invalid_reader_volume.any(), 'Invalid reader volume'
assert np.isclose(clinical.workbook_reference_volume_ml, clinical.manual_reference_ml, equal_nan=True, rtol=1e-9, atol=1e-9).all(), 'Workbook/listing manual reference mismatch'

# %% [markdown]
# Only manual planimetry is a reference. Both volume estimates and an
# available PSA are sufficient for the comparison in JDMI Extended.

# %%
clinical['cohort'] = clinical.analysis_cohort
clinical['reference'] = np.where(clinical.has_manual_reference, 'Median manual-reader planimetry', 'Unavailable')
clinical['gt_volume_ml'] = clinical.manual_reference_ml.where(clinical.has_manual_reference)
e, a = clinical.clinical_volume_ml, clinical.nnunet274_volume_ml
assert (np.isfinite(e) & e.gt(0) & np.isfinite(a) & a.ge(0)).all()
clinical['disagreement_ml'] = e - a
clinical['disagreement_percent'] = 200 * (e - a) / (e + a)
# Pool examinations before PSA filtering. Equality stays inside the limits.
public = pd.read_csv(out/"public_case_audit.csv",float_precision="round_trip")
public = public.drop(columns=["flag_absolute", "flag_both"], errors="ignore")
calibration = pd.concat([public.loc[public.cohort.eq('prostatex'), 'disagreement_percent'],
                         clinical.loc[clinical.cohort.eq('toronto_manual'), 'disagreement_percent']])
assert np.isfinite(calibration).all()
bounds = calibration.mean() + np.array([-1.96, 1.96]) * calibration.std(ddof=1)
limits = {"percent": bounds.round(2).tolist()}
(out/'screening_limits.json').write_text(json.dumps(limits, indent=2))
for frame in (public, clinical):
    frame['flag_relative'] = ~frame.disagreement_percent.between(*limits['percent'])
public.to_csv(out/'public_case_audit.csv', index=False)
for method in ['gt', 'clinical', 'nnunet274']:
    volume = clinical[f'{method}_volume_ml']
    clinical[f'{method}_psad'] = clinical.psa_ng_ml / volume.where(volume.gt(0))
clinical['psad_evaluable'] = np.isfinite(clinical[['clinical_psad', 'nnunet274_psad']]).all(axis=1)
suppressed = clinical[clinical.ignore_psa]
assert suppressed.psa_source.eq('unavailable').all() and not suppressed.psad_evaluable.any()
assert suppressed[['psa_ng_ml', 'clinical_psad', 'nnunet274_psad', 'gt_psad']].isna().all().all()
print(clinical.groupby('cohort')[['flag_relative', 'ignore_psa', 'psad_evaluable']].sum())
clinical.to_csv(out / 'toronto_clinical_linkage_audit.csv', index=False)
(out / "clinical_inputs.json").write_text(json.dumps(input_sha256, indent=2))
# Read both case exports with identical numeric parsing for the paired analyses.
toronto = pd.read_csv(out / "toronto_clinical_linkage_audit.csv",float_precision="round_trip")

# %%

columns = "cohort ID reference gt_volume_ml clinical_volume_ml nnunet274_volume_ml disagreement_ml disagreement_percent flag_relative psa_ng_ml gt_psad clinical_psad nnunet274_psad psad_evaluable pirads_3 outcome_known outcome outcome_definition".split()
cases = pd.concat([public[columns], toronto[columns]], ignore_index=True)
assert toronto.amrn.is_unique and toronto.aano.is_unique
assert toronto.loc[toronto.ignore_psa, "psa_ng_ml"].isna().all()
assert cases.psad_evaluable.equals(cases[["clinical_psad", "nnunet274_psad"]].notna().all(axis=1))
cases.to_csv(out / "case_audit.csv", index=False)
assert not cases.duplicated(["cohort", "ID"]).any()
pcnn = cases.query("cohort == 'picai_PCNN'")
main = cases.query("cohort != 'picai_PCNN'").copy()
main["group"] = main.cohort.map({
    "prostatex": "ProstateX", "toronto_manual": "JDMI",
    "picai_RUMC": "PI-CAI", "picai_ZGT": "PI-CAI", "toronto_surrogate": "JDMI Extended"
})
assert main.group.notna().all()

# %% [markdown]
# Reuse the per-case ProstateX DSC. Check each JDMI pair on the native grid
# before counting voxels. Dataset274 label 1 represents the whole gland.
# Fail on missing cases, empty masks or inconsistent geometry.

# %%
px = pd.read_csv(out / "public_manual_metrics.csv", usecols=["ID", "nnunet274_dsc","gt_S","gt_I","nnunet274_S","nnunet274_I"])
selection = pd.read_csv(jdmi / "manual_reconciliation_selection.csv").set_index("afoldername")
patients = main.query("group == 'JDMI'")
readers = selection.loc[patients.ID]
assert readers.ready.all() and len(readers) == len(patients)
print(readers.reason.value_counts())
records = []
for row in patients.itertuples():
    pred = nib.load(jdmi / "seg_out_Dataset274_raw_3d_fullres_5fold" / f"{row.ID}.nii.gz")
    ref = nib.load(jdmi / "PROSATEPSAD" / row.ID / "wp_axt2_manual.nii.gz")
    assert pred.shape == ref.shape, row.ID
    corners = np.array(list(product(*[(0, n-1) for n in pred.shape])))
    delta = nib.affines.apply_affine(pred.affine - ref.affine, corners)
    displacement = np.linalg.norm(delta, axis=1).max()
    # Affine coordinate errors attain their extrema at corners.
    mapped = nib.affines.apply_affine(np.linalg.solve(ref.affine, pred.affine), corners)
    assert displacement <= 0.5 and np.max(abs(mapped - corners)) < 0.5, row.ID
    a, b = np.asarray(pred.dataobj), np.asarray(ref.dataobj)
    for mask in (a, b):
        assert np.array_equal(mask, mask == 1) and mask.any(), row.ID
    na, nb = np.count_nonzero(a), np.count_nonzero(b)
    common = np.count_nonzero((a == 1) & (b == 1))
    edges = []
    for img, mask in [(ref,b),(pred,a)]:
        axes = nib.aff2axcodes(img.affine)
        axis = next(i for i,v in enumerate(axes) if v in ("S","I"))
        edges.extend(mask.take(-1 if axes[axis]==face else 0,axis).any() for face in ["S","I"])
    records.append((row.ID, displacement, na, nb, common, 2 * common / (na + nb), *edges))

jd = pd.DataFrame(records, columns=["ID", "max_corner_mm", "pred_voxels", "manual_voxels", "intersection", "nnunet274_dsc","gt_S","gt_I","nnunet274_S","nnunet274_I"])
print(jd.max_corner_mm.max())
scores = pd.concat([px.assign(group="ProstateX"), jd.assign(group="JDMI")])
manual = main[main.group.isin(["ProstateX", "JDMI"])]
scores = manual[["group", "ID"]].merge(scores, how="outer", validate="1:1", indicator=True)
assert scores._merge.eq("both").all() and scores.nnunet274_dsc.between(0, 1).all()
scores.drop(columns="_merge").to_csv(out / "whole_gland_per_case.csv", index=False)
print(scores.groupby("group").nnunet274_dsc.describe(), scores.nnunet274_dsc.mean())

# %% [markdown]
# Table 1 describes the full cohorts before screening. Recover age and
# maximum PI-RADS from the same clinical exports used for the case audit.

# %%
extra = []
for key in main.cohort.unique():
    if key.startswith("toronto"):
        d = toronto[toronto.cohort == key]
        maximum = d.reportmaxpirads_ref_numeric
    else:
        d = public[public.cohort.eq(key)]
        lesions = d.lesion_PIRADS.str.split(",").explode().str.strip().replace("N/A", np.nan)
        maximum = pd.to_numeric(lesions,errors="coerce").groupby(level=0).max()
    extra.append(pd.DataFrame(dict(cohort=key, ID=d.ID, age=d.get("patient_age", np.nan),
                                   maximum=maximum.where(maximum.between(1, 5)))))
baseline = main.merge(pd.concat(extra), on=["cohort", "ID"], how="outer", validate="1:1", indicator=True)
assert baseline._merge.eq("both").all()
assert baseline.maximum.eq(3).equals(baseline.pirads_3)
assert baseline.outcome.notna().equals(baseline.outcome_known)
baseline["cancer"] = baseline.outcome.eq("Y") | pd.to_numeric(baseline.outcome, errors="coerce").ge(2)
print("PI-RADS 3 by cohort")
print(baseline[baseline.pirads_3].groupby("group")[["pirads_3", "psad_evaluable", "outcome_known", "cancer"]].sum())
print(baseline.groupby("group")[["age", "maximum", "psa_ng_ml", "clinical_psad"]].count())

# %%
cohorts = ["ProstateX", "JDMI", "PI-CAI", "JDMI Extended"]
table = pd.DataFrame()
for group in cohorts:
    d = baseline[baseline.group == group]
    n = len(d)
    column = {"Patients, n": f"{n:,}"}
    for label, field, digits in [
        ("Age, years", "age", 0), ("PSA, ng/mL", "psa_ng_ml", 1),
        ("Clinical ellipsoid volume, mL", "clinical_volume_ml", 1),
        ("Automated volume, mL", "nnunet274_volume_ml", 1),
        ("Manual planimetry, mL", "gt_volume_ml", 1),
        ("Ellipsoid PSAD, ng/mL²", "clinical_psad", 2),
    ]:
        # Only the two manual cohorts have reference planimetry.
        if d[field].isna().all() or (field == "gt_volume_ml" and group not in ["ProstateX", "JDMI"]):
            column[label] = "—"
            continue
        q1, median, q3 = d[field].quantile([.25, .5, .75])
        column[label] = f"{median:.{digits}f} ({q1:.{digits}f}–{q3:.{digits}f})"
    for label, mask in [
        ("PI-RADS 1–2", d.maximum.le(2)), ("PI-RADS 3", d.maximum.eq(3)),
        ("PI-RADS 4–5", d.maximum.ge(4)), ("PI-RADS unclassified", d.maximum.isna()),
        ("Outcome known", d.outcome_known),
    ]:
        column[label] = f"{mask.sum():,} ({mask.mean():.1%})"
    k = d.outcome_known.sum()
    column["Clinically significant cancer"] = f"{d.cancer.sum()}/{k} ({d.cancer.sum()/k:.1%})"
    table[group] = pd.Series(column)
table["Trilium"] = "—"
table.loc["Manual planimetry, mL", ["PI-CAI", "JDMI Extended", "Trilium"]] = "NA"
table.index.name = "Characteristic"
table.to_csv(out / "table_1.csv")
print(table.to_string())

# %% [markdown]
# Table 2 compares each method with manual planimetry before screening.
# Only segmentation provides a spatial mask for DSC.

# %%
rows = []
for group in ["ProstateX", "JDMI"]:
    d = manual[manual.group == group]
    for method, field in [("Ellipsoid", "clinical_volume_ml"), ("Automated", "nnunet274_volume_ml")]:
        error = d[field] - d.gt_volume_ml
        assert error.notna().all()
        bias, width = error.mean(), 1.96 * error.std()
        dice = scores.loc[scores.group == group, "nnunet274_dsc"].mean()
        rows.append([group, method, f"{dice:.3f}" if method == "Automated" else "—",
                     f"{np.sqrt((error**2).mean()):.2f}", f"{error.abs().mean():.2f}",
                     f"{bias:+.2f}", f"{bias-width:+.2f} to {bias+width:+.2f}"])
agreement = pd.DataFrame(rows, columns=["Cohort", "Method", "Mean DSC", "RMSE", "MAE", "Bias",
                                        "95% limits of agreement"])
agreement.to_csv(out / "table_2.csv", index=False)
print(agreement)

# %% [markdown]
# Compare agreement width, RMSE, MAE and signed bias before screening.
# Differences are ellipsoid minus automated for all four metrics. Resample
# patients within cohorts, keeping the two errors together.

# %%
def volume_metrics(errors):
    # Patient axis precedes the method axis, with optional leading batches.
    return np.stack([
        3.92 * errors.std(axis=-2, ddof=1),
        np.sqrt((errors**2).mean(axis=-2)),
        np.abs(errors).mean(axis=-2),
        errors.mean(axis=-2),
    ], axis=-2)

rng = np.random.default_rng(274)
comparisons = []
for group in ["ProstateX", "JDMI"]:
    d = manual[manual.group == group]
    if group=="JDMI":
        # Preserve the original JDMI random stream independently of calibration size.
        rng = np.random.default_rng(274)
        legacy_n = public.assignment.eq("testing").sum()
        rng.integers(legacy_n,size=(10000,legacy_n))
    assert d.ID.is_unique
    errors = d[["clinical_volume_ml", "nnunet274_volume_ml"]].to_numpy() - d.gt_volume_ml.to_numpy()[:, None]
    assert np.isfinite(errors).all()
    metrics = volume_metrics(errors)
    # Also test each method's mean signed error against zero.
    observed = np.r_[metrics[:, 0] - metrics[:, 1], metrics[-1]]
    batches = []
    for _ in range(100):
        indices = rng.integers(len(d), size=(100, len(d)))
        estimates = volume_metrics(errors[indices])
        paired = estimates[:, :, 0] - estimates[:, :, 1]
        batches.append(np.column_stack((paired, estimates[:, -1, :])))
    draws = np.concatenate(batches)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    # Center at zero under the null of equal metrics. Count both tails.
    extreme = (np.abs(draws - observed) >= np.abs(observed)).sum(axis=0)
    p_values = (extreme + 1) / (len(draws) + 1)
    for i, metric in enumerate(["LoA width", "RMSE", "MAE", "Signed bias",
                                "Ellipsoid bias vs zero", "Automated bias vs zero"]):
        comparisons.append([group, metric, observed[i], low[i], high[i], p_values[i]])
tests = pd.DataFrame(comparisons, columns=["Cohort", "Metric", "Estimate_mL", "Lower_mL", "Upper_mL", "P"])
tests.to_csv(out / "table_2_comparisons.csv", index=False)
print(tests)

# %%
main["known"] = main.pirads_3 & main.outcome_known
main["positive"] = main.known & (main.outcome.eq("Y") | pd.to_numeric(main.outcome, errors="coerce").ge(2))

# %% [markdown]
# Before screening, how often would the choice of volume change the
# reported PSAD category? Use unrounded PSAD and the manuscript cutoffs.

# %%
difference = (main.clinical_volume_ml - main.nnunet274_volume_ml).abs()
print("Absolute volume difference (mL)", difference.quantile([.25, .5, .75]))
psad = main.loc[main.psad_evaluable, ["clinical_psad", "nnunet274_psad"]]
assert np.isfinite(psad).all().all()
clinical, automated = np.digitize(psad.to_numpy(), [.10, .15, .20]).T
same = clinical == automated
print(f"Same PSAD category in {same.sum()}/{len(same)} ({same.mean():.1%})")
assert len(same) == main.psad_evaluable.sum()
for group in cohorts:
    match = same[main.loc[psad.index, "group"].eq(group).to_numpy()]
    delta = main.loc[main.group.eq(group), "disagreement_ml"]
    loa = delta.mean() + np.array([-1.96, 1.96]) * delta.std()
    print(f"{group} PSAD agreement {match.sum()}/{len(match)} ({match.mean():.1%}), "
          f"mean difference {delta.mean():+.2f} mL, 95% LoA {loa[0]:+.2f} to {loa[1]:+.2f} mL")


# %% [markdown]
# Figure 3 follows the pooled relative screen, excluding PCNN.
# %%
flagged = main[~main.disagreement_percent.between(*limits["percent"])]
assert flagged.index.equals(main.index[main.flag_relative])
# Magnitude and direction of the discrepancies before any PSA exclusions.
for group in cohorts:
    subset = flagged[flagged.group == group]
    delta = subset.nnunet274_volume_ml - subset.clinical_volume_ml
    q1, median, q3 = delta.abs().quantile([.25, .5, .75])
    print(group, f"Median absolute difference {median:.1f} mL (IQR {q1:.1f}–{q3:.1f}), "
          f"automated larger {(delta > 0).sum()}/{len(delta)} ({(delta > 0).mean():.1%})")

eligible = flagged[flagged.psad_evaluable]
equivocal = eligible[eligible.pirads_3]
counts = [len(main), len(flagged), len(eligible), len(equivocal), equivocal.known.sum()]
assert counts == sorted(counts, reverse=True)
print(counts)
training = 119 + 67 + 27 + 26
stages = [main, flagged, eligible, equivocal, equivocal[equivocal.known]]
flow = pd.DataFrame([s.group.value_counts() for s in stages], columns=cohorts).fillna(0).astype(int)
flow.index = ["Study population", "Substantial clinician–model volume disagreement", "PSAD evaluable", "Is PI-RADS 3", "csPCa status known"]
flow["Total"] = flow.sum(axis=1)
assert flow.Total.tolist() == counts
known = equivocal[equivocal.known]
grade = pd.to_numeric(known.outcome, errors="coerce")
negative = known.outcome.eq("N") | grade.isin([0, 1])
assert (negative ^ known.positive).all()
for label, subset in [("csPCa negative", negative), ("csPCa positive", known.positive)]:
    flow.loc[label, cohorts] = known.loc[subset, "group"].value_counts().reindex(cohorts, fill_value=0)
    flow.loc[label, "Total"] = subset.sum()
flow = flow.astype(int)
assert (flow.loc["csPCa negative"] + flow.loc["csPCa positive"] == flow.loc["csPCa status known"]).all()
print(flow)
flow.to_csv(out / "figure_3_counts.csv")

# %% [markdown]
# Tables 4–5 and Appendix A. Compare unrounded PSAD only for patients with
# both estimates. Retain all patients for volume screening. Only the subgroup
# with PI-RADS 3 and known outcomes contributes to sensitivity and specificity.

# %%
summaries = []
for population, pool in [("all", main), ("flagged", flagged)]:
    for group in cohorts:
        subset = pool[pool.group == group]
        d = subset[subset.psad_evaluable]
        e = np.digitize(d.clinical_psad, [.10, .15, .20])
        a = np.digitize(d.nnunet274_psad, [.10, .15, .20])
        row = dict(population=population, group=group, total=len(subset), evaluable=len(d),
                   lower=(a < e).sum(), same=(a == e).sum(), higher=(a > e).sum())
        for step, cutoff in enumerate([10, 15, 20], start=1):
            row[f"up_{cutoff}"] = ((e < step) & (a >= step)).sum()
            row[f"down_{cutoff}"] = ((e >= step) & (a < step)).sum()
        pi3 = d[d.pirads_3]
        ell = pi3.clinical_psad.ge(.15)
        auto = pi3.nnunet274_psad.ge(.15)
        row.update(pi3=len(pi3), ellipsoid=ell.sum(), automated=auto.sum(),
                   added=(auto & ~ell).sum(), removed=(ell & ~auto).sum(),
                   known=pi3.known.sum(), changed_known=((ell != auto) & pi3.known).sum(),
                   positive=pi3.positive.sum(), negative=(pi3.known & ~pi3.positive).sum())
        for method, above in [("ell", ell), ("auto", auto)]:
            row[f"{method}_tp"] = (above & pi3.positive).sum()
            row[f"{method}_tn"] = (~above & pi3.known & ~pi3.positive).sum()
        assert row["lower"] + row["same"] + row["higher"] == len(d)
        assert row["automated"] - row["ellipsoid"] == row["added"] - row["removed"]
        summaries.append(row)
summary = pd.DataFrame(summaries)
print(summary.to_string(index=False))
summary.to_csv(out / "psad_by_cohort.csv", index=False)

# %% [markdown]
# Table 5. One row per changed recommendation, without patient identifiers.
# Determine threshold crossings before rounding the paired measurements.

# %%
changed = equivocal.loc[equivocal.clinical_psad.ge(.15) != equivocal.nnunet274_psad.ge(.15)].copy()
changed["decision"] = np.where(changed.nnunet274_psad.ge(.15), "Added", "Removed")
changed = changed.sort_values(["decision", "known", "positive", "clinical_psad"],
                              ascending=[True, False, True, True])
assert len(changed) == summary.loc[summary.population == "flagged", ["added", "removed"]].sum().sum()
for method in ["clinical", "nnunet274"]:
    np.testing.assert_allclose(changed[f"{method}_psad"], changed.psa_ng_ml / changed[f"{method}_volume_ml"])
rows = []
for case in changed.itertuples():
    status = "Unknown"
    if case.known:
        status = "Positive" if case.positive else "Negative"
        if case.group in ["PI-CAI", "ProstateX"] and case.positive:
            status += f" (GG{int(float(case.outcome))})"
    rows.append([case.group, f"{case.psa_ng_ml:.2f}",
                 f"{case.clinical_volume_ml:.1f} → {case.nnunet274_volume_ml:.1f}",
                 f"{case.clinical_psad:.3f} → {case.nnunet274_psad:.3f}",
                 case.decision, status])
table5 = pd.DataFrame(rows, columns=["Cohort", "PSA", "Volume", "PSAD", "Change", "Recorded csPCa"])
table5.to_csv(out / "table_5.csv", index=False)
print(table5.to_string(index=False))

# %%
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5})
fig, ax = plt.subplots(figsize=(7.3, 5.45))
fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
ax.set(xlim=(0, 730), ylim=(-105, 440))
ax.axis("off")
arrow = dict(arrowstyle="->", color="black", lw=.75, shrinkA=0, shrinkB=0)
xs = [192, 306, 420, 534]
center = np.mean(xs)
for y, label in [(415, f"Independent training set ({training} examinations)"),
                 (354, "Whole-gland segmentation model (nnU-Net)")]:
    ax.add_patch(plt.Rectangle((center-155, y-18), 310, 36, fill=False, lw=.8))
    ax.text(center, y, label, ha="center", va="center", fontsize=9)
ax.annotate("", (center, 372), (center, 397), arrowprops=arrow)
ax.plot([center, center], [336, 318], color="black", lw=.75)
ax.plot([xs[0], xs[-1]], [318, 318], color="black", lw=.75)
ax.plot([604, 604], [-101, 295], color="black", lw=.65)
for i, (stage, row) in enumerate(flow.iloc[:5].iterrows()):
    y = 268 - 61*i
    label = stage.replace("Substantial clinician–model ", "Substantial\nclinician–model\n").replace("status known", "status\nknown")
    ax.text(4, y, label, va="center")
    for x, name in zip(xs, cohorts):
        height = 50 if i == 0 else 32
        top = y + height/2
        start_y = 318 if i == 0 else y + 61 - (25 if i == 1 else 16)
        ax.annotate("", (x, top+1), (x, start_y), arrowprops=arrow)
        ax.add_patch(plt.Rectangle((x-52, y-height/2), 104, height, fill=False, lw=.75))
        if i == 0:
            ax.text(x, y+9, name, ha="center", va="center", weight="bold", fontsize=8)
        ax.text(x, y-10 if i == 0 else y, f"{row[name]:,}", ha="center", va="center", fontsize=9)
    if i == 0:
        ax.text(665, y+9, "Total", ha="center", va="center", weight="bold")
    ax.text(665, y-10 if i == 0 else y, f"{row.Total:,}", ha="center", va="center",
            fontsize=9, weight="bold")
# Both branches originate at the known-outcome box.
for label, offset, y in [("csPCa negative", -28, -34), ("csPCa positive", 28, -82)]:
    ax.text(4, y, label, va="center")
    for x, name in zip(xs, cohorts):
        branch = x + offset
        ax.annotate("", (branch, y+17), (branch, 8), arrowprops=arrow)
        ax.add_patch(plt.Rectangle((branch-24, y-16), 48, 32, fill=False, lw=.75))
        ax.text(branch, y, str(flow.at[label, name]), ha="center", va="center", fontsize=9)
    ax.text(665, y, str(flow.at[label, "Total"]), ha="center", va="center", fontsize=9, weight="bold")
for ext in ["png", "pdf"]:
    fig.savefig(out / f"figure_3.{ext}", dpi=600)
plt.show()

# %% [markdown]
# Figure 1 and Figure 2. Only the horizontal display scale is logarithmic.
# Figure 1 uses differences from planimetry and panel-specific limits.
# Figure 2 uses clinician minus model differences and common screening limits.
# Recompute flags from the original volumes independently of planimetry.

# %%
from matplotlib.ticker import NullFormatter
from matplotlib.lines import Line2D

plot_data = main.copy()
plot_data["pair_mean"] = (main.clinical_volume_ml + main.nnunet274_volume_ml) / 2
plot_data["ml"] = main.clinical_volume_ml - main.nnunet274_volume_ml
plot_data["percent"] = 100 * plot_data.ml / plot_data.pair_mean
plot_data["highlight"] = ~plot_data.percent.between(*limits["percent"])
assert plot_data.highlight.equals(main.flag_relative)
plot_data[["group","gt_volume_ml","clinical_volume_ml","nnunet274_volume_ml","pair_mean","ml","percent","highlight"]].to_csv(out/"figure_1_2_points.csv",index=False)
plot_data[plot_data.gt_volume_ml.notna()].groupby("group").highlight.agg(["size","sum"]).to_csv(out/"figure_1_counts.csv")
assert plot_data.groupby("group").highlight.sum().reindex(cohorts).tolist() == flow.iloc[1][cohorts].tolist()

# %%
for reference in [True, False]:
    groups = cohorts[:2] if reference else cohorts
    titles = (["Manual ellipsoid", "Automated segmentation"] if reference
              else ["Signed difference (mL)", "Relative difference (%)"])
    ticks = [10, 30, 100, 300] if reference else [5, 10, 30, 100, 300, 500]
    extent = plot_data[plot_data.group.isin(groups)]
    xrange = extent.gt_volume_ml if reference else extent.pair_mean
    if xrange.min()<=ticks[0]:
        ticks.insert(0, xrange.min()*.9)
    if xrange.max()>=ticks[-1]:
        ticks.append(int(xrange.max()*1.1))
    fig, axes = plt.subplots(len(groups), 2, figsize=(7.2, 5.6 if reference else 9),
                             sharex=True, sharey=True if reference else "col")
    fig.subplots_adjust(left=.105, right=.923 if reference else .97, top=.94 if reference else .935,
                        bottom=.18 if reference else .115, hspace=.32, wspace=.37 if reference else .22)
    for i, group in enumerate(groups):
        d = plot_data[plot_data.group == group]
        selected = d.highlight
        for j, ax in enumerate(axes[i]):
            if reference:
                estimate = d[["clinical_volume_ml", "nnunet274_volume_ml"][j]]
                x = d.gt_volume_ml
                y = estimate - d.gt_volume_ml
                lower, upper = y.mean() + np.array([-1.96, 1.96]) * y.std()
                ax.axhline(y.mean(), color="black", lw=.85)
                # Keep labels outside the data area, aligned with the three lines.
                summary = agreement.iloc[2*i + j]
                assert summary["Bias"] == f"{y.mean():+.2f}"
                assert summary["95% limits of agreement"] == f"{lower:+.2f} to {upper:+.2f}"
                for value, weight in [(upper, "normal"), (y.mean(), "bold"), (lower, "normal")]:
                    ax.annotate(f"{value:+.2f}".replace("-", "−"), (1, value),
                                xycoords=("axes fraction", "data"), xytext=(3, 0),
                                textcoords="offset points", va="center", ha="left",
                                fontsize=7.5, weight=weight)
                ylim = (-60, 60)
            else:
                metric = ["ml", "percent"][j]
                x, y = d.pair_mean, d[metric]
                lower, upper = limits["percent"]
                ylim = [(-70, 130), (-210, 150)][j]
            all_y = (extent[["clinical_volume_ml","nnunet274_volume_ml"]].sub(extent.gt_volume_ml,axis=0).to_numpy()
                     if reference else extent[metric].to_numpy())
            ylim = min(ylim[0],all_y.min()-4),max(ylim[1],all_y.max()+4)
            assert x.between(ticks[0], ticks[-1]).all() and y.between(*ylim).all()
            for limit in ((lower, upper) if reference or j == 1 else ()):
                ax.axhline(limit, color="black", lw=.75, ls=(0, (5, 3)))
            ax.scatter(x[~selected], y[~selected], s=7 if reference else 4,
                       color=".48", alpha=.55, linewidths=0)
            ax.scatter(x[selected], y[selected], s=32 if reference else 13,
                       facecolors="white", edgecolors="black", linewidths=1 if reference else .7, zorder=4)
            ax.set_xscale("log")
            ax.set_xticks(ticks, labels=list(map(str, ticks)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set(xlim=(ticks[0], ticks[-1]), ylim=ylim)
            ax.tick_params(labelbottom=True, labelleft=True, length=3, labelsize=8)
            ax.spines[["right", "top"]].set_visible(False)
            title = f"{chr(65+2*i+j)}   {group} (n = {len(d):,})"
            if reference:
                title += f", {titles[j]}"
            ax.set_title(title, loc="left", fontsize=8 if reference else 8.5)
            if not reference and i == 0:
                fig.text(ax.get_position().x0 + ax.get_position().width / 2, .977, titles[j], ha="center",
                        weight="bold", fontsize=9)
    fig.supylabel("Estimate − manual planimetry (mL)" if reference else "Clinical ellipsoid − automated volume",
                  x=.012, fontsize=9)
    fig.supxlabel("Manual planimetry volume (mL, log scale)" if reference
                  else "Mean of clinical and automated volumes (mL, log scale)",
                  y=.085 if reference else .055, fontsize=9)
    handles = [Line2D([], [], marker="o", ls="", mec="black", mfc="white", ms=5, label="Substantial disagreement"),
               Line2D([], [], marker="o", ls="", color=".6", ms=3, label="Other examinations")]
    if reference:
        handles.append(Line2D([], [], color="black", lw=.85, label="Mean bias"))
    handles.append(Line2D([], [], color="black", ls="--", lw=.75,
                          label="95% limits of agreement" if reference else "Pooled relative limits"))
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", frameon=False, fontsize=8)
    stem = "figure_1" if reference else "figure_2"
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{stem}.{ext}", dpi=600)
    plt.show()

# %% [markdown]
# Figure 4. Paired signed errors for every flagged examination with manual
# planimetry, irrespective of PSA availability. Sort by reference volume
# within each cohort. Negative changes in absolute error favor automation.

# %%
paired = flagged[flagged.group.isin(["ProstateX", "JDMI"])].copy()
paired["ellipsoid_error"] = paired.clinical_volume_ml - paired.gt_volume_ml
paired["automated_error"] = paired.nnunet274_volume_ml - paired.gt_volume_ml
paired["change"] = paired.automated_error.abs() - paired.ellipsoid_error.abs()
paired = pd.concat([paired[paired.group == g].sort_values("gt_volume_ml") for g in cohorts[:2]])
assert len(paired)==manual.flag_relative.sum()
paired.drop(columns="ID").to_csv(out/"figure_4_cases.csv",index=False)
paired[["group", "gt_volume_ml", "ellipsoid_error", "automated_error", "change"]].to_csv(
    out / "figure_4_errors.csv", index=False)

# %%
n = len(paired)
fig, ax = plt.subplots(figsize=(12.7, 2.8+n*.28))
fig.subplots_adjust(left=.01,right=.99,bottom=.09,top=.89)
ax.set(xlim=(-102,204),ylim=(-.6,n))
ax.axis("off")
categories = ["<0.10", "0.10–<0.15", "0.15–<0.20", "≥0.20"]
positions = [84,111,138]
ax.text(111,n+1.7,"PSAD category (ng/mL²)",ha="center",weight="bold",fontsize=9)
ax.plot([71,151],[n+1.45]*2,color="black",lw=.5,clip_on=False)
titles = ["Cohort","Reference\nvolume (mL)","Signed volume error (mL)","Change in absolute\nerror (mL)",
          "Reference","Ellipsoid","Automated","PSAD ≥0.15\nng/mL²","Recorded\ncsPCa"]
for x,title in zip([-94,-72,-5,56,*positions,165,192],titles):
    ax.text(x,n+.35,title,ha="center",va="bottom",fontsize=8,weight="bold")
for y in [n,-.6]:
    ax.axhline(y,color="black",lw=.75)
step = max(5,5*np.ceil(paired[["ellipsoid_error","automated_error"]].abs().to_numpy().max()/25))
scale = 9/step
for k in range(-5,6):
    ax.vlines(9*k,-.6,n,color="black" if k==0 else ".87",lw=.6)
    ax.text(9*k,-1,f"{k*step:.0f}",ha="center",va="top",fontsize=8)
for i,row in enumerate(paired.itertuples()):
    y = n-1-i
    if i==0 or row.group!=paired.iloc[i-1].group:
        ax.text(-101,y,row.group,va="center",fontsize=8)
        if i:
            ax.axhline(y+.5,color="black",lw=.45)
    ax.text(-72,y,f"{row.gt_volume_ml:.1f}",ha="center",va="center",fontsize=8)
    ax.plot([scale*row.ellipsoid_error,scale*row.automated_error],[y,y],color=".35",lw=1)
    ax.plot(scale*row.ellipsoid_error,y,"o",mec="black",mfc="white",ms=5,label="Manual ellipsoid" if not i else None)
    ax.plot(scale*row.automated_error,y,"^",color="black",ms=5,label="Automated segmentation" if not i else None)
    ax.text(56,y,f"{row.change:+.2f}",ha="center",va="center",fontsize=8,weight="bold" if row.change>0 else "normal")
    labels, threshold = ["NA"]*3, "NA"
    if row.psad_evaluable:
        e, a, r = np.digitize([row.clinical_psad, row.nnunet274_psad, row.gt_psad], [.10, .15, .20])
        labels = [categories[k] for k in [r, e, a]]
        before, after = ["Yes" if v >= .15 else "No" for v in (row.clinical_psad, row.nnunet274_psad)]
        threshold = after if before == after else f"{before} → {after}"
        if row.pirads_3:
            threshold += "†"
    for x, label in zip(positions, labels):
        ax.text(x, y, label, ha="center", va="center", fontsize=8,
                weight="bold" if label != labels[0] else "normal")
    outcome = "NA"
    if row.outcome_known:
        positive = float(row.outcome) >= 2 if row.group == "ProstateX" else {"Y": True, "N": False}[row.outcome]
        outcome = "Positive" if positive else "Negative"
    ax.text(165, y, threshold, ha="center", va="center", fontsize=8)
    ax.text(192, y, outcome, ha="center", va="center", fontsize=8)
fig.legend(loc="lower center",ncol=2,frameon=False)
for ext in ["png","pdf"]:
    fig.savefig(out/f"figure_4.{ext}",dpi=600,bbox_inches="tight")
plt.show()
