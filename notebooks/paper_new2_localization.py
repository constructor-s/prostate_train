# %% [markdown]
# # Figure B1. Localization on axial T2-weighted MRI
# Illustrative examples from the main PI-CAI and PCNN cohorts. Screened
# flagged cases and cases with <3 mL absolute disagreement, looking for
# central and markedly lateral predictions. Selected visually after checking
# adjacent slices. These examples cannot establish segmentation accuracy.
# Indices are zero-based in the original NIfTI grid.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(p for p in (start, *start.parents) if (p / "paper_new2.md").is_file())
out = root / "results/paper_new2"
images = root / "data/raw/zenodo/picai/record-6624726/images_nii"
paths = pd.read_csv(out/"public_case_audit.csv").set_index("ID").prediction
audit = pd.read_csv(out / "case_audit.csv").set_index("ID")
examples = [
    ("A", "Main PI-CAI", "10007_1000007", 10),
    ("B", "PCNN", "10168_1000171", 11),
    ("C", "PCNN", "10967_1000986", 13),
]

# %% [markdown]
# Verify physical geometry, whole-gland volume and cohort membership.
# Compute field dimensions from the full pixel grid and in-plane spacing.
# LPS voxel directions display patient right on the viewer's left.

# %%
panels = []
for letter, site, key, z in examples:
    case = audit.loc[f"picai_{key}"]
    assert case.cohort == ("picai_RUMC" if letter == "A" else "picai_PCNN")
    image = nib.load(images / key.split("_")[0] / f"{key}_t2w.nii.gz")
    mask = nib.load(root / paths.loc[case.name])

    assert image.shape == mask.shape and nib.aff2axcodes(image.affine) == ("L", "P", "S")
    np.testing.assert_allclose(image.affine, mask.affine, atol=1e-4)
    spacing = nib.affines.voxel_sizes(image.affine)
    width, height = spacing[:2] * image.shape[:2]
    pred = np.asarray(mask.dataobj)
    assert set(np.unique(pred)) == {0, 1}
    volume = pred.sum() * spacing.prod() / 1000
    np.testing.assert_allclose(volume, case.nnunet274_volume_ml, atol=.01)
    assert z == pred.sum(axis=(0, 1)).argmax()
    print(letter, key, z, spacing, width, height, volume, case.flag_relative)
    panels.append((letter, site, width, height, np.asarray(image.dataobj[:, :, z]).T,
                   pred[:, :, z].T))

# %% [markdown]
# Use the 6.5-inch text width of a Letter page with one-inch margins.
# Remove only zero padding. Labels retain original field dimensions.
# Window each slice at its original 99.9th percentile.

# %%
fig = plt.figure(figsize=(6.5, 2.1), facecolor="white")
scale = 6.36 / sum(p[2] for p in panels)
left = .02
for letter, site, w, h, plane, contour in panels:
    center = left + w * scale / 2
    rows = np.flatnonzero(np.any((plane != 0) | (contour != 0), axis=1))
    keep = slice(rows[0], rows[-1] + 1)
    shown = h * len(plane[keep]) / len(plane)
    ax = fig.add_axes([left / 6.5, (1.05 - shown * scale / 2) / 2.1,
                       w * scale / 6.5, shown * scale / 2.1])
    ax.imshow(plane[keep], cmap="gray", vmin=0, vmax=np.percentile(plane, 99.9),
              aspect=h * plane.shape[1] / (w * plane.shape[0]))
    ax.contour(contour[keep], levels=[.5], colors=["#ffb52e"], linewidths=.75)
    ax.set_axis_off()
    fig.text(center / 6.5, .944, f"{letter}   {site}", ha="center", va="center",
             weight="bold", fontsize=9)
    fig.text(center / 6.5, .056, f"{w:.0f} × {h:.0f} mm", ha="center",
             va="center", fontsize=8.5)
    left += w * scale + .05
for ext in ("png", "pdf"):
    fig.savefig(out / f"figure_B1.{ext}", dpi=600)
plt.show()
