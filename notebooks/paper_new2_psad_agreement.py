# %% [markdown]
# # Figure A1. PSAD classification against manual planimetry
# Compare both estimates in the same patients, regardless of screening status.
# Use unrounded PSAD (ng/mL²) and include each cut point in the upper category.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(p for p in (start, *start.parents) if (p / "paper_new2.md").is_file())
out = root / "results/paper_new2"
cases = pd.read_csv(out / "case_audit.csv")
columns = ["gt_psad", "clinical_psad", "nnunet274_psad"]
labels = ["<0.10", "0.10–<0.15", "0.15–<0.20", "≥0.20"]
matrices = {}

# %% [markdown]
# Rows represent manual planimetry. Below the diagonal, the estimate is lower.
# Verify lower, exact and higher counts and paired changes against Table A1.

# %%
table = pd.read_csv(out/"table_A1.csv")
for cohort,name in [("prostatex","ProstateX"),("toronto_manual","JDMI")]:
    rows = table[table.group.eq(name)]
    expected = list(rows[["lower","exact","higher"]].itertuples(index=False,name=None))
    changes = rows[["gain","loss"]].iloc[0].tolist()
    sample = cases.loc[(cases.cohort == cohort) & cases.psad_evaluable, columns]
    assert np.isfinite(sample.to_numpy()).all()
    ref, clinical, automated = np.digitize(sample.to_numpy().T, [0.10, 0.15, 0.20])
    assert ((clinical != ref) & (automated == ref)).sum() == changes[0]
    assert ((clinical == ref) & (automated != ref)).sum() == changes[1]
    for method, estimate, check in zip(["Ellipsoid", "Automated"], [clinical, automated], expected):
        counts = np.bincount(4 * ref + estimate, minlength=16).reshape(4, 4)
        assert (np.tril(counts, -1).sum(), counts.trace(), np.triu(counts, 1).sum()) == check
        matrices[name, method] = counts
        print(name, method, counts.trace(), "/", counts.sum())

# %% [markdown]
# Each row sums to 100% before rounding. A common shading scale allows
# comparisons between methods even when reference category sizes differ.

# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 8.4))
fig.subplots_adjust(left=.15, right=.99, top=.94, bottom=.09, hspace=.40, wspace=.10)
for i, (ax, ((name, method), counts)) in enumerate(zip(axes.flat, matrices.items())):
    pct = 100 * counts / counts.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(pct.sum(axis=1),100)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_title(f"{'ABCD'[i]}   {name} · {method} (n = {counts.sum()})",
                 loc="left", weight="bold", fontsize=12, pad=10)
    ax.set_xticks(range(4), labels, fontsize=10)
    ax.set_yticks(range(4), labels, fontsize=10)
    ax.tick_params(length=0, pad=6, labelleft=i % 2 == 0)
    ax.spines[:].set_visible(False)
    for boundary in [.5, 1.5, 2.5]:
        ax.axhline(boundary, color="white", lw=1.5)
        ax.axvline(boundary, color="white", lw=1.5)
    for (r, c), n in np.ndenumerate(counts):
        value = pct[r, c]
        color = "white" if value >= 65 else "#12263a"
        ax.text(c, r-.13, str(n), ha="center", va="center", color=color, weight="bold", fontsize=13)
        ax.text(c, r+.16, f"{value:.1f}%", ha="center", va="center", color=color, fontsize=10)
fig.supylabel("PSAD by manual planimetry (ng/mL²)", x=.009, fontsize=12)
fig.supxlabel("Estimated PSAD (ng/mL²)", y=.014, fontsize=12)
for ext in ("png", "pdf"):
    fig.savefig(out / f"figure_A1.{ext}", dpi=300, bbox_inches="tight")
plt.show()
