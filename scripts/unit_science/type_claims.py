"""Type-specific claims of the unit-level Results (the unit-level atlas text: the largest type, its
regional spike widths and its broad-spiking sub-types), for the released unit-level model.

Definitions:
- largest type: share of TRAIN units (top-down hard labels);
- regional spike widths: median model-space spike width of the type's TRAIN units per Cosmos region;
- broad-spiking sub-types: the type's sub-types whose TRAIN median width is clearly broad;
- observed share: among the type's TEST units in a region, the share in those sub-types;
- predicted share: within-type share of those sub-types in the predicted weights at the positions
  of the TEST units of the region (all TEST units; also the type's TEST units only).

Needs units.pqt of s00_build_unit_table.py.  Usage: python type_claims.py [BROAD_MS [type ...]]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from iblatlas.regions import BrainRegions

from ephys_atlas.paths import RESULTS_DIR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from _release import UNIT_MODEL_REVISION, unit_release  # noqa: E402
from _common import DATA  # noqa: E402

RELEASE_DIR = RESULTS_DIR / "releases" / "ea-encoder-unit" / f"{UNIT_MODEL_REVISION}_unit"
BROAD_MS = float(sys.argv[1]) if len(sys.argv) > 1 else 0.45  # a sub-type is broad from this width
bundle = unit_release(str(RELEASE_DIR), UNIT_MODEL_REVISION, device="cpu")
data = bundle.data
df = pd.read_parquet(DATA / "units.pqt")
assert len(df) == len(data.split) and (df.split.to_numpy() == data.split).all()
df["cos"] = BrainRegions().id2acronym(df.cosmos_id.to_numpy())
df["w"] = df.ms_spike_width_secs * 1e3
parent = np.load(RELEASE_DIR / "subtype_parent.npy")
n = len(df)
W = np.concatenate([bundle.context_model.weights(np.arange(i, min(i + 8192, n))) for i in range(0, n, 8192)])
pd.set_option("display.width", 250)

tr = df[df.split == 0]
share = tr.type.value_counts(normalize=True)
print("TRAIN units", len(tr), "largest types", share.head(5).round(4).to_dict())
print("median coupling_strength all TRAIN units", round(tr.coupling_strength.median(), 3))
rows = []
for k, g in tr.groupby("type"):
    wc = g.groupby("cos").w.median()
    nc = g.cos.value_counts()
    rows.append(dict(k=k, share=len(g) / len(tr), coupling=g.coupling_strength.median(),
                     n_cos_5pct=int((nc / nc.sum() >= 0.05).sum()), top=nc.index[0], top_share=nc.iloc[0] / nc.sum(),
                     w_iso=wc.get("Isocortex", np.nan), w_mb=wc.get("MB", np.nan), w_hb=wc.get("HB", np.nan),
                     n_iso=nc.get("Isocortex", 0), n_mb=nc.get("MB", 0), n_hb=nc.get("HB", 0)))
T = pd.DataFrame(rows).set_index("k")
T["iso_minus_mb"] = T.w_iso - T.w_mb
print(T.sort_values("share", ascending=False).round(3).to_string())


def example(k):
    g = tr[tr.type == k]
    print(f"\n=== T{k}: {len(g)} TRAIN units ({len(g) / len(tr):.1%}); coupling median {g.coupling_strength.median():.3f}")
    print("Cosmos share", g.cos.value_counts(normalize=True).round(3).to_dict())
    print("median width per Cosmos (ms)", g.groupby("cos").w.median().round(3).to_dict())
    tab = pd.crosstab(g.subtype, g.cos)
    s = pd.DataFrame({"n": tab.sum(axis=1), "width": g.groupby("subtype").w.median(), "top": tab.idxmax(axis=1)})
    for r in ("Isocortex", "MB", "HB", "TH"):
        if r in tab:
            s[f"share_{r}"] = tab[r] / tab[r].sum()
    print(s.sort_values("width").round(3).to_string())
    broad = s.index[s.width >= BROAD_MS].to_numpy()
    print("broad sub-types (TRAIN median width >= %.2f ms):" % BROAD_MS, list(broad))
    subs = np.flatnonzero(parent == k)
    within = W[:, broad].sum(1) / W[:, subs].sum(1)
    te = df.split.to_numpy() == 2
    lab = df.type.to_numpy() == k
    for r in ("Isocortex", "MB", "HB", "TH", "CB"):
        m = te & (df.cos.to_numpy() == r)
        mt = m & lab
        if mt.sum() == 0:
            continue
        obs = np.isin(df.subtype.to_numpy()[mt], broad).mean()
        print(f"  {r:9s} TEST units {m.sum():5d}, of type {mt.sum():4d}: observed broad share {obs:.3f}; "
              f"predicted (all TEST units of region) {within[m].mean():.3f}, (TEST units of the type) {within[mt].mean():.3f}; "
              f"TEST width median of type {df.w[mt].median():.3f}")


largest = int(share.index[0])
example(largest)
for k in sys.argv[2:]:
    example(int(k))
