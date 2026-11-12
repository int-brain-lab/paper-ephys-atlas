"""The raw snippets supplementary figure -- destriped raw AP-band snippets in five brain regions (olfactory bulb, HPC, CB, pons, cortex).

One panel per insertion: voltage (channels x time) of a short destriped snippet over the whole probe (384 channels). A
side strip shows the Beryl region of every channel, in Allen colours (as in the talk slide). Raw data are streamed through ONE and the
destriped blocks are cached to disk (before the display low-pass) so only the first run needs the network.
Writes `raw_snippets.pdf` / `.png` under RESULTS_DIR/figures; the channel table is downloaded under DATA_DIR if missing.
"""
# %%
from pathlib import Path

import ephysatlas.data
import ibl_style.style
import ibl_style.utils
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal
from brainbox.io.spikeglx import Streamer
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR
from iblatlas.regions import BrainRegions
from ibldsp.voltage import destripe
from one.api import ONE

FEATURES_VINTAGE = "2026_W42"
PROJECT = "ea_active"
CHANNELS_FILE = DATA_DIR.joinpath(PROJECT, FEATURES_VINTAGE, "agg_full", "channels.pqt")
CACHE_DIR = DATA_DIR.joinpath("raw_snippets")  # destriped blocks
MM = ibl_style.utils.MM_TO_INCH
FIG_W, FIG_H = 200, 98  # mm, double-column
FIGURES_DIR = RESULTS_DIR.joinpath("figures")

T_PAD, T_SHOW = 0.5, 0.02  # s of filter warm-up before the window, s displayed
LP_ORDER, LP_FC = 4, 6000.0  # Butterworth low-pass applied after destriping (zero-phase), Hz
LIM_UV = None  # common colour limit (uV); None -> median over probes of the 99th percentile of |V|
ROOT_ID = 997  # Allen id of `root` (no region)
MIN_LABEL_UM = 250  # region segments shorter than this are drawn in the strip but not labelled
# panel: (label, pid, snippet start time in s)
PROBES = [
    ("Olfactory bulb", "6638cfb3-3831-4fc2-9327-194b76cf22e1", 600.0),
    ("Hippocampus", "1e104bf4-7a24-4624-a5b2-c2c8289c0de7", 3424.0),
    ("Cerebellum", "d7ec0892-0a6c-4f4f-9d8f-72083692af5c", 600.0),
    ("Pons", "5d570bf6-a4c6-4bf1-a14b-2c878c84ef0e", 2948.0),
    ("Cortex", "749cb2b7-e57e-4453-a794-f6230e4d0226", 843.0),
]

# %% load the destriped blocks (cached): T_PAD s of warm-up + T_SHOW s, all 384 channels
br = BrainRegions()
one = None
if not CHANNELS_FILE.exists():
    one = ONE(base_url="https://alyx.internationalbrainlab.org")
    ephysatlas.data.download_tables(DATA_DIR, label=FEATURES_VINTAGE, project=PROJECT, one=one)
channels = pd.read_parquet(CHANNELS_FILE)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
destriped = {}
for label, pid, t0 in PROBES:
    cache_file = CACHE_DIR.joinpath(f"{pid}_t{int(t0)}_destriped.npz")
    if not cache_file.exists():
        one = one or ONE(base_url="https://alyx.internationalbrainlab.org")
        sr = Streamer(pid=pid, one=one, typ="ap")
        raw = sr[int((t0 - T_PAD) * sr.fs) : int((t0 + T_SHOW) * sr.fs), : -sr.nsync].T  # (nc, ns) volts
        des = destripe(raw, fs=sr.fs, h=sr.geometry, neuropixel_version=sr.major_version)
        np.savez(cache_file, des=des.astype(np.float32), fs=sr.fs)
    destriped[pid] = dict(np.load(cache_file))

# %% low-pass (zero-phase) then crop the warm-up; channels sorted by depth, in uV
snips, chans = {}, {}
for label, pid, t0 in PROBES:
    fs = float(destriped[pid]["fs"])
    sos = scipy.signal.butter(LP_ORDER, LP_FC, btype="lowpass", fs=fs, output="sos")
    lp = scipy.signal.sosfiltfilt(sos, destriped[pid]["des"], axis=1)[:, int(T_PAD * fs) :][:, : int(T_SHOW * fs)]
    chans[pid] = channels.loc[pid].sort_values(["axial_um", "lateral_um"])
    snips[pid] = lp[chans[pid].rawInd.values] * 1e6
lim = LIM_UV or float(np.median([np.percentile(np.abs(v), 99) for v in snips.values()]))
print(f"common colour limit: +-{lim:.0f} uV")

# %% figure: panels placed in mm from the top-left corner, ibl_style paper style
ibl_style.style.figure_style()
X0, Y0, IMG_W, IMG_H, STRIP_W, PITCH = 10, 8, 28, 66, 2.5, 38  # mm
fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))


def axes_mm(x, y, w, h):
    """Axes at (x, y, w, h) mm, measured from the figure's top-left corner."""
    return fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H])


for i, (label, pid, _) in enumerate(PROBES):
    x = X0 + i * PITCH
    ax, sax = axes_mm(x, Y0, IMG_W, IMG_H), axes_mm(x + IMG_W + 0.8, Y0, STRIP_W, IMG_H)
    ch = chans[pid]
    depth = [0, ch.axial_um.max() / 1e3]
    im = ax.imshow(snips[pid], aspect="auto", cmap="gray", vmin=-lim, vmax=lim, extent=[0, T_SHOW * 1e3, *depth], origin="lower", interpolation="none")
    ax.set(xticks=[0, T_SHOW * 1e3], xlim=(0, T_SHOW * 1e3), ylim=depth, xlabel="Time (ms)")
    ax.set_title(label, pad=2)
    # histology strip: Beryl region of each channel in Allen colours
    # Beryl region of each channel; regions absent from Beryl (e.g. pons proper `P`) fall back to their Allen region
    beryl_ids = br.remap(ch.atlas_id.values, source_map="Allen", target_map="Beryl")
    beryl = br.get(np.where((beryl_ids == ROOT_ID) & (ch.atlas_id.values != ROOT_ID), ch.atlas_id.values, beryl_ids))
    sax.imshow(beryl.rgb[:, None, :3] / 255, aspect="auto", extent=[0, 1, *depth], origin="lower", interpolation="none")
    seg = (beryl.acronym != np.roll(beryl.acronym, 1)).cumsum()
    segs = pd.DataFrame({"y": ch.axial_um.values, "name": beryl.acronym, "seg": seg}).groupby("seg").agg(
        y=("y", "mean"), n=("y", "size"), name=("name", "first")
    )
    for _, r in segs[segs.n * 10 >= MIN_LABEL_UM].iterrows():  # 2 channels per 20 um row -> 10 um / channel
        if r["name"] not in ("root", "void"):
            sax.text(1.25, r.y / 1e3, r["name"], va="center", fontsize=4.5, clip_on=False)
    sax.set_axis_off()
    sax.set_zorder(10)
    if i:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("Depth along probe (mm)")
# one colorbar shared by all panels
cax = axes_mm(FIG_W / 2 - 20, 87, 40, 2.5)
cb = fig.colorbar(im, cax=cax, orientation="horizontal", label=f"Destriped voltage, low-passed {LP_FC / 1e3:.0f} kHz (µV)")
cb.outline.set_linewidth(0.5)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIGURES_DIR.joinpath(f"{Path(__file__).stem}.{ext}"), dpi=600)
plt.close(fig)
