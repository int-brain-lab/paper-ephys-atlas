"""The website supplementary figure: snapshots of the ElectRA website (https://ephys-atlas.iblcore.org).

a: the whole interface, with the recorded spike-band RMS of the channels averaged by Beryl region, four regions
selected (VISp, CA1, LP, CP) and their distributions compared. b: the datasets that can be loaded, including a
local dataset. c-i: the same coronal section (AP -2.0 mm) in seven views: the predicted electrophysiological
volume, its boundaries, the spike-sorted units, the Brain-Wide Map, gene expression (AGEA), cell classes (MERFISH)
and lipids. j: the four selected regions in 3D.

Every snapshot is a link of the website (its state is in the URL), captured by a headless Chrome
(_headless_chrome.py: Chrome must be installed). The PNGs and the links are kept under SNAPSHOT_DIR, with the
build of the website they show, so the figure is composed again without the network; set RECAPTURE to take them
again from the live website. The cursor guides of the sections and the controls of the 3D view are hidden, and the
Data menu is shown whole (STYLE); nothing else is changed. In the figure, the empty margins of the single views and
the empty gap before their colour bars are cut. Writes `website_snapshots.pdf` / `.png` under RESULTS_DIR/figures.
"""
# %%
import datetime
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import matplotlib.pyplot as plt
import numpy as np
from _panel_labels import panel_label, place_panel_labels
from ephys_atlas.paths import RESULTS_DIR
from PIL import Image

# --- user-editable settings ---------------------------------------------------------------------
SITE = "https://ephys-atlas.iblcore.org/app/"
SNAPSHOT_DIR = RESULTS_DIR.joinpath("figures", "website_snapshots")  # PNGs, links and website build
FIGURES_DIR = RESULTS_DIR.joinpath("figures")
RECAPTURE = False  # True: take every snapshot again from the live website; or a list of SNAPSHOTS keys
AP_UM = -2000  # coronal section of panels c-j
SELECTED = {"VISp": -385, "CA1": -382, "LP": -218, "CP": -672}  # signed Allen ids: negative = left hemisphere
MM = 1 / 25.4
FIG_W = 180  # mm
DPI = 450  # resolution of the snapshots in the figure
# -------------------------------------------------------------------------------------------------

EPHYS = dict(project="ephys-atlas", edition="ibl-review-20261113-v5")
GENOMICS = dict(project="genomics", edition="ibl-review-20261007-v1")
CURSOR = f"-2500,{AP_UM},-3000"  # ML, AP, DV in um; only AP matters for the coronal views
CHANNELS = dict(dataset="ephys_atlas_channels", release="2026_W42-ibl-review-20261113-v1", **EPHYS)
SECTION = dict(max="coronal", cursor=CURSOR)  # one coronal view, filling the window

# key: (panel title, website state, kind). kind: "app" = the whole window, "menu" = the open Data menu,
# "slice" = the maximized coronal view, "scene" = the maximized 3D view.
SNAPSHOTS = {
    "interface": ("", dict(**CHANNELS, parcel="beryl", selected=",".join(map(str, SELECTED.values()))), "app"),
    "datasets": ("", dict(**CHANNELS, parcel="beryl"), "menu"),
    "volume": (
        "Predicted spike-band RMS",
        dict(dataset="ephys_atlas_volumes", release="2026_W46-ibl-review-20261113-v1", **EPHYS, feature="rms_ap",
             repr="volume", **SECTION),
        "slice",
    ),
    "edges": (
        "Electrophysiological boundaries",
        dict(dataset="ephys_atlas_edges", release="2026_W46-edges-ibl-review-20261113-v1", **EPHYS,
             feature="ephys_edges", repr="volume", **SECTION),
        "slice",
    ),
    "units": (
        "Unit firing rate",
        dict(dataset="ephys_atlas_clusters", release="sha256-9b5e55215b306f26-ibl-review-20260908-v1", **EPHYS,
             feature="firing_rate", parcel="beryl", **SECTION),
        "slice",
    ),
    "bwm": (
        "Stimulus decoding (Brain-Wide Map)",
        dict(dataset="brainwide_map", release="legacy-v1-1d908bea-ibl-review-20260908-v1", project="brainwide-map",
             edition="ibl-review-20260908-v1", feature="stimulus_decoding_effect", parcel="beryl", **SECTION),
        "slice",
    ),
    "agea": (
        r"$\mathit{Pvalb}$ expression (AGEA)",
        dict(dataset="agea", release="agea-processed-20260917-v3", **GENOMICS, feature="experiment-79556738",
             repr="volume", **SECTION),
        "slice",
    ),
    "merfish": (
        "Thalamic glutamatergic cells (MERFISH)",
        dict(dataset="merfish_class", release="class-processed-all-3b4a73f-ibl-review-20261007-v1", **GENOMICS,
             feature="type-18", repr="volume", **SECTION),
        "slice",
    ),
    "lipids": (
        "Lipid HexCer 42:2;O2",
        dict(dataset="lipids", release="lba-2025-3b4a73f-ibl-review-20261007-v1", project="lipidome",
             edition="ibl-review-20261007-v1", feature="lipid-000-hexcer-42-2-o2", repr="volume", **SECTION),
        "slice",
    ),
    "scene": (
        "Selected regions in 3D",
        dict(**CHANNELS, parcel="beryl", selected=",".join(map(str, SELECTED.values())), secondary="brain-3d",
             max="secondary"),
        "scene",
    ),
}
# Window (CSS px) and device pixels per CSS pixel. The whole interface needs 1600 px for its wide layout. The
# coronal views are taken in a small (phone-layout) window at a high scale, so that their colour-bar labels stay
# legible; the 3D view loads only in a wider layout.
WINDOW = {"app": (1600, 1000), "menu": (1600, 1000), "slice": (720, 620), "scene": (1100, 900)}
SCALE = {"app": 2, "menu": 2, "slice": 3, "scene": 2}

TOUR_SEEN = "localStorage.setItem('ibl-ephys-atlas:help-tour-seen:v1', 'seen')"  # no welcome tour
READY = (  # the slice views and every panel have loaded
    "!/Loading|Updating|Downloading|Preparing/.test(document.body.innerText)"
    " && [...document.querySelectorAll('section.view-frame')].every(f => f.dataset.state === 'ready')"
)
READY_SCENE = (  # the 3D view has loaded (the hidden panels report loading until they are shown)
    "document.querySelector('.secondary-view__scene3d-overlay')?.dataset.state === 'ready'"
    " && document.querySelector('.secondary-view__scene3d-host canvas')?.getBoundingClientRect().width > 0"
)
STYLE = {  # CSS added before a snapshot
    "slice": "line[data-source-axis] { display: none !important; }",  # the cursor guides
    "menu": ".context-menu__panel { max-height: none !important; }",  # the whole list, without scrolling
    "scene": ".secondary-view__scene3d-controls, .secondary-view__scene3d-notice { display: none !important; }",
}
CROP = {
    "menu": "div.context-menu__panel[data-open='true']",
    "slice": "section.view-frame[data-maximized='true'] .view-frame__viewport",
    "scene": "section.secondary-view[data-maximized='true'] .secondary-view__scene3d-host",
}


def link(state: dict) -> str:
    return SITE + "?" + urlencode({"v": 4, **state})


def _add_style(chrome, css: str):
    chrome.evaluate(f"(() => {{ const s = document.createElement('style'); s.textContent = {json.dumps(css)};"
                    " document.head.appendChild(s); return true; })()")


def capture(keys) -> None:
    """Take the snapshots ``keys`` from the live website into SNAPSHOT_DIR."""
    from _headless_chrome import HeadlessChrome

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    index_file = SNAPSHOT_DIR.joinpath("snapshots.json")
    index = json.loads(index_file.read_text()) if index_file.exists() else {}
    with HeadlessChrome() as chrome:
        chrome.on_new_document(TOUR_SEEN)
        for key in keys:
            _, state, kind = SNAPSHOTS[key]
            width, height = WINDOW[kind]
            chrome.open(link(state), width=width, height=height, scale=SCALE[kind])
            chrome.wait_until(READY_SCENE if kind == "scene" else READY)
            if kind in STYLE:
                _add_style(chrome, STYLE[kind])
            if kind == "app":  # open the comparison of the selected regions
                chrome.evaluate("document.querySelector('button.analysis-panel__toggle').click()")
                time.sleep(1)
                chrome.wait_until(READY)
            elif kind == "menu":
                chrome.evaluate("document.querySelector('button[aria-label^=\"Data:\"]').click()")
                chrome.wait_until(f"!!document.querySelector({json.dumps(CROP['menu'])})")
            time.sleep(2)
            png = chrome.stable_screenshot(clip=chrome.rect(CROP[kind]) if kind in CROP else None)
            SNAPSHOT_DIR.joinpath(f"{key}.png").write_bytes(png)
            build = chrome.evaluate("[...document.scripts].map(s => s.src).find(s => s.includes('/builds/')) || ''")
            index[key] = {
                "url": link(state),
                "shown_url": chrome.evaluate("location.href"),
                "website_build": build.split("/builds/")[-1].split("/")[0],
                "captured": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "window_css_px": [width, height],
                "device_scale": SCALE[kind],
            }
            print(f"{key}: {index[key]['shown_url']}")
            index_file.write_text(json.dumps(index, indent=2))


def trimmed(image: np.ndarray, tol: int = 12, pad: float = 0.03) -> np.ndarray:
    """``image`` without the margins of the uniform background colour of its corners (``pad`` of its size kept)."""
    background = np.median(np.stack([image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]]), axis=0)
    content = np.abs(image[..., :3].astype(int) - background[:3]).max(axis=-1) > tol
    rows, cols = np.flatnonzero(content.any(axis=1)), np.flatnonzero(content.any(axis=0))
    pad = round(pad * max(rows[-1] - rows[0], cols[-1] - cols[0]))
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, image.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, image.shape[1])
    return image[r0:r1, c0:c1]


def closed_gap(image: np.ndarray, tol: int = 12, keep: float = 0.04) -> np.ndarray:
    """``image`` with its widest run of background columns (between a view and its colour bar) narrowed to
    ``keep`` of the image width."""
    background = np.median(np.stack([image[0, 0], image[0, -1], image[-1, 0], image[-1, -1]]), axis=0)
    empty = ~(np.abs(image[..., :3].astype(int) - background[:3]).max(axis=-1) > tol).any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[0, empty.astype(int), 0]))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if a > 0 and b < image.shape[1]]  # interior runs
    if not runs:
        return image
    a, b = max(runs, key=lambda r: r[1] - r[0])
    n_keep = round(keep * image.shape[1])
    if b - a <= n_keep:
        return image
    return np.concatenate([image[:, : a + n_keep // 2], image[:, b - (n_keep - n_keep // 2) :]], axis=1)


def snapshot(key: str) -> Image.Image:
    """The snapshot ``key``; a single view without the border of its frame, its empty margins and the gap
    before its colour bar."""
    image = Image.open(SNAPSHOT_DIR.joinpath(f"{key}.png")).convert("RGB")
    if SNAPSHOTS[key][2] in ("slice", "scene"):
        edge = 2 * SCALE[SNAPSHOTS[key][2]]  # the 1-2 CSS px border of the view frame
        array = np.asarray(image)[edge:-edge, edge:-edge]
        image = Image.fromarray(trimmed(closed_gap(trimmed(array))))
    return image


def fitted(image: Image.Image, width_mm: float, height_mm: float = np.inf) -> np.ndarray:
    """``image`` resampled to DPI at the largest size within ``width_mm`` x ``height_mm``."""
    mm = min(width_mm / image.width, height_mm / image.height)  # mm per image pixel
    size = (round(image.width * mm * MM * DPI), round(image.height * mm * MM * DPI))
    return np.asarray(image.resize(size, Image.LANCZOS))


# %% snapshots: taken from the website once, then read from disk
again = list(SNAPSHOTS) if RECAPTURE is True else list(RECAPTURE or [])
missing = [key for key in SNAPSHOTS if key in again or not SNAPSHOT_DIR.joinpath(f"{key}.png").exists()]
if missing:
    capture(missing)

# %% figure: a and b on top, c-j below (two rows of four views)
GAP = 3.0  # mm between panels
TITLE_H = 3.0  # mm above a view, for its title
ROW_GAP = 5.0  # mm between the two rows of views, for the panel labels
TILE_W = (FIG_W - 3 * GAP) / 4
tile_keys = [key for key in SNAPSHOTS if SNAPSHOTS[key][2] in ("slice", "scene")]
views = {key: snapshot(key) for key in tile_keys}
# the height of the widest coronal view at TILE_W; the 3D view fits in the same box
tile_h = min(TILE_W * v.height / v.width for k, v in views.items() if SNAPSHOTS[k][2] == "slice")
app, menu = snapshot("interface"), snapshot("datasets")
# a and b share one height; their widths fill the row
top_h = (FIG_W - GAP) / (app.width / app.height + menu.width / menu.height)
app_w, menu_w = top_h * app.width / app.height, top_h * menu.width / menu.height
y_tiles = 5.0 + top_h + ROW_GAP
FIG_H = y_tiles + 2 * (TITLE_H + tile_h) + ROW_GAP + 0.5

plt.rcParams.update({"font.family": "Arial", "font.size": 6, "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"})
fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))


def axes_mm(x, y, w, h):
    """Axes at ``x``, ``y`` (mm from the top left) of ``w`` x ``h`` mm."""
    ax = fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H])
    ax.set_axis_off()
    return ax


ax_a = axes_mm(0, 5.0, app_w, top_h)
ax_a.imshow(fitted(app, app_w), interpolation="none", aspect="auto")
panel_label(ax_a, "a")
ax_b = axes_mm(app_w + GAP, 5.0, menu_w, top_h)
ax_b.imshow(fitted(menu, menu_w), interpolation="none", aspect="auto")
panel_label(ax_b, "b")

for i, (key, label) in enumerate(zip(tile_keys, "cdefghij")):
    row, col = divmod(i, 4)
    im = fitted(views[key], TILE_W, tile_h)
    h, w = np.array(im.shape[:2]) / (MM * DPI)  # mm
    y0 = y_tiles + row * (TITLE_H + tile_h + ROW_GAP) + TITLE_H
    ax = axes_mm(col * (TILE_W + GAP) + (TILE_W - w) / 2, y0 + (tile_h - h) / 2, w, h)
    ax.imshow(im, interpolation="none", aspect="auto")
    ax_title = axes_mm(col * (TILE_W + GAP), y0 - TITLE_H, TILE_W, TITLE_H)
    ax_title.text(0.5, 0.15, SNAPSHOTS[key][0], ha="center", va="bottom", fontsize=6, transform=ax_title.transAxes)
    panel_label([ax_title, ax], label)

place_panel_labels(fig)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
for ext, dpi in (("pdf", DPI), ("png", 200)):
    fig.savefig(FIGURES_DIR.joinpath(f"{Path(__file__).stem}.{ext}"), dpi=dpi)
print(f"{FIGURES_DIR.joinpath(Path(__file__).stem)}.pdf: {FIG_W} x {FIG_H:.0f} mm")
