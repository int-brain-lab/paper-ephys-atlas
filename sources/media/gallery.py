"""Export white-background scientific reference sheets without loading Datoviz."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .controller import DemoController, FEATURES, LABELS, scalar_rgba
from .data import load_bundle, sha256

DEFAULT_AP_UM = (1000.0, -1200.0, -3500.0)


@dataclass(frozen=True)
class ReferenceSlice:
    representation: str
    feature: str
    requested_ap_um: float
    ap_um: float
    rgba: np.ndarray
    corners_um: np.ndarray
    color_range: tuple[float, float]

    @property
    def extent_mm(self):
        corners = self.corners_um
        return (
            float(corners[:, 0].min()) / 1000,
            float(corners[:, 0].max()) / 1000,
            float(corners[:, 2].min()) / 1000,
            float(corners[:, 2].max()) / 1000,
        )


def reference_slices(data, ap_um=DEFAULT_AP_UM):
    """Use the apps' exact shared slice colors and voxel-center conventions."""
    positions = tuple(float(ap) for ap in ap_um)
    if not positions or not np.isfinite(positions).all():
        raise ValueError("reference AP positions must be a nonempty finite list")
    controller = DemoController(data)
    low, high = controller.ap_bounds_um
    if any(ap < low or ap > high for ap in positions):
        raise ValueError(f"reference AP must be within [{low}, {high}] um")
    slices = []
    for ap in positions:
        for feature in FEATURES:
            controller.set_state(mode="features", feature=feature, ap_um=ap)
            frame = controller.frame()
            slices.append(
                ReferenceSlice(
                    "regional",
                    feature,
                    ap,
                    frame.ap_um,
                    frame.slice_rgba,
                    frame.plane_corners_um,
                    tuple(frame.color_range),
                )
            )
        controller.set_state(mode="sweep", feature="rms_lf", ap_um=ap)
        frame = controller.frame()
        slices.append(
            ReferenceSlice(
                "predicted",
                "rms_lf",
                ap,
                frame.ap_um,
                frame.slice_rgba,
                frame.plane_corners_um,
                tuple(frame.color_range),
            )
        )
    keys = [(item.representation, item.feature, item.ap_um) for item in slices]
    if len(set(keys)) != len(keys):
        raise ValueError("requested AP positions snap to duplicate voxel centers")
    return slices


def white_rgb(rgba):
    """Composite the prepared pixels on white without recoloring valid samples."""
    rgba = np.asarray(rgba, dtype=np.uint8)
    alpha = rgba[..., 3:4].astype(np.float64) / 255
    return np.floor(rgba[..., :3] * alpha + 255 * (1 - alpha) + 0.5).astype(np.uint8)


def _stem(item):
    sign = "p" if item.ap_um >= 0 else "m"
    position = format(abs(item.ap_um), ".6f").rstrip("0").rstrip(".").replace(".", "_")
    return f"{item.representation}_{item.feature}_ap_{sign}{position}"


def _draw_slice(ax, item):
    ax.imshow(
        white_rgb(item.rgba),
        origin="upper",
        extent=item.extent_mm,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xlabel("ML (mm)", fontsize=9)
    ax.set_ylabel("DV (mm)", fontsize=9)
    ax.tick_params(labelsize=8, colors="#59616b", length=3)
    for spine in ax.spines.values():
        spine.set_color("#d5d9dd")
    ax.set_title(f"AP {item.ap_um / 1000:+.2f} mm", fontsize=11, pad=9)


def _colorbar(ax, data, feature):
    low, high = data.ranges[feature]
    display_scale, unit = (
        (1e6, "µV") if feature == "spike_amplitude" else (1, "dB rel. V")
    )
    values = np.linspace(low, high, 1024)
    ramp = scalar_rgba(values, data.palette, (low, high))[None, ...]
    ax.imshow(
        ramp,
        extent=(low * display_scale, high * display_scale, 0, 1),
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_yticks([])
    ax.tick_params(labelsize=9, length=3, colors="#59616b")
    ax.set_xlabel(f"{LABELS[feature]} ({unit})", fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _sheet(data, items, output, *, regional, dpi):
    # Agg is a CPU raster backend; never depend on a desktop display or OpenGL.
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    # Keep captions readable for a single slice, and wrap longer AP selections.
    rows = (len(items) + 2) // 3
    cols = 3
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": "#252b33",
            "axes.labelcolor": "#59616b",
        }
    ):
        height = 3.55 * rows + 2.0
        fig = plt.figure(figsize=(4.3 * cols, height), dpi=dpi)
        grid = fig.add_gridspec(
            rows + 1,
            cols,
            height_ratios=[1] * rows + [0.095],
            left=0.065,
            right=0.975,
            top=1 - (1.65 if regional else 1.15) / height,
            bottom=0.15,
            hspace=0.48,
            wspace=0.27,
        )
        for i, item in enumerate(items):
            ax = fig.add_subplot(grid[i // cols, i % cols])
            _draw_slice(ax, item)
            if regional and i < cols:
                ax.text(
                    0.5,
                    1.23,
                    LABELS[item.feature],
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=13,
                    weight="bold",
                )
        if regional:
            for col, feature in enumerate(FEATURES):
                _colorbar(fig.add_subplot(grid[-1, col]), data, feature)
            title = "Channel features summarized by region"
            explanation = "Published whole-region means · pooled bilateral observations"
        else:
            _colorbar(fig.add_subplot(grid[-1, :]), data, "rms_lf")
            title = "Predicted LF RMS coronal slices"
            explanation = "Learned spatial predictions · same numeric colors as recorded-channel LF RMS"
        fig.suptitle(
            title,
            x=0.065,
            y=1 - 0.2 / height,
            ha="left",
            va="top",
            fontsize=19,
            weight="bold",
        )
        fig.text(
            0.065,
            1 - 0.64 / height,
            explanation,
            va="top",
            fontsize=11,
            color="#59616b",
        )
        fig.text(
            0.065,
            0.027,
            "W39 development inputs · color limits: channel q05–q95; extremes saturated · white: outside or missing",
            fontsize=9,
            color="#59616b",
        )
        fig.savefig(
            output, dpi=dpi, facecolor="white", metadata={"Description": explanation}
        )
        plt.close(fig)


def export_gallery(data, directory, *, ap_um=DEFAULT_AP_UM, dpi=150, bundle_path=None):
    from PIL import Image

    if not isinstance(dpi, int) or not 50 <= dpi <= 600:
        raise ValueError("gallery DPI must be an integer between 50 and 600")
    slices = reference_slices(data, ap_um)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for item in slices:
        path = directory / f"{_stem(item)}.png"
        Image.fromarray(white_rgb(item.rgba)).save(path)
        records.append(
            {
                "path": path.name,
                "sha256": sha256(path),
                "representation": item.representation,
                "feature": item.feature,
                "requested_ap_um": item.requested_ap_um,
                "ap_um": item.ap_um,
                "shape": list(item.rgba.shape[:2]),
                "extent_mm": item.extent_mm,
                "color_range": item.color_range,
                "masked_pixels": int(np.count_nonzero(item.rgba[..., 3] == 0)),
            }
        )
    regional = [item for item in slices if item.representation == "regional"]
    predicted = [item for item in slices if item.representation == "predicted"]
    sheets = []
    for name, items, is_regional in (
        ("regional-features.png", regional, True),
        ("predicted-lf-slices.png", predicted, False),
    ):
        path = directory / name
        _sheet(data, items, path, regional=is_regional, dpi=dpi)
        sheets.append({"path": name, "sha256": sha256(path)})
    import matplotlib
    import PIL

    report = {
        "schema": "ephys-atlas-reference-gallery-v1",
        "gpu_rendering": False,
        "purpose": "Scientific slice references; no 3D or transparency acceptance",
        "bundle_sha256": sha256(bundle_path) if bundle_path is not None else None,
        "gallery_code_sha256": sha256(__file__),
        "release": data.provenance.get("release"),
        "provenance": data.provenance,
        "source_unit": {
            "rms_lf": "dB rel. V",
            "rms_ap": "dB rel. V",
            "spike_amplitude": "V",
        },
        "amplitude_colorbar_unit": "µV (labels only; scalar colors remain in V)",
        "dependencies": {
            "matplotlib": matplotlib.__version__,
            "pillow": PIL.__version__,
        },
        "slices": records,
        "sheets": sheets,
    }
    path = directory / "gallery.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, default=Path("build/media/w39/manifest.json")
    )
    parser.add_argument("--output", type=Path, default=Path("build/media/gallery"))
    parser.add_argument("--ap-um", nargs="+", type=float, default=DEFAULT_AP_UM)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    try:
        bundle = args.bundle / "manifest.json" if args.bundle.is_dir() else args.bundle
        print(
            export_gallery(
                load_bundle(bundle),
                args.output,
                ap_um=args.ap_um,
                dpi=args.dpi,
                bundle_path=bundle,
            )
        )
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Gallery export failed: {error}\n")


if __name__ == "__main__":
    main()
