"""Compose branded scientific labels only in the reserved white canvas."""

import numpy as np

from .presentation import (
    CYAN,
    FOOTER_HEIGHT_720,
    HEADER_HEIGHT_720,
    NAVY,
    OUTER_INSET_720,
    WHITE,
    brand_font,
    font,
    logo,
)


def annotate_frame(rgba, frame, mode, layout=None):
    """Add presentation text without resampling or painting scientific pixels.

    Production captures supply actual native ``plots`` and ramp-only ``legend``
    rectangles. The layout-free path supports small CPU previews and adds only
    the reserved header. All coordinates use a 720px-height design scale.
    """
    from PIL import Image, ImageDraw

    if mode not in ("features", "sweep"):
        raise ValueError("unknown caption mode")
    image = Image.fromarray(rgba)
    scale = image.height / 720
    header = round(HEADER_HEIGHT_720 * scale)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width - 1, header - 1), fill=WHITE)
    inset = OUTER_INSET_720 * scale

    def text(x, y, label, size=24, bold=False, anchor="lt", numeric=False, fill=NAVY):
        draw.text(
            (round(x), round(y * scale)),
            label,
            font=font(size * scale, bold),
            fill=fill,
            anchor=anchor,
            features=["tnum"] if numeric else None,
        )

    mark = logo(round(100 * scale))
    image.paste(mark, (round(inset), round(12 * scale)), mark)
    draw.text(
        (round(inset + 124 * scale), round(38 * scale)),
        "Ephys Atlas",
        font=brand_font(40 * scale),
        fill=CYAN,
        anchor="lt",
    )

    plots = layout["plots"] if layout else {}
    scene = plots.get("scene", {"x": inset, "width": image.width - 232 * scale})
    center = scene["x"] + scene["width"] / 2
    label = frame.label if mode == "features" else "LF RMS"
    if mode == "sweep":
        prediction = plots.get(
            "prediction", {"x": image.width / 2 + 12 * scale, "width": scene["width"]}
        )
        title_center = (scene["x"] + prediction["x"] + prediction["width"]) / 2
    else:
        title_center = center
    text(title_center, 104 if mode == "features" else 76, label, 36, True, anchor="mt")

    if mode == "sweep":
        prediction_center = prediction["x"] + prediction["width"] / 2
        text(center, 116, "Recorded", 26, True, anchor="mt")
        text(prediction_center, 116, "Predicted", 26, True, anchor="mt")
        ap = f"AP {frame.ap_um / 1000:+.2f} mm".replace("-", "−")
        if layout is not None:
            footer = round(image.height - FOOTER_HEIGHT_720 * scale)
            draw.rectangle((0, footer, image.width - 1, image.height - 1), fill=WHITE)
            # Fixed baseline and tabular figures prevent digit-dependent jitter.
            text(
                prediction_center,
                (prediction["y"] + prediction["height"]) / scale + 52,
                ap,
                26,
                anchor="ms",
                numeric=True,
            )
    if layout is not None:
        compose_colorbar_text(image, frame, layout, mode)
    return np.array(image, copy=True)


def compose_colorbar_text(image, frame, layout, mode=None):
    """Label the explicit native vertical LUT ramp, preserving every ramp pixel."""
    from PIL import ImageDraw
    from .renderer import scale_labels

    rect = layout["legend"]
    scale = image.height / 720
    x, y, width, height = (rect[k] for k in ("x", "y", "width", "height"))
    values, labels, title = scale_labels(frame)
    draw = ImageDraw.Draw(image)
    regular = font(22 * scale)
    # Remove native fixed-size text from the reserved gutter, in four
    # partitions around the untouched LUT ramp. Never repaint plot pixels.
    plot_right = max(r["x"] + r["width"] for r in layout["plots"].values())
    gutter = round(max(plot_right + 8 * scale, x - 16 * scale))
    top = round(HEADER_HEIGHT_720 * scale)
    bottom = round(image.height - FOOTER_HEIGHT_720 * scale)
    if gutter > x or y < top or y + height > bottom:
        raise ValueError("legend ramp must lie in the reserved presentation gutter")
    partitions = (
        (gutter, top, image.width, y),
        (gutter, y + height, image.width, bottom),
        (gutter, y, x, y + height),
        (x + width, y, image.width, y + height),
    )
    for x0, y0, x1, y1 in partitions:
        if x1 > x0 and y1 > y0:
            draw.rectangle(
                (round(x0), round(y0), round(x1) - 1, round(y1) - 1), fill=WHITE
            )
    # Only the unit is needed here; the feature already heads the brain.
    unit = title.rsplit(" (", 1)[1].removesuffix(")")
    draw.text(
        (round(x - 8 * scale), round(y - 36 * scale)),
        unit,
        font=regular,
        fill=NAVY,
        anchor="lt",
    )
    for value, label in zip(values, labels):
        tick_y = y + (height - 1) * (1 - (value - values[0]) / (values[-1] - values[0]))
        edge = round(x + width)
        draw.line(
            (edge, round(tick_y), edge + round(4 * scale), round(tick_y)),
            fill=NAVY,
            width=max(1, round(scale)),
        )
        draw.text(
            (edge + round(10 * scale), round(tick_y)),
            label,
            font=regular,
            fill=NAVY,
            anchor="lm",
            features=["tnum"],
        )
