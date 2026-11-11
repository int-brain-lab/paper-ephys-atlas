"""Compose branded scientific labels only in the reserved white canvas."""

import numpy as np

from .presentation import (
    CYAN,
    FOOTER_HEIGHT_720,
    HEADER_HEIGHT_720,
    NAVY,
    OUTER_INSET_720,
    WHITE,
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

    def text(x, y, label, size=16, bold=False, anchor="lt", numeric=False):
        draw.text(
            (round(x), round(y * scale)),
            label,
            font=font(size * scale, bold),
            fill=NAVY,
            anchor=anchor,
            features=["tnum"] if numeric else None,
        )

    text(inset, 20, "Ephys Atlas")
    text(inset, 48, frame.label if mode == "features" else "LF RMS", 32, True)
    # Pin the baseline, rather than the changing string's ink top: rounded
    # digits have overshoots that otherwise shift even the static AP/mm glyphs.
    # A fixed reference preserves the established position for ordinary digits.
    ap = f"AP {frame.ap_um / 1000:+.2f} mm".replace("-", "−")
    reference_top = font(16 * scale).getbbox(
        "AP +0.00 mm", anchor="ls", features=["tnum"]
    )[1]
    baseline = 29 - reference_top / scale
    text(image.width - 125 * scale, baseline, ap, anchor="rs", numeric=True)
    mark = logo(round(60 * scale))
    image.paste(mark, (round(image.width - 100 * scale), round(20 * scale)), mark)

    if mode == "features":
        y = round(122 * scale)
        radius = max(1, round(3 * scale))
        draw.ellipse(
            (round(inset) - radius, y - radius, round(inset) + radius, y + radius),
            fill=CYAN,
        )
        text(inset + 12 * scale, 114, "Points: recorded channels")
        x = inset + 250 * scale
        draw.rectangle(
            (round(x), y - radius, round(x + 6 * scale), y + radius),
            outline=CYAN,
            width=max(1, round(scale)),
        )
        text(x + 16 * scale, 114, "Plane: pooled bilateral regional means")
    else:
        plots = layout["plots"] if layout else {}
        left = plots.get("scene", {}).get("x", inset)
        right = plots.get("prediction", {}).get("x", image.width / 2 + 12 * scale)
        text(left, 104, "Recorded channels", 20, True)
        text(right, 104, "Predicted LF RMS", 20, True)
        text(left, 140, "Plane: pooled bilateral regional means")
        text(right, 140, "Learned spatial prediction")
        if layout is not None:
            footer = round(image.height - FOOTER_HEIGHT_720 * scale)
            draw.rectangle((0, footer, image.width - 1, image.height - 1), fill=WHITE)
            text(
                inset,
                image.height / scale - 38,
                "Point opacity indicates slice proximity, not uncertainty",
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
    regular = font(16 * scale)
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
    # Keep the feature and its exact unit horizontal in the compact gutter.
    feature, unit = title.rsplit(" (", 1)
    title_x = round(x - 8 * scale)
    if mode == "sweep":
        draw.text(
            (title_x, round(y - 80 * scale)),
            "Shared scale",
            font=regular,
            fill=NAVY,
            anchor="lt",
        )
    draw.text(
        (title_x, round(y - 56 * scale)), feature, font=regular, fill=NAVY, anchor="lt"
    )
    draw.text(
        (title_x, round(y - 32 * scale)),
        "(" + unit,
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
