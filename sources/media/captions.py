"""Fixed-position scientific identifiers in a reserved, control-free header."""

import numpy as np


def annotate_frame(rgba, frame, mode, layout=None):
    """Compose direct title cuts without touching any native scene pixels."""
    from PIL import Image, ImageDraw, ImageFont

    from .renderer import TITLE_HEIGHT_720

    if mode not in ("features", "sweep"):
        raise ValueError("unknown caption mode")
    image = Image.fromarray(rgba)
    width, height = image.size
    scale = height / 720
    header = round(TITLE_HEIGHT_720 * scale)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width - 1, header - 1), fill=(255, 255, 255, 255))

    def text(x, y, label, size, bold=False):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
            size=max(10, round(size * scale)),
        )
        draw.text(
            (round(x), round(y * scale)),
            label,
            font=font,
            fill=(35, 35, 35, 255),
            anchor="lt",
        )

    text(16 * scale, 12, frame.label if mode == "features" else "LF RMS", 30, True)
    text(width - 235 * scale, 20, f"AP {frame.ap_um / 1000:+.2f} mm", 18)
    if mode == "features":
        text(
            16 * scale, 58, "Recorded channels and pooled bilateral regional means", 16
        )
    else:
        text(16 * scale, 50, "Measured channels", 20, True)
        text(width // 2 + 16 * scale, 50, "Predicted LF RMS", 20, True)
        text(16 * scale, 78, "Opacity: slice proximity (not uncertainty)", 14)
        text(width // 2 + 16 * scale, 78, "Learned prediction", 14)
    if scale != 1:
        if layout is None:
            raise ValueError(
                "scaled capture requires actual native layout for colorbar text"
            )
        compose_colorbar_text(image, frame, layout)
    return np.array(image, copy=True)


def compose_colorbar_text(image, frame, layout):
    """Replace only native fixed-size text/ticks; never resize pixels or the LUT ramp.

    The audited native API hardcodes 12/16px fonts. Draw exact labels at target
    resolution in the reserved gutter, anchored to the actual native viewport.
    """
    from PIL import Image, ImageDraw, ImageFont
    from .renderer import scale_labels

    scale = image.height / 720
    rect = layout["plots"].get("prediction", layout["plots"]["scene"])
    ramp_right = round(rect["x"] + rect["width"] + 32 * scale)
    top, height = rect["y"], rect["height"]
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (ramp_right, round(96 * scale), image.width - 1, image.height - 1), fill="white"
    )
    values, labels, title = scale_labels(frame)
    font = ImageFont.truetype("DejaVuSans.ttf", round(12 * scale))
    for value, label in zip(values, labels):
        y = top + height * (1 - (value - values[0]) / (values[-1] - values[0]))
        draw.line(
            (ramp_right, round(y), ramp_right + round(6 * scale), round(y)),
            fill=(35, 35, 35),
            width=max(1, round(scale)),
        )
        draw.text(
            (ramp_right + round(12 * scale), round(y)),
            label,
            font=font,
            fill=(35, 35, 35),
            anchor="lm",
        )
    # Fixed worst-label lane: title never moves when a feature changes.
    # Digits have equal advance; minus/decimal are narrower. This fixed
    # upper bound is calculated from every feature, not the current labels.
    lane = font.getlength("0" * layout["colorbar_label_characters"])
    title_font = ImageFont.truetype("DejaVuSans.ttf", round(16 * scale))
    box = title_font.getbbox(title)
    pad = max(1, round(scale))
    tile = Image.new(
        "RGBA",
        (box[2] - box[0] + 2 * pad, box[3] - box[1] + 2 * pad),
        (255, 255, 255, 0),
    )
    ImageDraw.Draw(tile).text(
        (pad - box[0], pad - box[1]), title, font=title_font, fill=(35, 35, 35, 255)
    )
    tile = tile.transpose(Image.Transpose.ROTATE_90)
    x = round(ramp_right + 12 * scale + lane + 8 * scale)
    image.paste(tile, (x, round(top + height / 2 - tile.height / 2)), tile)
