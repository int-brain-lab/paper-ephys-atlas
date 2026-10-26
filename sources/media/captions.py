"""Fixed-position scientific identifiers in a reserved, control-free header."""

import numpy as np


def annotate_frame(rgba, frame, mode):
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
    return np.array(image, copy=True)
