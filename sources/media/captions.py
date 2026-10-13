"""Provisional scientific identifiers for control-free video previews."""

import numpy as np


def annotate_frame(rgba, frame, mode):
    """Add panel identifiers and snapped AP without altering the source array."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(rgba)
    width, height = image.size
    font = ImageFont.load_default(size=max(12, round(height / 45)))
    draw = ImageDraw.Draw(image)
    ap = f"AP {frame.ap_um / 1000:+.2f} mm"
    panels = [
        (16, "Recorded channels and pooled regional means", f"{frame.label} | {ap}")
    ]
    if mode == "sweep":
        panels = [
            (16, "Recorded channels", f"LF RMS | {ap} | opacity: slice proximity"),
            (width // 2 + 16, "Predicted LF RMS", f"Learned prediction | {ap}"),
        ]
    elif mode != "features":
        raise ValueError("unknown caption mode")
    for x, title, subtitle in panels:
        for row, text in enumerate((title, subtitle)):
            y = 12 + row * (font.size + 7)
            bounds = draw.textbbox((x, y), text, font=font)
            draw.rectangle(
                (bounds[0] - 4, bounds[1] - 4, bounds[2] + 4, bounds[3] + 4),
                fill=(255, 255, 255, 255),
            )
            draw.text((x, y), text, font=font, fill=(35, 35, 35, 255))
    return np.array(image, copy=True)
