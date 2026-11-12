"""Shared scientific-canvas geometry, bundled typography and brand assets."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

WHITE = (255, 255, 255, 255)
NAVY = (0, 77, 137, 255)
CYAN = (0, 159, 215, 255)
HEADER_HEIGHT_720 = 148
FOOTER_HEIGHT_720 = 32
OUTER_INSET_720 = 28
ASSET_ROOT = Path(__file__).with_name("assets")


@lru_cache(maxsize=32)
def font(size_px, bold=False):
    """Load Ubuntu Sans: condensed headings and regular-width measurement labels."""
    from PIL import ImageFont, features

    if not features.check_feature("raqm"):
        raise RuntimeError("Tabular labels require Pillow with RAQM support")
    face = ImageFont.truetype(
        str(ASSET_ROOT / "fonts" / "UbuntuSans-VF.ttf"), max(1, round(size_px))
    )
    face.set_variation_by_name("Condensed SemiBold" if bold else "Regular")
    return face


@lru_cache(maxsize=16)
def brand_font(size_px):
    """Use the bundled Ubuntu Sans Condensed SemiBold named instance."""
    return font(size_px, True)


@lru_cache(maxsize=8)
def logo(width):
    """Return a proportionate raster of the original IBL Core SVG."""
    from PIL import Image

    source = Image.open(ASSET_ROOT / "brand" / "ibl-core-logo.png").convert("RGBA")
    return source.resize(
        (round(width), round(width * source.height / source.width)),
        Image.Resampling.LANCZOS,
    )


def asset_receipt():
    """Hash every bundled source, raster, font and notice for export receipts."""
    return [
        {
            "path": str(path.relative_to(ASSET_ROOT.parent)),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(ASSET_ROOT.rglob("*"))
        if path.is_file()
    ]


def text_engine_receipt():
    """Record rasterizer versions needed to reproduce the bundled font output."""
    import PIL
    from PIL import features

    return {
        "pillow": PIL.__version__,
        "freetype": features.version_module("freetype2"),
        "raqm": features.version_feature("raqm"),
        "tabular_figures": "OpenType tnum",
    }
