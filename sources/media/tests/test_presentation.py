"""Portable bundled typography and authentic branding assets."""

from hashlib import sha256

from media.presentation import ASSET_ROOT, asset_receipt, font, logo


def test_bundled_inter_faces_and_tabular_digits():
    regular, bold = font(32), font(32, True)
    assert regular.getname() == ("Inter", "Regular")
    assert bold.getname() == ("Inter", "SemiBold")
    assert regular.getlength("111111", features=["tnum"]) == regular.getlength(
        "888888", features=["tnum"]
    )
    assert regular.getmask("−").getbbox() is not None


def test_logo_preserves_original_aspect_and_brand_colors():
    import numpy as np

    mark = logo(120)
    assert mark.size == (120, 104)
    pixels = np.array(mark)
    assert pixels[..., 3].min() == 0
    # The supplied wordmark has both cyan and magenta ink.
    assert (
        (pixels[..., 0] > 180)
        & (pixels[..., 2] > 100)
        & (pixels[..., 1] < 100)
        & (pixels[..., 3] > 200)
    ).any()
    assert (
        (pixels[..., 0] < 30)
        & (pixels[..., 1] > 120)
        & (pixels[..., 2] > 170)
        & (pixels[..., 3] > 200)
    ).any()


def test_asset_receipt_covers_sources_fonts_and_notices():
    receipt = {entry["path"]: entry["sha256"] for entry in asset_receipt()}
    for name in (
        "fonts/Inter-Regular.otf",
        "fonts/Inter-SemiBold.otf",
        "fonts/INTER-COPYRIGHT.txt",
        "fonts/APACHE-2.0.txt",
        "brand/ibl-core-logo.svg",
        "brand/ibl-core-logo.png",
        "PROVENANCE.txt",
    ):
        assert (
            receipt["assets/" + name]
            == sha256((ASSET_ROOT / name).read_bytes()).hexdigest()
        )
