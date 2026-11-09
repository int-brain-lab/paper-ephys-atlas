"""The dataset summary figure, panels a and b: where the neurons were recorded, as a 3D render of
the brain and as three orthogonal projections.

Positions are Allen CCF micrometres in (AP, DV, ML) order, as ``AllenAtlas.xyz2ccf`` returns them
(voxel i at i * 25 um), and the brain is ``AllenAtlas.label`` at 25 um. Hemisphere is ignored in
the paper, so the neurons are mirrored onto the left hemisphere and only the left half of the
brain is drawn. The mirror is the annotation's own plane of symmetry, between ML voxels 227 and
228 of 456 (ML = 5687.5 um; 99.5% of the brain mask agrees with its mirror image there), so a
mirrored neuron lands where its anatomical counterpart is and keeps the color of the region it was
recorded in. iblatlas's midline (ML = 5695 um, ``ALLEN_CCF_MIDLINE_ML_UM``, the plane of
``mirror_xyz_to_left`` and of the models) is 7.5 um lateral of it; bregma (ML = 5739 um) is
51.5 um lateral: mirroring about bregma would move each right-hemisphere neuron 103 um medially of
its counterpart, out of the region it is colored by for 6% of them.

A neuron's position is that of its peak channel, so neurons of one channel coincide; each is moved
by a fixed random offset of s.d. ``JITTER_UM`` in each axis, and reflected back if it crosses the
midline, so that they are seen as separate points.

The 3D render (pyvista / VTK, offscreen) draws each neuron as a small Phong-shaded sphere inside
"Fresnel glass": a brain surface that is nearly clear where it faces the camera and denser toward
grazing angles, so the outline and the visible folds carry its shape. The glass is composited in
numpy from separately rendered layers (spheres, surface coverage, surface facing) so that only the
surface nearest the camera is tinted: VTK's own transparency stacks the layers of every fold and
darkens it.
"""

from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

RES_UM = 25.0  # AllenAtlas voxel size; the masks and the surface assume it
MIDLINE_ML_UM = 5687.5  # CCF plane of symmetry of the annotation
SURFACE_VERSION = 1  # in the surface cache file name; bump when brain_surface changes
JITTER_UM = 30.0
JITTER_SEED = 0
SPHERE_RADIUS_UM = 20.0  # larger spheres let the cortex, nearest the camera, hide the deep regions
# Fresnel glass: opacity FACE where the surface faces the camera, rising to FACE + RIM edge-on as
# (1 - |n.v|) ** POWER, mixed toward TINT
FACE, RIM, POWER, TINT = 0.04, 0.60, 2.2, "#363C47"
# Camera: direction from the brain center (front-left-above), distance and up vector, in (AP, DV,
# ML) um; DV is negative upward and AP negative anterior.
CENTER_UM = np.array([6600.0, 4000.0, 5700.0])
CAMERA = (np.array([-0.38, -0.50, -0.80]), 36000.0, (0, -1, 0))
VIEW_ANGLE = 22.0
RENDER_SIZE = (2400, 1800)  # pixels

# Projections: (horizontal axis, vertical axis, projected axis) of each view
VIEWS = {"Sagittal": ("ap", "dv", "ml"), "Coronal": ("ml", "dv", "ap"), "Horizontal": ("ap", "ml", "dv")}
AXIS = {"ap": 0, "dv": 1, "ml": 2}
ORIENTATION = {"ap": ("A", "P"), "dv": ("D", "V"), "ml": ("L", "M")}


# -----------------------------------------------------------------------------
# Positions and the brain volume
# -----------------------------------------------------------------------------

def _fold_left(ml_um):
    return MIDLINE_ML_UM - np.abs(ml_um - MIDLINE_ML_UM)


def neuron_positions_um(xyz_m, brain_atlas, *, jitter_um=JITTER_UM, seed=JITTER_SEED):
    """CCF (AP, DV, ML) um of neurons at IBL xyz (m), on the left hemisphere, jittered for display."""
    xyz_m = np.asarray(xyz_m, dtype=float)
    if not np.isfinite(xyz_m).all():
        raise ValueError(f"{int((~np.isfinite(xyz_m).all(axis=1)).sum())} neurons have no position")
    ccf = brain_atlas.xyz2ccf(xyz_m, ccf_order="apdvml", mode="clip")
    ccf[:, 2] = _fold_left(ccf[:, 2])
    # One fixed draw per neuron, scaled by jitter_um: a different jitter moves each neuron along the
    # same direction.
    ccf = ccf + jitter_um * np.random.default_rng(seed).standard_normal(ccf.shape)
    ccf[:, 2] = _fold_left(ccf[:, 2])
    return ccf


def brain_mask(brain_atlas) -> np.ndarray:
    """Voxels inside the brain, indexed [ap, dv, ml] (``label`` is [ap, ml, dv]; 0 is void)."""
    if float(brain_atlas.res_um) != RES_UM:
        raise ValueError(f"The dataset summary figure's brain needs the {RES_UM:g} um atlas, not {brain_atlas.res_um} um")
    return np.ascontiguousarray((np.asarray(brain_atlas.label) != 0).transpose(0, 2, 1))


# -----------------------------------------------------------------------------
# 3D render
# -----------------------------------------------------------------------------

def brain_surface(brain_atlas, cache_path=None):
    """Outer surface of the brain, by marching cubes on the 25 um annotation.

    Fissures and folds (~150 um) are closed so the shell has no overlapping sheets, and cavities
    (ventricles) filled so only the outer surface is drawn. On shallow slopes (the dorsal cortex)
    each one-voxel step spreads into a wide terrace, so the mask is blurred by 75 um and the
    full-resolution mesh low-pass filtered (Taubin, which does not shrink it) before decimation.
    The volume enclosed is unchanged by the smoothing (510 mm3). A cached surface is used as is:
    after changing any of this, bump SURFACE_VERSION, which is in the cache's file name.
    """
    import pyvista as pv

    if cache_path is not None and Path(cache_path).exists():
        return pv.read(cache_path)
    from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter
    from skimage.measure import marching_cubes

    m = binary_closing(np.pad(brain_mask(brain_atlas), 8), iterations=6)[8:-8, 8:-8, 8:-8]
    m = gaussian_filter(binary_fill_holes(m).astype(np.float32), 3.0)
    v, faces, _, _ = marching_cubes(np.pad(m, 2), 0.5, step_size=1)
    surf = pv.PolyData((v - 2) * RES_UM, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
    surf = surf.smooth_taubin(n_iter=300, pass_band=0.02)
    surf = surf.decimate(0.7).smooth_taubin(n_iter=40).compute_normals()
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        surf.save(cache_path)
    return surf


def _camera_position():
    d, dist, _ = CAMERA
    return CENTER_UM + dist * d / np.linalg.norm(d)


def _shot(add, *, bg="white", lighting=None, size=RENDER_SIZE):
    """Render whatever ``add(plotter)`` adds, from CAMERA; RGB floats in [0, 1]."""
    import pyvista as pv

    p = pv.Plotter(off_screen=True, window_size=size, lighting=lighting)
    p.set_background(bg)
    add(p)
    p.camera.position = tuple(_camera_position())
    p.camera.focal_point = tuple(CENTER_UM)
    p.camera.up = CAMERA[2]
    p.camera.view_angle = VIEW_ANGLE
    p.enable_anti_aliasing("ssaa")
    img = p.screenshot(None, return_img=True)[..., :3] / 255.0
    p.close()
    return img


def _lum(img):
    return img @ np.array([0.2126, 0.7152, 0.0722])


def _add_spheres(p, xyz_um, colors, radius_um):
    """Every neuron as a sphere, smooth (Phong) shaded with a white highlight. A key light at the
    camera's upper left and a weak head-on fill give each sphere a lit and a shaded side."""
    import pyvista as pv

    p.add_light(pv.Light(position=(-0.6, 0.9, 1.0), light_type="camera light", intensity=0.85))
    p.add_light(pv.Light(light_type="headlight", intensity=0.35))
    pts = pv.PolyData(np.asarray(xyz_um, dtype=np.float32))
    pts["rgb"] = (np.array([to_rgb(c) for c in colors]) * 255).astype(np.uint8)
    spheres = pts.glyph(geom=pv.Sphere(radius=radius_um, theta_resolution=10, phi_resolution=10),
                        scale=False, orient=False)
    actor = p.add_mesh(spheres, scalars="rgb", rgb=True, smooth_shading=True, ambient=0.35,
                       diffuse=0.75, specular=0.5, specular_power=40)
    actor.prop.specular_color = "white"  # pyvista otherwise sets it to the mesh color


def _coverage(surf):
    """Fraction of each pixel covered by the surface (anti-aliased at the outline)."""
    return 1 - _lum(_shot(lambda p: p.add_mesh(surf, color="black", lighting=False)))


def _facing(surf):
    """Per-pixel 1 - |n.v| of the nearest surface: 0 where it faces the camera, 1 at grazing
    angles. Computed per vertex for the fixed camera and interpolated by the rasterizer."""
    v = surf.points - _camera_position()
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    s = surf.copy()
    s["f"] = 1 - np.abs(np.einsum("ij,ij->i", s.point_normals, v))
    return _lum(_shot(lambda p: p.add_mesh(s, scalars="f", cmap="gray", clim=[0, 1], lighting=False,
                                           show_scalar_bar=False), bg="black"))


def render_neurons_3d(xyz_um, colors, surface, *, radius_um=SPHERE_RADIUS_UM, pad=30):
    """The neurons as spheres in the Fresnel-glass brain, seen from CAMERA; RGB uint8, cropped to
    the brain plus ``pad`` pixels."""
    spheres = _shot(lambda p: _add_spheres(p, xyz_um, colors, radius_um))
    coverage = _coverage(surface)
    a = (coverage * (FACE + RIM * _facing(surface) ** POWER))[..., None]
    img = np.clip(spheres * (1 - a) + a * np.array(to_rgb(TINT)), 0, 1)
    ys, xs = np.where(coverage > 0.01)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    return (img[y0:y1, x0:x1] * 255).astype(np.uint8)


# -----------------------------------------------------------------------------
# Projections
# -----------------------------------------------------------------------------

def _view_mask(mask, view):
    """Silhouette of ``mask`` [ap, dv, ml] in ``view``, as [vertical, horizontal]."""
    h, v, p = VIEWS[view]
    s = mask.any(axis=AXIS[p])  # the remaining axes, in ap, dv, ml order
    rest = [a for a in ("ap", "dv", "ml") if a != p]
    return s if rest == [v, h] else s.T


def draw_projections(fig, rect_in, *, xyz_um, colors, brain_atlas, legend, page_in,
                     pad_um=150.0, gap_in=0.06, title_in=0.13):
    """Sagittal, coronal and horizontal projections of the left hemisphere at one scale, with a
    2 mm scale bar and a color legend, in the box ``rect_in`` = (x, y, width) inches from the top
    left of a page of size ``page_in`` = (width, height) inches. ``legend`` is a list of (label,
    color). Returns the axes, by view."""
    W, H = page_in
    x, y, w = rect_in
    mask = brain_mask(brain_atlas)
    mask[:, :, int(np.ceil(MIDLINE_ML_UM / RES_UM)):] = False  # keeps ML voxels 0-227
    masks = {view: _view_mask(mask, view) for view in VIEWS}

    def extent(view):  # x0, x1, y_bottom, y_top in um; voxel i is centered at i * RES_UM
        ys, xs = np.where(masks[view])
        half = RES_UM / 2
        return (xs.min() * RES_UM - half - pad_um, xs.max() * RES_UM + half + pad_um,
                ys.max() * RES_UM + half + pad_um, ys.min() * RES_UM - half - pad_um)

    ex = {view: extent(view) for view in VIEWS}
    span = {view: (e[1] - e[0], e[2] - e[3]) for view, e in ex.items()}
    s = (w - gap_in) / (span["Sagittal"][0] + span["Coronal"][0])  # inches per um
    top_h, bottom_h = span["Sagittal"][1] * s, span["Horizontal"][1] * s
    boxes = {
        "Sagittal": (x, y + title_in, span["Sagittal"][0] * s, top_h),
        "Coronal": (x + span["Sagittal"][0] * s + gap_in, y + title_in, span["Coronal"][0] * s, top_h),
        "Horizontal": (x, y + 2 * title_in + top_h + 0.02, span["Horizontal"][0] * s, bottom_h),
    }
    colors = np.asarray([to_rgb(c) for c in colors])
    axes = {}
    for view, (bx, by, bw, bh) in boxes.items():
        ax = fig.add_axes([bx / W, 1 - (by + bh) / H, bw / W, bh / H])
        h, v, p = VIEWS[view]
        m = masks[view]
        half = RES_UM / 2
        ax.imshow(np.where(m, 1.0, np.nan), cmap="Greys", vmin=0, vmax=60, interpolation="bilinear",
                  extent=[-half, (m.shape[1] - 0.5) * RES_UM, (m.shape[0] - 0.5) * RES_UM, -half])
        ax.contour(np.arange(m.shape[1]) * RES_UM, np.arange(m.shape[0]) * RES_UM, m.astype(float), [0.5],
                   colors="0.25", linewidths=0.5)
        # Far side first, so the near side is drawn on top. With anterior to the left, dorsal up in
        # the sagittal and coronal views and lateral up in the horizontal view, the drawings are of
        # the hemisphere seen from its lateral side, from behind and from below.
        depth = xyz_um[:, AXIS[p]]
        order = np.argsort(-depth, kind="stable") if p == "ml" else np.argsort(depth, kind="stable")
        ax.scatter(xyz_um[order, AXIS[h]], xyz_um[order, AXIS[v]], s=0.08, c=colors[order], alpha=0.6,
                   linewidths=0, rasterized=True)
        e = ex[view]
        ax.set_xlim(e[0], e[1])
        ax.set_ylim(e[2], e[3])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(view, fontsize=7, loc="left", pad=2)
        # orientation letters once per axis: the sagittal view shares AP with the horizontal view
        # below it and DV with the coronal view beside it
        kw = dict(transform=ax.transAxes, fontsize=5, color="0.4")
        if view != "Sagittal":
            ax.text(0.0, -0.01, ORIENTATION[h][0], ha="left", va="top", **kw)
            ax.text(1.0, -0.01, ORIENTATION[h][1], ha="right", va="top", **kw)
            # the horizontal view's L / M go on its left, away from the coronal view's L / M
            sx, sh = (-0.01, "right") if view == "Horizontal" else (1.01, "left")
            ax.text(sx, 1.0, ORIENTATION[v][0], ha=sh, va="top", **kw)
            ax.text(sx, 0.0, ORIENTATION[v][1], ha=sh, va="bottom", **kw)
        axes[view] = ax

    # 2 mm scale bar right of the horizontal view, and the legend above it
    hx = axes["Horizontal"]
    _, x1 = hx.get_xlim()
    y0, y1 = hx.get_ylim()
    hx.plot([x1 + 900, x1 + 2900], [y0, y0], color="black", lw=1.0, clip_on=False, solid_capstyle="butt")
    hx.text(x1 + 1900, y0 - 0.05 * (y0 - y1), "2 mm", ha="center", va="bottom", fontsize=6, clip_on=False)
    lx, ly = boxes["Coronal"][0] + 0.12, boxes["Horizontal"][1] - 0.04
    for i, (label, color) in enumerate(legend):
        fig.text((lx + 0.50 * (i // 5)) / W, 1 - (ly + 0.118 * (i % 5)) / H, label, color=color,
                 fontsize=7, fontweight="bold", va="top")
    return axes
