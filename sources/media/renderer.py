"""Persistent native Datoviz scenes for the two ephys atlas prototypes.

No native library is loaded until ``run()``. A driver/GPU is required there;
CPU preparation and command-line discovery can import this module safely.
"""

from __future__ import annotations

import ctypes
import math
import time

import numpy as np


from .presentation import FOOTER_HEIGHT_720, HEADER_HEIGHT_720, OUTER_INSET_720


FEATURES = ("rms_lf", "rms_ap", "spike_amplitude")

TITLE_HEIGHT_720 = HEADER_HEIGHT_720


def design_geometry(width, height, mode):
    """Fixed scientific plot rails and a separate native LUT ramp in figure pixels."""
    scale = height / 720
    inset = OUTER_INSET_720 * scale
    legend = {
        "x": width - 148 * scale,
        "y": 196 * scale,
        "width": 16 * scale,
        "height": 400 * scale,
    }
    right = legend["x"] - 24 * scale
    available = right - inset
    gap = 24 * scale
    plot_width = (available - gap) / 2 if mode == "sweep" else available
    plot_height = (
        height
        - (HEADER_HEIGHT_720 + FOOTER_HEIGHT_720 + (100 if mode == "sweep" else 0))
        * scale
    )
    if min(plot_width, plot_height) <= 0:
        raise ValueError("capture too narrow for scientific presentation")

    def rect(x):
        return {
            "x": x,
            "y": HEADER_HEIGHT_720 * scale,
            "width": plot_width,
            "height": plot_height,
        }

    plots = {"scene": rect(inset)}
    if mode == "sweep":
        plots["prediction"] = rect(inset + plot_width + gap)
    return {"plots": plots, "legend": legend}


RENDER_PROFILES = ("legacy-preview", "shared-wboit", "plane-depth-cutout")

UV = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)


def fit_camera(points, plot, eye, *, orbit=False, clearance=40):
    """Fit every supplied point against four perspective frustum planes.

    The orbit samples all 360 integer-degree views used by the 360-frame shot.
    Support is computed from actual vertices/channels, not bounding-box corners
    or a thinned scientific population. Target and distance stay fixed thereafter.
    """
    points = np.asarray(points, dtype=np.float64)
    eye = np.asarray(eye, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.isfinite(points).all()
        or eye.shape != (3,)
        or not np.isfinite(eye).all()
        or np.linalg.norm(eye) == 0
    ):
        raise ValueError("camera fitting requires finite geometry and a nonzero eye")
    target = (points.min(axis=0) + points.max(axis=0)) / 2
    centered = points - target
    width, height = plot["width"], plot["height"]
    limit_x, limit_y = 1 - 2 * clearance / width, 1 - 2 * clearance / height
    if min(limit_x, limit_y) <= 0:
        raise ValueError("plot cannot contain camera clearance")
    tangent = math.tan(0.66 / 2)
    horizontal = tangent * width / height * limit_x
    vertical = tangent * limit_y
    direction = eye / np.linalg.norm(eye)
    supports = []
    normals = []
    for angle in range(360) if orbit else (0,):
        theta = math.radians(angle)
        c, sn = math.cos(theta), math.sin(theta)
        e = np.array(
            [
                c * direction[0] - sn * direction[1],
                sn * direction[0] + c * direction[1],
                direction[2],
            ]
        )
        right = np.cross([0, 0, 1], e)
        if np.linalg.norm(right) < 1e-10:
            raise ValueError("camera fitting requires an eye away from the up axis")
        right /= np.linalg.norm(right)
        up = np.cross(e, right)
        planes = np.array(
            [
                e + right / horizontal,
                e - right / horizontal,
                e + up / vertical,
                e - up / vertical,
            ]
        )
        support = np.einsum("ij,kj->ik", centered, planes, optimize=False).max(axis=0)
        supports.extend(support)
        normals.extend(planes)
    supports, normals = np.asarray(supports), np.asarray(normals)

    # Optimize one vertical target offset against the complete fixed orbit.
    # Bounds-center fitting alone leaves this anatomy low in the perspective
    # frame. The maximum frustum-plane support is a convex function of offset.
    def distance_at(offset):
        return float(np.max(supports - normals[:, 2] * offset))

    low, high = points[:, 2].min() - target[2], points[:, 2].max() - target[2]
    for _ in range(64):
        a, b = low + (high - low) / 3, high - (high - low) / 3
        if distance_at(a) <= distance_at(b):
            high = b
        else:
            low = a
    offset = float((low + high) / 2)
    distance = distance_at(offset)
    target[2] += offset
    return {
        "target": target.tolist(),
        "distance": distance + 0.01,
        "clearance_px": float(clearance),
        "fit": "all-vertices-and-channels-360-views"
        if orbit
        else "all-vertices-and-channels-fixed-view",
    }


def slice_quad(corners_um):
    """Return a centered quad measured in physical micrometres.

    Corners are TL, BL, TR, BR; image row zero always appears at the top.
    """
    corners = np.asarray(corners_um, dtype=np.float32)
    if corners.shape != (4, 3) or not np.isfinite(corners).all():
        raise ValueError("slice must have four finite physical corners")
    width = float(np.linalg.norm(corners[2] - corners[0]))
    height = float(np.linalg.norm(corners[1] - corners[0]))
    if min(width, height) <= 0:
        raise ValueError("slice must have four non-degenerate physical corners")
    x, y = width / 2, height / 2
    return np.array([[-x, y, 0], [-x, -y, 0], [x, y, 0], [x, -y, 0]], np.float32)


def with_opacity(rgba, opacity):
    """Scale alpha without altering the exact scalar RGB lookup colors."""
    result = np.array(rgba, dtype=np.uint8, order="C", copy=True)
    result[..., 3] = np.rint(result[..., 3].astype(float) * opacity).astype(np.uint8)
    return result


def scale_labels(frame):
    """Space ticks uniformly; amplitude labels use µV without changing scalars."""
    values = np.linspace(*frame.color_range, 5)
    factor, unit = (
        (1e6, "µV") if frame.feature == "spike_amplitude" else (1, frame.unit)
    )
    labels = [f"{value * factor:.1f}" for value in values]
    return values, labels, f"{frame.label} ({unit})"


def fixed_scale_layout(ranges):
    """One label lane/reserve for every feature, including signed µV labels.

    Native attached colorbars treat reserve_px as a minimum, not a fixed width.
    Its conservative text estimator uses 0.6 * 12px * UTF-8 byte count. Padding
    keeps the native title lane fixed too; no values or units are changed.
    """
    width = max(
        len(f"{value * (1e6 if feature == 'spike_amplitude' else 1):.1f}")
        for feature in FEATURES
        for value in np.linspace(*ranges[feature], 5)
    )
    # Gap + ramp + tick + label gap + worst label + title gap/size + slack.
    return width, max(160, math.ceil(12 + 20 + 6 + 6 + 7.2 * width + 8 + 16 + 16))


def colorbar_ramp(rgba, layout):
    """Actual native ramp ROI, excluding tick strokes at the right edge."""
    if "legend" in layout:
        x, y, w, h = (
            round(layout["legend"][key]) for key in ("x", "y", "width", "height")
        )
        return rgba[y : y + h, x : x + w]
    # Historical capture receipts retain their attached ramp geometry.
    scale = rgba.shape[0] / 720
    rect = layout["plots"].get("prediction", layout["plots"]["scene"])
    x = round(rect["x"] + rect["width"] + 12 * scale)
    y, h = round(rect["y"]), round(rect["height"])
    return rgba[y : y + h, x : x + round(20 * scale)]


def validate_layouts(layouts):
    """Fail on actual plot/frustum movement, not merely label-width changes."""
    first = layouts[0]
    for layout in layouts:
        for key in (
            "plots",
            "model_matrix",
            "projection_matrix",
            "colorbar_reserve_px",
        ):
            if layout[key] != first[key]:
                raise ValueError(f"native presentation layout changed: {key}")
        if layout.get("legend") != first.get("legend"):
            raise ValueError("native presentation layout changed: legend")
        for rect in layout["plots"].values():
            if min(rect["width"], rect["height"]) <= 0:
                raise ValueError("empty native plot")
    return first["plots"]


class MediaRenderer:
    def __init__(
        self,
        controller,
        width=1280,
        height=720,
        *,
        render_profile="legacy-preview",
        reverse_order=False,
    ):
        if render_profile not in RENDER_PROFILES:
            raise ValueError("unknown render profile")
        self.render_profile = render_profile
        self.reverse_order = bool(reverse_order)
        self.controller = controller
        self.width, self.height = int(width), int(height)
        self.presentation_scale = self.height / 720
        if min(self.width, self.height) <= 0:
            raise ValueError("window dimensions must be positive")
        self.scene = self.app = self.view = None
        self._callbacks = []
        self._arrays = {}
        self._error = None
        self._last_frame = None
        self._last_point_size = self._last_brain_opacity = self._last_plane_opacity = (
            None
        )
        self._clock_time = None
        self._last_camera = None
        self._components = []
        self._component_receipt = {}
        from .presets import load_presets

        self._visual_presets = load_presets()
        state = getattr(controller, "state", None)
        self._preset_index = next(
            (
                i
                for i, style in enumerate(self._visual_presets.values())
                if all(
                    getattr(state, key, None) == value for key, value in style.items()
                )
            ),
            -1,
        )

    @staticmethod
    def _check(status, name):
        if status != 0:
            raise RuntimeError(f"{name} failed with status {status}")

    @staticmethod
    def _required(handle, name):
        if not handle:
            raise RuntimeError(f"{name} returned no handle")
        return handle

    def _data(self, visual, key, value):
        # Own arrays for the scene lifetime even when the facade copies uploads.
        value = np.array(value, order="C", copy=True)
        value.setflags(write=False)
        self._arrays[(id(visual), key)] = value
        self._check(self.dvz.dvz_visual_set_data(visual, key, value), key)

    def _add(self, panel, visual):
        self._check(self.dvz.dvz_panel_add_visual(panel, visual, None), "add visual")
        return visual

    def _panel(self, figure, x, width, *, height=None):
        dvz = self.dvz
        desc = dvz.dvz_panel_desc()
        header = round(self.height * TITLE_HEIGHT_720 / 720)
        desc.x, desc.y, desc.width, desc.height = (
            x,
            header / self.height,
            width,
            (
                height
                if height is not None
                else self.height - header - FOOTER_HEIGHT_720 * self.presentation_scale
            )
            / self.height,
        )
        panel = self._required(dvz.dvz_panel(figure, ctypes.byref(desc)), "panel")
        self._check(
            dvz.dvz_panel_set_background_color(panel, dvz.DvzColor(255, 255, 255, 255)),
            "white background",
        )
        return panel

    def _image(self, panel, positions, pixels, *, spatial):
        from ibl_datoviz import SampledPlane, SampledPlaneVisual

        # Physical placement is explicit, never an overlay fallback. The 2-D
        # companion panel remains an image overlay in every profile.
        physical = spatial and self.render_profile != "legacy-preview"
        alpha = "mask" if self.render_profile == "plane-depth-cutout" else "wboit"
        layer = SampledPlaneVisual(
            self.dvz,
            self.scene,
            panel,
            SampledPlane.from_arrays(positions, pixels),
            transform=self.mesh.normalize_points if spatial else None,
            alpha_mode=alpha if physical else "blended",
            depth_policy="physical" if physical else "overlay",
        )
        self._components.append(layer)
        return layer

    def _fit_slice(self, positions):
        # Native fitting uses the current plot rectangle after decorations and
        # window resize. Equal XY screen scale preserves the physical shape.
        dvz = self.dvz
        desc = dvz.dvz_panel_view2d_desc()
        desc.mode = dvz.DVZ_PANEL_VIEW2D_CONTAIN
        desc.aspect = dvz.DVZ_PANEL_VIEW2D_ASPECT_EQUAL
        desc.padding = 0.04
        desc.domain_x[:] = (positions[:, 0].min(), positions[:, 0].max())
        desc.domain_y[:] = (positions[:, 1].min(), positions[:, 1].max())
        desc.has_domain_x = desc.has_domain_y = True
        self._check(
            dvz.dvz_panel_set_view2d(self.right, ctypes.byref(desc)),
            "slice equal-scale fitting",
        )

    def _set_camera(self):
        dvz = self.dvz
        state = self.controller.state
        camera = dvz.dvz_camera_desc()
        fit = getattr(self, "_camera_fit", None)
        if fit:
            target = np.asarray(fit["target"])
            direction = np.asarray(state.camera_eye) / np.linalg.norm(state.camera_eye)
            camera.view.eye[:] = target + direction * fit["distance"]
            camera.view.target[:] = target
        else:
            camera.view.eye[:] = state.camera_eye
            camera.view.target[:] = (0, 0, 0)
        # Atlas world axes are ML/AP/DV; superior is +DV.
        camera.view.up[:] = state.camera_up
        camera.projection.fov_y = 0.66
        camera.projection.near_clip, camera.projection.far_clip = 0.05, 100
        self._check(
            dvz.dvz_panel_set_camera_desc(self.left, ctypes.byref(camera)), "camera"
        )
        if getattr(self, "arcball", None):
            self._check(dvz.dvz_arcball_reset(self.arcball), "reset camera orbit")
        self._last_camera = (state.camera_eye, state.camera_up)

    def _prepare(self):
        from dataclasses import asdict

        from ibl_datoviz import (
            AtlasEnvelope,
            AtlasMesh,
            PointCollection,
            PointCollectionVisual,
        )

        dvz = self.dvz
        self.mesh = AtlasMesh.from_pack(self.controller.data.mesh_path)
        self.scene = self._required(dvz.dvz_scene(), "scene")
        figure = self._required(
            dvz.dvz_figure(self.scene, self.width, self.height, 0), "figure"
        )
        # A white figure-sized annotation panel owns the detached colorbar.
        # Native detached placements must fit inside their owning panel. Draw
        # this background first, then scientific panels on top of it.
        background = dvz.dvz_panel_desc()
        background.x = background.y = 0
        background.width = background.height = 1
        self.legend_panel = self._required(
            dvz.dvz_panel(figure, ctypes.byref(background)), "legend canvas"
        )
        self._check(
            dvz.dvz_panel_set_background_color(
                self.legend_panel, dvz.DvzColor(255, 255, 255, 255)
            ),
            "white canvas",
        )
        sweep = self.controller.state.mode == "sweep"
        self._design = design_geometry(
            self.width, self.height, "sweep" if sweep else "features"
        )

        def panel(name):
            rect = self._design["plots"][name]
            return self._panel(
                figure,
                rect["x"] / self.width,
                rect["width"] / self.width,
                height=rect["height"],
            )

        self.left = panel("scene")
        self.right = panel("prediction") if sweep else None
        self.brain = self._required(dvz.dvz_mesh(self.scene, 0), "brain mesh")
        shell_positions = getattr(self.controller.data, "brain_positions_um", None)
        if shell_positions is not None:
            metadata = self.controller.data.provenance.get("brain_envelope", {})
            self.envelope = AtlasEnvelope.from_world_arrays(
                shell_positions,
                self.controller.data.brain_normals,
                self.controller.data.brain_indices,
                self.mesh,
                reference_space=metadata.get("reference_space_id", "allen-ccf-2017"),
                variant=metadata.get("variant", "annotation-boundary"),
            )
            self.brain_positions = self.envelope.positions
            normals, indices = self.envelope.normals, self.envelope.indices
        else:
            # Legacy prepared bundles can still use the regional mesh pack.
            self.brain_positions = self.mesh.positions
            normals, indices = self.mesh.normals, self.mesh.indices
        self._camera_fit = fit_camera(
            np.concatenate(
                (
                    self.brain_positions,
                    self.mesh.normalize_points(self.controller.display_positions_um),
                )
            ),
            self._design["plots"]["scene"],
            self.controller.state.camera_eye,
            orbit=not sweep,
            clearance=12 * self.presentation_scale,
        )
        self._set_camera()
        self._data(self.brain, "position", self.brain_positions)
        self._data(self.brain, "normal", normals)
        self._check(dvz.dvz_visual_set_index_data(self.brain, indices), "mesh indices")
        self._check(
            dvz.dvz_visual_set_alpha_mode(self.brain, dvz.DVZ_ALPHA_WBOIT),
            "mesh transparency",
        )
        self._check(dvz.dvz_visual_set_depth_test(self.brain, True), "mesh depth")
        if not self.reverse_order:
            self._add(self.left, self.brain)
        frame = self.controller.frame()

        def make_points():
            self.point_layer = PointCollectionVisual(
                dvz,
                self.scene,
                self.left,
                PointCollection.from_arrays(
                    self.controller.display_positions_um,
                    frame.channel_colors,
                    sizes_px=self.controller.state.point_size_px
                    * self.presentation_scale,
                ),
                transform=self.mesh.normalize_points,
                alpha_mode="blended"
                if self.render_profile == "legacy-preview"
                else "wboit",
                depth_test=True,
            )
            self._components.append(self.point_layer)
            self.points = self.point_layer.visual

        def make_plane():
            self.plane_layer = self._image(
                self.left,
                frame.plane_corners_um,
                with_opacity(frame.slice_rgba, self.controller.state.plane_opacity),
                spatial=True,
            )

        if self.reverse_order:
            make_plane()
            make_points()
            self._add(self.left, self.brain)
        else:
            make_points()
            make_plane()
        if sweep:
            positions = slice_quad(frame.plane_corners_um)
            self._fit_slice(positions)
            self.slice_layer = self._image(
                self.right, positions, frame.slice_rgba, spatial=False
            )
        self._component_receipt = {
            "profile": self.render_profile,
            "reverse_order": self.reverse_order,
            "brain": {"alpha_mode": "wboit"},
            "points": asdict(self.point_layer.capabilities)
            | {"alpha_mode": self.point_layer.alpha_mode},
            "plane": asdict(self.plane_layer.capabilities)
            | {
                "depth_policy": self.plane_layer.depth_policy,
                "alpha_mode": self.plane_layer.alpha_mode,
            },
        }
        self._make_scale(frame)
        self.update()
        return figure

    def _make_scale(self, frame):
        dvz = self.dvz
        self._colormaps = {}
        for feature in FEATURES:
            palette = self.controller.palette_for_feature(feature)
            colors = (dvz.DvzColor * len(palette))(
                *(dvz.DvzColor(*(int(c) for c in row[:3]), 255) for row in palette)
            )
            self._colormaps[feature] = self._required(
                dvz.dvz_colormap_custom(
                    self.scene, f"ephys_{feature}".encode(), colors, len(palette)
                ),
                "colormap",
            )
        cmap = self._colormaps[frame.feature]
        desc = dvz.dvz_scale_desc()
        desc.kind = dvz.DVZ_SCALE_CONTINUOUS
        self.scale = self._required(
            dvz.dvz_scale(self.scene, ctypes.byref(desc)), "scale"
        )
        self._check(dvz.dvz_scale_set_colormap(self.scale, cmap), "scale colormap")
        desc = dvz.dvz_colorbar_desc()
        desc.anchor = dvz.DVZ_SCENE_ANCHOR_PANEL_RIGHT
        desc.orientation = dvz.DVZ_COLORBAR_ORIENTATION_VERTICAL
        desc.placement_mode = dvz.DVZ_COLORBAR_PLACEMENT_DETACHED
        self._label_width, _ = fixed_scale_layout(self.controller.data.ranges)
        scale = self.presentation_scale
        legend = self._design["legend"]
        desc.reserve_px = 0
        desc.ramp_width_px = legend["width"]
        desc.tick_length_px, desc.label_gap_px = 4 * scale, 6 * scale
        desc.placement.space = dvz.DVZ_PLACEMENT_SPACE_FIGURE
        desc.placement.horizontal_anchor = dvz.DVZ_HORIZONTAL_ANCHOR_LEFT
        desc.placement.vertical_anchor = dvz.DVZ_VERTICAL_ANCHOR_TOP
        desc.placement.offset_x_px, desc.placement.offset_y_px = (
            legend["x"],
            legend["y"],
        )
        desc.placement.width_px, desc.placement.height_px = (
            legend["width"],
            legend["height"],
        )
        # Detached colorbars do not contribute any data-dependent plot reserves.
        for panel in (self.legend_panel, self.left, self.right):
            if panel:
                margins = dvz.DvzPanelReserve(0, 0, 0, 0)
                self._check(
                    dvz.dvz_panel_set_reserve(panel, ctypes.byref(margins)),
                    "fixed scientific plot margins",
                )
        self.colorbar = self._required(
            dvz.dvz_colorbar(self.legend_panel, self.scale, ctypes.byref(desc)),
            "colorbar",
        )
        self.colorbar_desc = desc

    def update(self):
        """Update retained attributes, without recreating scene-owned resources."""
        dvz, state = self.dvz, self.controller.state
        if (state.camera_eye, state.camera_up) != self._last_camera:
            self._set_camera()
        frame = self.controller.frame()
        previous = self._last_frame
        if previous is None or previous.channel_colors is not frame.channel_colors:
            self.point_layer.update_colors(frame.channel_colors)
        if state.point_size_px != self._last_point_size:
            self.point_layer.update_sizes(state.point_size_px * self.presentation_scale)
        if state.brain_opacity != self._last_brain_opacity:
            colors = np.tile(
                np.array([170, 184, 196, round(255 * state.brain_opacity)], np.uint8),
                (len(self.brain_positions), 1),
            )
            self._data(self.brain, "color", colors)
        changed = previous is None or previous.slice_rgba is not frame.slice_rgba
        if (
            changed
            or state.plane_opacity != self._last_plane_opacity
            or previous is None
            or previous.ap_um != frame.ap_um
        ):
            from ibl_datoviz import SampledPlane

            self.plane_layer.replace(
                SampledPlane.from_arrays(
                    frame.plane_corners_um,
                    with_opacity(frame.slice_rgba, state.plane_opacity),
                )
            )
        if self.right and changed:
            self.slice_layer.update_pixels(frame.slice_rgba)
        if previous is None or previous.feature != frame.feature:
            self._check(
                dvz.dvz_scale_set_colormap(self.scale, self._colormaps[frame.feature]),
                "feature scale colormap",
            )
            self._check(
                dvz.dvz_scale_set_domain(self.scale, *frame.color_range), "scale domain"
            )
            self._check(
                dvz.dvz_scale_set_view_range(self.scale, *frame.color_range),
                "scale range",
            )
            values, labels, title = scale_labels(frame)
            self._tick_values = (ctypes.c_double * len(values))(*values)
            self._tick_labels = (ctypes.c_char_p * len(labels))(
                *(label.ljust(self._label_width).encode() for label in labels)
            )
            ticks = dvz.dvz_colorbar_ticks()
            ticks.count, ticks.values, ticks.labels = (
                len(values),
                self._tick_values,
                self._tick_labels,
            )
            self._check(
                dvz.dvz_colorbar_set_ticks(self.colorbar, ctypes.byref(ticks)),
                "colorbar ticks",
            )
            self._title = title.encode()
            self.colorbar_desc.title = self._title
            self._check(
                dvz.dvz_colorbar_set_layout(
                    self.colorbar, ctypes.byref(self.colorbar_desc)
                ),
                "colorbar title",
            )
        self._last_frame = frame
        self._last_point_size, self._last_brain_opacity, self._last_plane_opacity = (
            state.point_size_px,
            state.brain_opacity,
            state.plane_opacity,
        )

    def _gui(self, gui, _view, _user):
        dvz, state = self.dvz, self.controller.state
        changes = {}
        if dvz.dvz_gui_begin(gui, b"Ephys atlas", None, 0):
            frame = self._last_frame
            dvz.dvz_gui_text(
                gui, f"{frame.label} | {frame.unit} | AP {frame.ap_um:.0f} um".encode()
            )
            dvz.dvz_gui_text(
                gui,
                b"Recorded channels + regional means"
                if state.mode == "features"
                else b"Recorded channels | predicted volume",
            )
            play = ctypes.c_bool(state.playing)
            presets = self._visual_presets
            names = tuple(presets)
            index = ctypes.c_int(self._preset_index)
            items = (ctypes.c_char_p * len(names))(*(name.encode() for name in names))
            if dvz.dvz_gui_combo(
                gui, b"Visual preset", ctypes.byref(index), items, len(names)
            ):
                self._preset_index = index.value
                changes.update(presets[names[index.value]])
            if dvz.dvz_gui_checkbox(gui, b"Play", ctypes.byref(play)):
                changes["playing"] = play.value
            if state.mode == "features":
                index = ctypes.c_int(FEATURES.index(state.feature))
                items = (ctypes.c_char_p * 3)(*(s.encode() for s in FEATURES))
                if dvz.dvz_gui_combo(gui, b"Feature", ctypes.byref(index), items, 3):
                    changes["feature"] = FEATURES[index.value]
            sliders = [
                ("ap_um", "AP (um)", *self.controller.ap_bounds_um),
                ("point_size_px", "Point size (px)", 0.5, 10),
                ("brain_opacity", "Brain opacity", 0, 0.5),
                ("plane_opacity", "Plane opacity", 0, 1),
            ]
            sliders += (
                [
                    ("fade_width_um", "Slice proximity (um)", 25, 1000),
                    ("sweep_speed_um_s", "Sweep speed (um/s)", 0, 2000),
                ]
                if state.mode == "sweep"
                else [("feature_hold_s", "Feature duration (s)", 1, 10)]
            )
            sliders += [("orbit_speed_deg_s", "Orbit (degrees/s)", 0, 90)]
            for key, label, lo, hi in sliders:
                value = ctypes.c_float(getattr(state, key))
                if dvz.dvz_gui_slider_float(
                    gui, label.encode(), ctypes.byref(value), lo, hi
                ):
                    changes[key] = value.value
            dvz.dvz_gui_text(gui, b"Drag to rotate; scroll to zoom. Pause to inspect.")
        dvz.dvz_gui_end(gui)
        if changes:
            self.controller.set_state(**changes)
            # A paused view may not emit another frame for hours. GUI changes
            # establish a fresh timeline anchor, rather than inheriting idle time.
            self._clock_time = None
            self.update()
            dvz.dvz_view_request_frame(self.view)

    def _frame_delta(self, now):
        previous = self._clock_time
        self._clock_time = now
        return 0.0 if previous is None else max(0.0, now - previous)

    def _guard(self, callback):
        def guarded(*args):
            try:
                callback(*args)
            except Exception as exc:
                self._error = exc
                self.dvz.dvz_app_stop(self.app)

        self._callbacks.append(guarded)
        return guarded

    def capture_frames(self, timeline):
        """Synchronously render requested states in one offscreen preview scene.

        No GUI, event callbacks or arcball deltas participate. Owner-thread
        updates precede render_once; readback waits for rendered GPU pixels.
        Transparency/depth limitations remain those of the configured backend.
        """
        from dataclasses import asdict

        import datoviz as dvz

        if self.scene or self.app:
            raise RuntimeError("renderer already has an active scene")
        self.dvz = dvz
        try:
            self.controller.set_state(**asdict(timeline.state_at_frame(0)))
            figure = self._prepare()
            self.app = self._required(dvz.dvz_app(self.scene), "app")
            self.view = self._required(
                dvz.dvz_view_offscreen(self.app, figure, self.width, self.height),
                "offscreen view",
            )
            for index in range(timeline.frame_count):
                self.controller.set_state(**asdict(timeline.state_at_frame(index)))
                self.update()
                dvz.dvz_view_request_frame(self.view)
                self._check(dvz.dvz_view_render_once(self.view), "offscreen render")
                rgba = np.array(dvz.dvz_view_capture_rgba(self.view), copy=True)
                if rgba.shape != (self.height, self.width, 4) or rgba.dtype != np.uint8:
                    raise RuntimeError("unexpected capture dimensions or dtype")
                if np.all(rgba[..., :3] == 255):
                    raise RuntimeError("offscreen capture is blank")
                yield index, rgba
        finally:
            self._release_resources()

    def layout_receipt(self):
        """Read actual resolved native plot rectangles and 3-D framing after render."""
        dvz = self.dvz
        panels = {}
        for name, panel in (("scene", self.left), ("prediction", self.right)):
            if not panel:
                continue
            rect = dvz.DvzRect()
            if not dvz.dvz_panel_plot_rect_px(panel, ctypes.byref(rect)):
                raise RuntimeError("native plot rectangle unavailable")
            panels[name] = {
                key: float(getattr(rect, key)) for key in ("x", "y", "width", "height")
            }
        state = dvz.DvzPanelView3DState()
        state.struct_size = ctypes.sizeof(state)
        if not dvz.dvz_panel_view3d_state(self.left, ctypes.byref(state)):
            raise RuntimeError("native camera state unavailable")
        return {
            "plots": panels,
            "model_matrix": np.array(state.model_matrix).tolist(),
            "view_matrix": np.array(state.view_matrix).tolist(),
            "projection_matrix": np.array(state.projection_matrix).tolist(),
            "colorbar_reserve_px": float(self.colorbar_desc.reserve_px),
            "colorbar_label_characters": self._label_width,
            "presentation_scale": self.presentation_scale,
            "legend": dict(self._design["legend"]),
            "presentation_version": "ibl-20261112-ubuntu-typography",
            "camera_framing": self._camera_fit,
            "colorbar_text": "capture-composed-bundled-ubuntu-sans",
            "tick_font_px": 22 * self.presentation_scale,
            "colorbar_title_font_px": 22 * self.presentation_scale,
        }

    def component_capabilities(self):
        """Report current preview limits explicitly in recording receipts."""
        return self._component_receipt

    def _release_resources(self):
        try:
            for component in reversed(self._components):
                component.close()
        finally:
            self._components.clear()
            if self.app:
                self.dvz.dvz_app_destroy(self.app)
                self.app = self.view = None
            if self.scene:
                self.dvz.dvz_scene_destroy(self.scene)
                self.scene = None
            self._callbacks.clear()
            self._arrays.clear()
            self.arcball = None
            self._last_frame = self._last_camera = None
            self._last_point_size = self._last_brain_opacity = (
                self._last_plane_opacity
            ) = None

    def run(self, frames=0, snapshot=None, controls=True):
        """Create one persistent native scene and release it after the window closes."""
        import datoviz as dvz

        self.dvz = dvz
        gui_set = frame_set = False
        try:
            figure = self._prepare()
            self.app = self._required(dvz.dvz_app(self.scene), "app")
            self.view = self._required(
                dvz.dvz_view_window(
                    self.app, figure, self.width, self.height, b"Ephys atlas media"
                ),
                "view",
            )
            native_controller = self._required(
                dvz.dvz_arcball(self.scene, None), "arcball controller"
            )
            self._check(
                dvz.dvz_view_bind_controller(
                    self.view, self.left, native_controller, dvz.DVZ_DIM_MASK_XYZ
                ),
                "bind arcball",
            )
            self.arcball = self._required(
                dvz.dvz_controller_arcball(native_controller), "arcball"
            )
            if controls:
                gui_config = dvz.dvz_gui_config()
                gui_config.default_window_width = 390
                self._required(
                    dvz.dvz_view_gui(self.view, ctypes.byref(gui_config)), "GUI overlay"
                )
                self._check(
                    dvz.dvz_view_set_gui_callback(
                        self.view, self._guard(self._gui), None
                    ),
                    "GUI callback",
                )
                gui_set = True
            self._clock_time = time.monotonic()
            last_angle = self.controller.state.orbit_degrees

            def on_frame(_view, _user):
                nonlocal last_angle
                now = time.monotonic()
                self.controller.advance(self._frame_delta(now))
                angle = self.controller.state.orbit_degrees
                delta = (angle - last_angle + 180) % 360 - 180
                if delta:
                    axis = (ctypes.c_float * 3)(0, 0, 1)
                    self._check(
                        dvz.dvz_arcball_rotate_axis(
                            self.arcball, math.radians(delta), axis
                        ),
                        "orbit",
                    )
                last_angle = angle
                self.update()
                if self.controller.state.playing:
                    dvz.dvz_view_request_frame(self.view)

            self._check(
                dvz.dvz_view_set_frame_callback(self.view, self._guard(on_frame), None),
                "frame callback",
            )
            frame_set = True
            dvz.dvz_app_run(self.app, int(frames))
            if self._error:
                raise RuntimeError("native callback failed") from self._error
            if snapshot is not None:
                self._check(
                    dvz.dvz_view_capture_png(self.view, str(snapshot).encode()),
                    "snapshot",
                )
        finally:
            if self.view:
                if frame_set:
                    dvz.dvz_view_set_frame_callback(self.view, None, None)
                if gui_set:
                    dvz.dvz_view_set_gui_callback(self.view, None, None)
            self._release_resources()
