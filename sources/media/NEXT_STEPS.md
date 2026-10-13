# Ephys Atlas media implementation handoff

**Current status:** post-reboot GPU validation and fixes are complete below.
The pre-reboot sections are retained as historical evidence.

## Shared Allen envelope default — October 13 2026

Preparation now defaults to the original smooth Allen root-997 reference
surface from `ibl-anatomy`; the renderer uses `ibl-datoviz.AtlasEnvelope` to
share D070's exact world-to-display transform. Root geometry and its source
normals are hash-verified, with no additional smoothing, decimation or repairs.
The default contains 49,324 vertices and 98,638 triangles. Its six open edges
are recorded by the shared lock; scientific masks still use the annotation.

`--envelope-source` supplies the verified local OBJ or materialized surface
directory. Missing/changed source fails explicitly. The former 50 µm shell is
available only through `--envelope annotation-boundary`. Existing prepared
bundles retain their recorded geometry and can still be loaded explicitly.

The local default runtime now points at the newly prepared
`build/media/w39-allen-root/manifest.json`; the original voxel bundle remains
at `build/media/w39/manifest.json`. Its previous runtime is preserved as
`build/media/runtime-annotation-boundary.json`. Normal interactive review uses
the same `just media-features` and `just media-sweep` commands. To compare the
previous shell explicitly:

```sh
just media-sweep --config build/media/runtime-annotation-boundary.json
```

Only `brain_positions_um`, `brain_normals` and `brain_indices` changed between
bundles. Every scientific array, range and regional mesh identity is identical.
Native captures in `build/media/surface-review/default-{features,sweep}.png`
were inspected; both apps render the smooth envelope without render errors.
The scientific media suite passes 54 tests, zero skips; Ruff and whitespace
checks pass. Shared anatomy passes 136 tests and package builds, including real
root-source checks; the native adapter suite passes 274 tests, zero skips.
The exact validation assets remain ignored local evidence.

The pre-reboot implementation is on `feature/datoviz-media`. All code changes
are confined to this repository. Datoviz, ibl-datoviz, ibl-anatomy, iblatlas,
ibleatools, ibl-media and the concurrently edited website are unchanged by this
work. No native build, dependency pin upgrade or GPU launch was performed.

## Available now

The ignored `build/media/w39/manifest.json` contains 399,164 bilateral channels,
594 published Allen regional means, the full `(228, 264, 160)` predicted LF RMS
volume, complete annotation and the exact website Viridis palette. The two
canonical source parquets were downloaded with configured ONE access and
verified against the W39 source manifest. Preparation records the source
identity and code/environment hashes without storing credentials.

The derived 50 µm outer brain surface has 265,528 vertices and 530,728 triangles.
Its winding, outward normals and closed voxel-edge geometry are CPU-tested.
Its actual translucency and appearance require rendering review.

`media.features` implements the fixed anatomical plane, three feature choices,
feature cycling and camera orbit. `media.sweep` implements the horizontal pair,
AP sweep and Gaussian distance fading. They share one controller, fixed color
ranges, retained visuals and resource cleanup. Native view fitting preserves
the physical aspect of the right slice when the window changes size.

The ignored runtime receipt is `build/media/runtime.json`. Both of these
commands have passed against the real bundle without loading Datoviz:

```sh
python -m sources.media.launch features --describe
python -m sources.media.launch sweep --describe
```

## CPU evidence from October 13 2026

- Scientific environment: **33 tests pass, zero skips**.
- Native environment with rendering excluded: **30 tests pass, three skips**.
  The skips are the parquet ingestion test and two scikit-image preparation
  tests; all three pass in the scientific environment.
- Every one of **264 coronal positions** prepares with the plane and right
  slice on the same world AP coordinate.
- Both apps describe the full real inputs successfully through the saved
  runtime launcher.
- Ruff checks, formatting and whitespace validation pass.
- Subagent review checked native API declarations and caught panel layout,
  envelope winding, float precision and idle-playback issues, now corrected.

Local machine-readable evidence is `build/media/pre-reboot-validation.json`;
the app descriptions are `build/media/features-description.json` and
`build/media/sweep-description.json`. These checks establish CPU correctness,
not native ABI compatibility, GPU performance or visual quality.

## After reboot

1. Confirm driver health and the intended Vulkan device. Review the selected
   Datoviz facade/native-library pairing. The runtime receipt pins the current
   local source and library bytes; it is not RC3 compatibility evidence.
2. Run both apps for bounded startup with `--frames 3`, then run them normally
   and inspect dragging, zoom, feature changes, paused/resumed playback,
   resizing, AP endpoints and controls. Check native warnings and cleanup.
3. Review front, back and edge-on views. Adjust the envelope opacity, channel
   diameter, fade width, plane opacity, lighting, camera framing and labels
   together. Check that the colorbar is readable on white and transparent
   surfaces do not bury the channels. Full-dataset responsiveness is unmeasured.
4. Confirm scientific captions against the current manuscript. W39 is the
   development selection, not the final paper freeze. Regional summaries pool
   hemispheres; predicted volumes must remain identified as predictions. The
   amplitude unit overlay needs scientific signoff before final publication.
5. Once the designs are accepted, add deterministic integer-frame timelines,
   synchronous capture and export validation to the existing persistent scene.
   Agree on timings and transitions at that point. Publish reviewed outputs
   through ibl-media separately.

The website agent can independently address missing feature-unit metadata in a
future immutable release. These apps record their local overlay and do not
edit any existing release. No upstream atlas changes are a prerequisite.

## CPU gallery and visual presets

The follow-up implementation adds real-data reference sheets and three named
visual presets on the same branch. All changes remain in the paper repository.

The generated sheets in `build/media/gallery/` show nine regional feature
slices and three predicted LF RMS slices at AP +1.00, -1.20 and -3.50 mm. Their
white-background layout has been inspected. Twelve individual PNGs retain the
exact controller colors on white; `gallery.json` records source and output
hashes, positions, extents, ranges and mask counts. These are CPU references,
not accepted documentation assets or GPU captures.

Named presets are `balanced`, `channels-first` and `slice-first`. They provide
distinct camera poses and point/opacity/fade settings. The GUI can select them;
CLI overrides and saved JSON variants support repeatable starting conditions.
Scientific feature, AP and scalar color contracts are independent. Saved
variants capture the launch style, not subsequent native camera manipulation.

Current validation: **50 CPU tests pass with zero skips** in the scientific
environment. The native environment passes **46 CPU tests with four skips**:
the earlier parquet/scikit-image preparation checks and the Matplotlib/Pillow
gallery export check. All four pass in the scientific environment. Gallery
export and named/custom preset launch descriptions pass on the real bundle;
saved variants reload successfully in the other demo mode. Ruff, formatting
and whitespace checks pass. No native library was loaded or GPU window opened.

Use the gallery to review the numerical presentation now. After reboot, compare
the presets in the live apps and adjust actual 3D appearance before recording.

## Post-reboot validation — October 13 2026

Driver 595.99.02 and Vulkan are healthy. Vulkan enumerates the RTX 5090 as GPU0;
`nvidia-smi pmon` confirmed the native Python app on that GPU during playback.
The configured Datoviz source commit and library SHA256 still match the saved
receipt. No renderer repository, native build or dependency pin was changed.

The first runs returned exit code zero while logging failed frame emission.
Isolation identified unsupported image WBOIT. A separate point-only capture
showed invisible channels: the pinned point fragment shader writes one color
output rather than WBOIT accumulation outputs. Both now use supported alpha
blending; the mesh keeps WBOIT. Camera distances were reduced to use more of
the window. The GUI was widened to show complete labels. Colorbars now have
five evenly spaced ticks instead of overlapping rounded endpoint ticks;
amplitude labels use µV without changing scalar data or normalization.

`--snapshot PATH --frames N` captures a bounded native preview and checks the
capture result before releasing resources. `--hide-controls` produces clean
previews. Existing snapshot files are rejected by the CLI. This is not a
deterministic recording implementation.

Evidence in ignored `build/media/live-review/`:

- `preset-comparison.png`: six native renders at AP −1.20 mm, LF RMS.
- `{features,sweep}-{balanced,channels-first,slice-first}.png`: full-size views.
- Feature-specific, front/back/edge, AP endpoint, drag, zoom and resize PNGs.
- `features-controls.png` and `sweep-controls.png`: actual native GUI overlays.
- `exercise.json` and `exercise.log`: persistent-scene native checks; 140
  three-frame batches for features and 138 for sweep. Feature changes, preset
  changes, AP endpoints, native input-router drag, wheel zoom, two resize sizes,
  playback, pause and resume all completed without render errors.
- `features-play.log` and `sweep-play.log`: native window runs with the real
  frame callback, 600 and 1,800 bounded iterations respectively; clean exits.

Offscreen three-frame batches had medians of approximately 14 ms (features)
and 11 ms (sweep) on this machine, excluding initial setup. These measurements
include native render submission, not a synchronized GPU benchmark or a claim
about interactive display FPS. The scientific environment passes **51 CPU
tests, zero skips**; Ruff lint, formatting and whitespace checks pass.

Remaining limits and next steps:

1. Review the previews and accept/tune the designs. Ordinary image/point
   transparency is draw-order dependent; the slice-first setting can obscure
   channels. All-angle, publication-quality transparency is not established.
   The GUI overlays the scene and can be moved/collapsed for inspection.
2. Actual mouse clicks on every GUI widget and subjective desktop
   responsiveness remain unverified. Native state transitions and input-router
   drag/wheel delivery were tested, and the GUI renders without callback errors.
   The Vulkan validation layer is unavailable; runtime logs are not equivalent
   to validation-layer checks. This remains a development source/library
   pairing, not a release-candidate compatibility certification.
3. Confirm the scientific captions, amplitude unit overlay and final paper
   snapshot. W39 remains the development dataset.
4. Once the designs and timings are accepted, implement integer-frame
   timelines, synchronized capture and validated video export. Publication
   through ibl-media remains a separate authorized step.
