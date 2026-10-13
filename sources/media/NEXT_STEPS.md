# Ephys Atlas media implementation handoff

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
