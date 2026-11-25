# ElectRA interactive media

## ElectRA branding — November 25, 2026

The project name is **ElectRA (Electrophysiology Reference Atlas)**. New captures
use the exact mixed-case ElectRA wordmark in the existing cyan Ubuntu Sans
Condensed SemiBold header; IBL Core attribution is preserved. The local delivery
preview expands the name. Scientific sources, channel selection, palettes,
camera paths, timings and geometry are unchanged.

This change is limited to the two videos, their delivery preview and supporting
media documentation/tests. The manuscript and paper figures are outside scope.
The validated local delivery is `build/media/electra-20261125/site/`, also
available through `build/media/latest/site/`. Both videos, posters and the
preview page use ElectRA. See [the delivery record](ELECTRA_DELIVERY_20261125.md)
for checks, artifact hashes and unchanged-science evidence.

Website branding is implemented separately on `ephys-atlas-web-v2` branch
`branding/electra`. No push or publication is implied by local video generation.


## Previous delivery: Ubuntu typography throughout — November 12, 2026

The preceding successful delivery was `build/media/ubuntu-typography-20261112/site/`
on fractal. Its scientific frames are the baseline for the ElectRA comparison.
All presentation text uses the bundled Ubuntu Sans variable font: Condensed
SemiBold for the brand, feature titles and panel headings; normal-width Regular
for colorbar numbers, units and AP coordinates. Measurement labels keep tabular
figures and navy #004D89; “Ephys Atlas” keeps logo cyan #009FD7.

LF RMS stays centered over the scientific panels (x1136 at 2560px), excluding
the colorbar gutter. The three feature colormaps, outer-shell selection and
middle-start 598-frame sweep loop are preserved. The videos remain 2560×1440
at 30 fps, with durations of 12 seconds and approximately 19.93 seconds.

All 179 CPU tests pass on fractal (176 pass and three skip locally). All 660
native RGBA frames, native ramps, scientific states, camera/layout matrices and
selection artifacts match the preceding delivery exactly. Sampled scientific
plot/ramp pixels are also unchanged after composition. Both masters and the
loop fully decode; downloaded hashes verify. Only the latest successful pair
is retained locally, without screenshots or older videos.

Typography in these exports is composed with Pillow in reserved canvas areas.
These videos still use synchronous native RGBA capture, PNG sequences and an
external FFmpeg encoder. Generic Datoviz already has native font, text, overlay
and video-capture APIs; its future-work specs now separately propose colorbar
styling, native recording ergonomics/discoverability, and cached scientific
video with native overlays. No Datoviz implementation changed for this revision.


## Video retention

Keep only the latest successful iteration. `build/media/latest/site/` points to
the current website videos. Render both masters into a fresh
`build/media/<run>/videos/` directory and use the `media.delivery` CLI to create
`build/media/<run>/site/`. After successful delivery and hash verification, the
CLI removes older MP4s and lossless capture directories automatically. The current
masters, scientific inputs, runtime files and audit reports are retained.

Manual preview: `just media-clean --keep build/media/<run>`; add `--apply` to
delete the listed artifacts. Historical paths below describe previous work;
superseded videos and their raw frames are no longer retained.

## Outer-shell video selection — November 12, 2026

The latest website pair is `build/media/inside-shell-20261112/site/`, with
full-resolution posters and `index.html` for 640/960/1280px review. Features
is 12s; the continuous middle-start sweep is 19.933s. Both remain native
2560×1440 / 30 fps. The one-way 10s sweep master is retained under `videos/`.

At the user's request, displayed channel centers are selected geometrically
inside/on the original outer Allen root shell, after the unchanged source QC
selection. Two independent ML/AP ray tests agree for all 399,164 source rows:
392,004 displayed, 7,160 excluded, matching the independent audit exactly.
All 1,515 interior contacts in zero-labelled 50µm annotation voxels are retained.
The shell, coordinates, source rows, region means, prediction and published
color ranges are unchanged. Camera fitting uses the shell and retained points.

The mask, source-aligned excluded `(pid, channel)` identities and selection
receipt are hash-checked recording artifacts and accompany the website files
in `channel-selection/`. Recording defaults to `--channel-selection inside-shell`;
use an existing science environment to prepare `--selection-record` before
launching the minimal native runtime. `--channel-selection all` explicitly
reproduces the original unselected display population. Interactive controllers
retain their original `all` default.

All 173 CPU tests pass on fractal. Native boundary diagnostics pass. Independent
all-frame checks verify original retained-channel colors, slices, planes,
feature/AP timing, scales and native colorbar pixels across all 660 master
frames. Both masters and the derived loop fully decode. The loop seam is a
normal 50µm AP step; local download hashes and constant 30fps timestamps verify.
Encoded feature cuts and loop-seam stills were inspected at 640px. This is
technical/still-image validation, not a claim of subjective motion acceptance.
Audit reports and raw scientific inputs remain preserved; earlier exports are pruned.


### Prepare selection identities before native recording

On fractal, use the existing science environment for source-table verification;
the native video environment needs only the resulting record and NumPy/Pillow:

```sh
media_run=build/media/my-inside-shell-review  # choose a new run directory
PYTHONPATH=sources .venv/bin/python -m media.selection \
  --bundle build/media/w39-allen-root/manifest.json \
  --channel-source build/media/source --output "$media_run/selection"
# Use the existing audited native runtime config and Vulkan setup.
PYTHONPATH=sources .venv/bin/python -m media.launch recording \
  --config build/media/design-revision-20261111/runtime-candidate.json \
  --mode features --render-profile shared-wboit --capture-preview \
  --channel-selection inside-shell \
  --selection-record "$media_run/selection/selection-record.json" \
  --output "$media_run/videos/features"
```

Both direct `--channel-source` and precomputed `--selection-record` are supported
when the recording environment has the appropriate source-reading dependencies.
The precomputed record is independently checked against the recomputed mask;
source byte/hash or row-order mismatches abort recording.

## Point/shell alignment audit completed — November 12, 2026

An actual GPT-6.1 Sol high Codex process on fractal and an independent SSH audit
find no evidence of a global axis, units, Bregma-offset, join-order or display
normalization error. All 399,164 prepared coordinates exactly reproduce the
original source coordinates after unit conversion, and all source anatomical
IDs agree with direct queries of the original 25µm Allen annotation.

Independent ML/AP mesh ray tests agree on 7,160 exterior contacts (1.79%).
7,158 were already anatomical void (`atlas_id = 0`) in the original channel
table. The other two share one physical coordinate only 0.758µm beyond the
triangulated surface. Of the exterior contacts, 7,069 have QC label 0 (good).
Thus `channel_labels != 3` is a QC-selected population, including anatomically
void contacts; it does not establish anatomical containment. All source
coordinates, selected rows, masks and published scalar ranges remain unchanged.

The facade's real CPU conversion/upload path and pinned native shader sources
were checked; no fresh GPU execution is claimed. Per-insertion histology
registration is not certified: 206 insertions have exterior contacts, mostly
contiguous end segments, with some long protrusions needing upstream review.
Blanket void filtering would also remove internal void/fluid locations and
change published statistics. Review original tracks and define any new
anatomical population explicitly before changing selection or rerendering.

Full reproducible evidence, per-insertion tables and real anatomy overlays:
`build/media/alignment-audit-20261112/REPORT.md` on both machines. The dataset
and videos have not been clipped, moved or masked to conceal the discrepancy.

## Website delivery and continuous sweep loop — November 12, 2026

The website-ready pair and posters are in
`build/media/web-delivery-20261112/site/`, with `index.html` for playback at
640/960/1280px. Features retains the 12s master. The sweep starts at the
informative middle slice and runs forward/reverse through both anatomical
endpoints: 598 frames / 19.933s at the original 2560×1440 / 30 fps. Its last-to-first
AP step is 50µm, matching ordinary source steps; no scientific frames are
interpolated. The 10s one-way scientific master remains preserved.

`python -m media.delivery --bundle ... --features ... --sweep ... --output ...`
first independently revalidates the full original capture pair, then derives
the loop from lossless source PNGs and generates matching posters, export
receipts, frame-order provenance and an offline playback preview. Review
validation now honors the recorded feature palette profile and verifies native
ramp stability within each feature. All 165 CPU tests pass on fractal; both
outputs have constant 30fps presentation timestamps, and the sweep passes a
full decode. Download hashes are verified. Loop seam stills were inspected at
640px; subjective continuous-playback acceptance is separate from these checks.
The target website is IBL Core; this delivery does not modify website files.


## Compact layout and feature colormaps — November 12, 2026

The latest review pair is `build/media/compact-colormaps-20261112/videos/`,
rendered natively on fractal at 2560×1440 / 30 fps (features 12s, sweep 10s).
This revision supersedes the earlier website layout and its title highlight.
The title highlight is removed. Feature colors now use Viridis for LF RMS,
Plasma for AP RMS and Inferno for spike amplitude, switching on the same frame
as the title and native colorbar. The feature recording profile is explicit
(`--palette-mode feature`); `--palette-mode shared` retains the bundle palette.
Interactive controllers retain their shared-palette default. The new LUTs are
bundled with attribution and included in source/asset recording receipts.
Scientific source values, masks, fixed scalar ranges and timeline are retained.

The feature brain has a tighter fixed fit across the full orbit (24px minimum
frustum clearance), with a 296px header, 64px footer and 56px side insets.
The scale starts at y392 and is 800px tall. The sweep uses shorter scientific
viewports, a fixed fitted camera, full-canvas-centered 72px feature title,
52px panel labels and a fixed AP baseline at y1280 below the prediction.
The prediction keeps equal physical XY scale, with fixed fitting for all APs.

An explicitly requested independent GPT-6.1 Sol high designer audit reviewed
both layouts at 1440p and 640px website width and approved the final geometry.
The audit and native boundary diagnostics are retained in the run directory.
Its remaining recommendation is to use an informative middle-sweep poster,
since the anterior endpoint has an empty prediction. Sampled visual acceptance
and encoded playback evidence are recorded separately. All 153 CPU tests pass
on fractal; both native presentation diagnostics pass. All 660 scalar/anatomical
states, source provenance, ranges and timing match the prior pair, with only
the requested RGB and framing changes. Per-feature native ramps and fixed
viewport/camera fitting verify across every capture frame. Both encoded MP4s
pass metadata/frame-count and full-decode checks; local downloads hash-match.
The final encoded feature boundaries were reviewed independently at 640px.
A middle-sweep `sweep-poster.png` and `designer-audit.md` accompany the videos.

Earlier exports and dated specifications below remain historical evidence;
older instructions to preserve one palette or larger camera margins are
superseded by this user-requested revision.


## Website readability revision — November 12, 2026

The website review pair is available under
`build/media/web-simplified-20261112/videos/`, at the existing native
2560×1440, 30 fps, 12s features / 10s sweep settings. Presentation now uses a
200px-wide IBL Core logo at top left beside EPHYS ATLAS, centered feature
headings (72px in features), 44px colorbar ticks and unit-only legend headings.
Explanatory captions and feature-view AP coordinates are removed. Sweep panels
are labelled only Recorded / Predicted; the 52px AP readout sits below the
coronal slice, with tabular digits and a fixed baseline.

At each feature start (0/4/8s), a 0.6s navy highlight behind the feature title
makes the cut explicit. The original Viridis palette, data, ranges, camera,
native plot pixels and timings are preserved. The cue affects only the header;
there is no interpolation of scientific values or colors. All earlier exports
remain available. Source is snapshotted into the run directory on fractal so
rendering does not modify the remote working tree. All 150 CPU tests pass on
fractal; all 660 native RGBA frames, scientific states, ramps, plots and camera
matrices match the preceding videos exactly. Both encoded exports pass full
decode and retain the original resolution/frame rate/durations. Sampled frames
were inspected at full size and 640px website width. The new MP4s and checksum
verification are also downloaded to the corresponding local run directory.


These native Python Datoviz apps share scientific preparation and one scene
controller. They support visual iteration and deterministic scripted recording.
Their backgrounds are white. The current inputs are the website's immutable W39
products; selecting the final paper snapshot remains separate.

## Current video status — November 11, 2026

The AP readout's vertical jitter is corrected in the latest sweep export:
`build/media/ap-baseline-fix-20261111/videos/sweep.mp4`. Its current comparison
viewer is `build/media/ap-baseline-fix-20261111/review.html`; the feature video
continues to use the design-revision export below. Changing digits now share a
fixed typographic baseline, instead of a string-dependent ink-top anchor.
The current CPU suite passes 150 tests.


The original November 11 redesigned review exports are preserved under
`build/media/design-revision-20261111/videos/`: `features.mp4` (12s) and
`sweep.mp4` (10s), native 2560×1440 at 30 fps. The October 26 exports remain the
preserved comparison baseline. See `review.html` in the new run for videos,
before/after stills, technical evidence and the remaining review checklist.

The presentation now uses bundled Inter Regular/Semibold, the authentic IBL Core
logo, navy headings and restrained cyan mark keys on white. Main titles are 64px,
panel headings 40px, essential notes/AP/ticks 32px at 1440p. Scientific views share
80px horizontal insets, a 320px header and 112px footer; the sweep has equal 1016px
content columns with a 64px gap. The native vertical LUT ramp is 32×640px in a
fixed independent gutter, with horizontal Inter labels and exact five ticks.
Only presentation furniture is composed; plot and native ramp pixels are untouched.
Font/license/logo provenance is bundled in `assets/PROVENANCE.txt`; source and
asset hashes plus Pillow/FreeType/RAQM versions are retained in recording receipts.

Feature framing fits all envelope vertices and channel positions over the 360
camera directions, then holds target/distance fixed. Scientific states, inputs,
population, colors/ranges, timings and snapped endpoints match October 26 exactly.
The existing fixed sweep view is preserved. An independent GPT-6.1 Sol high
review accepted the sampled design at full size and 720p; normal-speed playback,
scientific captions/units, the final paper snapshot and publication remain pending.
The recorded CPU suite passes 148 tests with zero skips.

The accepted small WBOIT draw-order discrepancy remains documented. No native
precision fix, threshold change or new native/depth certification is claimed.
See [the current checklist](NEXT_STEPS.md#current-video-checklist--november-11-2026)
and [design specification](VIDEO_SPEC.md#implemented-design-revision--november-11-2026).
Older validation counts and run descriptions below are dated evidence.

## Applications

`media.features` shows a translucent outer brain envelope, bilateral channel
points and a regional feature plane at a fixed anatomical AP coordinate. The
camera orbits the composition while the feature cycles through LF RMS, AP RMS
and spike amplitude. Pause and select a feature manually to inspect it.

`media.sweep` places the 3D scene and predicted LF RMS slice side by side. One
AP coordinate controls the plane, Gaussian distance fading of channel points,
the predicted slice and the position readout. It starts with a stationary
camera; the orbit control can enable rotation. The AP sweep reverses at the
volume boundaries. Fading encodes proximity, not uncertainty.

Both apps start paused. Controls adjust AP, point size, brain and plane opacity,
playback speed and camera orbit. The feature app also adjusts hold duration;
the sweep app adjusts the Gaussian distance width. The view can be rotated and
zoomed manually. A colorbar uses the shared scalar range and palette.

## Reference gallery

Generate real-data slice references before opening a native window:

```sh
PYTHONPATH=sources .venv/bin/python -m media.gallery
```

This uses Matplotlib's CPU Agg backend and Pillow, both available in the local
scientific environment. It never loads Datoviz. The ignored output directory
`build/media/gallery/` contains two white-background sheets:

- `regional-features.png`: all three channel features summarized by region at
  AP +1.00, -1.20 and -3.50 mm.
- `predicted-lf-slices.png`: predicted LF RMS at those same positions, using
  the identical numeric color range.

The directory also contains twelve individual slice PNGs and `gallery.json`
with input/output hashes, snapped positions, extents, scalar ranges and mask
counts. The slices use the same controller and exact RGB colors as the apps.
Amplitude colorbar labels are in µV; this changes label units only, while the
values and normalization remain in V. Sheets are scientific references and do
not establish 3D composition or transparency quality.

Choose other positions or an output directory explicitly:

```sh
PYTHONPATH=sources .venv/bin/python -m media.gallery \
  --ap-um 2000 -500 -2500 -4500 \
  --output build/media/gallery-alternative
```

## Visual presets

The three starting presets adjust only camera and appearance:

| Preset | Starting appearance |
| --- | --- |
| `balanced` | Current camera, moderate plane opacity and 150 µm fade width |
| `channels-first` | Larger points, faint envelope and plane, 225 µm fade width |
| `slice-first` | Smaller points, strong plane and 90 µm fade width |

Their cameras differ so the first live review can compare useful angles. These
have been inspected in native GPU captures; design acceptance is still pending.
Scientific data, AP, feature choice, LUT and
color ranges stay independent. The native GUI can switch between them without
rebuilding the scene.

```sh
python -m sources.media.launch features --preset channels-first
python -m sources.media.launch sweep --preset slice-first
```

Explicit command-line appearance values override the selected preset. Export a
variant and inspect it without loading the native library:

```sh
mkdir -p build/media/presets
python -m sources.media.launch features --preset channels-first \
  --brain-opacity 0.025 \
  --save-preset build/media/presets/my-channels.json --describe
python -m sources.media.launch sweep \
  --preset-file build/media/presets/my-channels.json --describe
```

Saved JSON contains the resolved initial camera and visual style. It excludes
scientific settings and playback timings, and an existing file is never
overwritten. It does not capture subsequent slider edits or the user-dragged
arcball pose. `--describe` reports the full resolved state for either app.

## Scientific inputs

Preparation pins channel and volume release
`2026_W39-ibl-review-20261007-v1` by root-manifest SHA256, then verifies every
consumed resource. It downloads only the exact channels and denoised-feature
parquets when requested, using existing ONE credentials. Missing data or access
fails explicitly; older caches and synthetic fixtures are never runtime defaults.

Channel rows join by identity. The inside population excludes `channel_labels == 3`.
Positions remain bilateral ML/AP/DV coordinates. Regional values are the
published arithmetic means of pooled bilateral observations; the same mean is
displayed on both anatomical hemispheres. These are whole-region summaries,
not means calculated from only the channels near the visible plane.

RMS values are already in dB relative to volts. Spike amplitude retains its
signed values. Its local V label comes from the explicit waveform definition
at ibleatools commit `9256bcb77d394fe72238b94b071c973a6ad7f924`, recorded as a
metadata overlay because the published W39 descriptor lacks units. This does
not change the release's source-code pin or values. Confirm scientific captions
against the current manuscript before final publication.

The right-hand volume is a learned spatial prediction, not Gaussian smoothing
of the displayed dots. W39 zero is an outside-brain sentinel; it is transparent.
Nonfinite values and regions without a finite summary are also transparent.

The exact website Viridis lookup table is copied into the prepared bundle.
Its shared ranges use the published channel population's 5th and 95th
percentiles. This reproduces the regional website default and uses those same
ranges for predicted slices; the website's independent volume Auto range is
different. Scalars clamp only for color presentation; source values remain
unchanged. No range changes as the camera or plane moves.

Anatomy arrays are AP/ML/DV; predictions are ML/AP/DV. Preparation verifies their
affines agree after that permutation. World coordinates are ML/AP/DV µm, with
right, anterior and dorsal positive. Slice rows run dorsal to ventral and
columns left to right. Planes use voxel centers for AP and voxel edges for
their extents. The full 50 µm annotation supports every AP section; sampled
registered SVG assets are unnecessary here.

The default display envelope is the original smooth Allen root-997 surface,
provided by `ibl-anatomy` as a hash-pinned companion asset. It contains 49,324
vertices and 98,638 source triangles, with transformed source normals and no
additional smoothing or decimation. It has six open boundary edges and is a
display reference; scientific slices and masks remain annotation-based.
The native D070 regional mesh remains a separately verified resource. The
`ibl-datoviz.AtlasEnvelope` adapter gives the shell the same world-to-display
transform as channels and planes, without changing regional geometry or identity.

`--envelope annotation-boundary` explicitly selects the previous unsmoothed
50 µm marching-cubes shell. It is an alternative for examining the sampled mask,
not a fallback when the Allen reference is unavailable. Older prepared bundles
retain their recorded surface; selecting another envelope requires preparation.

## Prepare a bundle

Run from the paper repository with Python 3.11 or newer. Preparation needs
NumPy, pandas, PyArrow and the pinned `ibl-anatomy` envelope loader; the explicit
annotation-boundary alternative additionally needs scikit-image. The
`media-prepare` extra declares these dependencies. Downloading channel data
additionally needs ONE.
Use an existing scientific environment, or an isolated environment under
ignored `build/`. Do not alter shared environments or install system packages.
The existing paper scientific environment supplies the data dependencies on
this workstation; the new envelope loader must also be available through the
pinned dependency or an explicit source environment.

Prepare the shared reference envelope explicitly in an environment with the
new `ibl-anatomy` loader:

```python
from ibl_anatomy import materialize_surface_asset
materialize_surface_asset("build/media/allen-root")
```

This downloads and checks the pinned Allen OBJ. Supply `source_path=` to use an
existing local copy. Numeric bytes stay outside Git. Missing or changed bytes
fail explicitly; there is no runtime download.

Supply the website checkout with the pinned release artifacts, the complete
50 µm anatomy pack, and a native D070 mesh pack explicitly:

```sh
PYTHONPATH=sources .venv/bin/python -m media.prepare \
  --web-root /path/to/ephys-atlas-web-v2 \
  --channel-source build/media/source \
  --anatomy-pack /path/to/complete-50um-anatomy-pack \
  --mesh-pack /path/to/native-d070-pack \
  --envelope-source build/media/allen-root \
  --output build/media/w39 \
  --download-source
```

Omit `--download-source` when the two checksummed parquets are present. This
command reads the website and prepared anatomy inputs without modifying them.
For the diagnostic voxel shell, replace `--envelope-source ...` with
`--envelope annotation-boundary` and write to a separate output directory.
Numeric arrays, source bytes and the bundle manifest belong in ignored `build/`.
The manifest records input hashes, preparation code hashes, scientific and
presentation policies, unit overlay and dependency versions. Runtime needs no
parquet or network access.

## Configure and launch

For interactive review on the configured workstation, run from the repository:

```sh
just media-features
just media-sweep
```

Both start paused. Drag the scene to rotate, scroll to zoom, and use the GUI
to switch presets, adjust appearance and AP, or enable **Play**. The feature
app also lets you choose LF RMS, AP RMS or spike amplitude. Move or collapse
the GUI window if it covers the anatomy. Close the native window to finish.
The recipes use the repository `.venv` to invoke the configured runtime;
no environment activation is required. Additional launcher options are forwarded:

```sh
just media-sweep --preset slice-first
just media-features --play
```

The existing local setup has an ignored `build/media/runtime.json`. It selects
the CPU-tested native Python environment, configured Datoviz checkout, existing
native library and prepared bundle. From the paper repository, inspect the
real inputs without loading a native library:

```sh
python -m sources.media.launch features --describe
python -m sources.media.launch sweep --describe
```

After driver health and the intended Vulkan device are confirmed:

```sh
python -m sources.media.launch features
python -m sources.media.launch sweep
```

Use `--play` to start animation, or `--frames 3` for bounded startup. Closing
the window releases the app, callback subscriptions and scene resources.
Startup alone does not establish visual or interaction quality.

Capture a bounded preview, optionally omitting the controls:

```sh
python -m sources.media.launch sweep --preset slice-first --frames 3 \
  --hide-controls --snapshot build/media/sweep-preview.png
```

The parent directory must exist and the destination must be new. This captures
the last rendered frame, including the colorbar. It is a preview facility;
`--play` still uses wall time and does not establish deterministic recording.

On another machine, create your own ignored runtime JSON using these keys:

```json
{
  "python": "/path/to/native-venv/bin/python",
  "datoviz_root": "/path/to/datoviz",
  "ibl_datoviz_root": "/path/to/ibl-datoviz",
  "anatomy_root": "/path/to/ibl-anatomy",
  "library": "/path/to/libdatoviz.so",
  "bundle": "/path/to/paper-ephys-atlas/build/media/w39/manifest.json",
  "datoviz_commit": "reviewed source commit",
  "library_sha256": "reviewed native library SHA256"
}
```

Use `.dylib` on macOS. The launcher preserves the virtual-environment executable,
pairs the selected Python facade with the specified library, and rejects a
changed source commit or library hash. A receipt identifies the selected bytes;
it does not prove which revision produced a native build. Revalidate and update
the receipt when intentionally upgrading to RC3. Runtime requires NumPy,
Datoviz, ibl-datoviz and ibl-anatomy. The launcher never builds, installs,
switches branches or approves direnv.

## Validation and remaining work

The October 13 legacy-preview validation below is historical; current recording
profiles and completed exports are described later in this document.

CPU checks cover source integrity, channel alignment, signed values, palette
rounding, coordinate/slice alignment, envelope winding and closure, AP playback,
panel layout, retained uploads, runtime forwarding and callback cleanup:

```sh
PYTHONPATH=sources .venv/bin/python -m pytest sources/media/tests -q
.venv/bin/ruff check sources/media
git diff --check
```

Synthetic arrays occur only in tests. The prepared real bundle contains 399,164
channels. After the October 13 reboot, both native apps render on the RTX 5090
with the receipt's unchanged source and library. All three presets, feature
changes, AP endpoints, native input-router dragging and wheel zoom, playback
state changes, and 960×540/1600×900 resizing were exercised. The scientific
environment passes 51 CPU tests. Logs and previews are in ignored
`build/media/live-review/`; see `NEXT_STEPS.md` for the evidence and limits.

The shared `ibl-datoviz` point and sampled-plane components now own these layers.
Points use ordinary alpha blending with depth testing and no depth writes. The
sampled plane explicitly uses image-overlay rendering: XYZ placement does not
give this family 3D depth testing or writes. The brain mesh retains WBOIT. Mixed
point/plane transparency and depth-correct plane cutout remain upstream acceptance
gates. Unsupported requested WBOIT or plane depth fails rather than silently
substituting preview behavior. Colorbars use five spaced ticks; amplitude labels
are in µV, with source values and normalization still in V.

Native GUI rendering and bounded window cleanup pass. Actual desktop clicks on
every GUI widget and subjective responsiveness have not been exhaustively
tested. The Vulkan validation layer is unavailable, so a clean runtime log is
not Vulkan validation-layer evidence. The current local source remains newer
than ibl-datoviz's frozen package pin; this run does not establish RC3 support.

## Deterministic video previews

[VIDEO_SPEC.md](VIDEO_SPEC.md) retains the original 18-second/720p storyboards
and the current short-retina override. Recording CLI defaults are now native
2560×1440 at 30 fps: features 360 frames/12s with 120-frame holds, sweep 300
frames/10s including both snapped AP endpoints. `timeline.py` computes absolute
camera/scientific state directly from frame index. The low-level historical
540-frame default remains for old callers. Production design and scientific
signoff remain pending.

Prepare a complete frame plan without importing native bindings:

```sh
PYTHONPATH=sources .venv/bin/python -m media.recording \
  --bundle build/media/w39-allen-root/manifest.json --mode features \
  --output build/media/my-feature-plan
PYTHONPATH=sources .venv/bin/python -m media.acceptance \
  --bundle build/media/w39-allen-root/manifest.json \
  --output build/media/my-acceptance-cases.json
```

The acceptance manifest describes 72 real-data cases: three AP positions,
front/back/edge camera poses, each feature/mode, and two transparent draw orders.
Their scientific hashes and masks are prepared by this CPU tool. It does not
perform native comparisons; completed native draw-order evidence and its user
acceptance are documented in `NEXT_STEPS.md`. Other depth acceptance remains
separate.

Generate a reviewable CPU acceptance report around those same 72 cases:

```sh
PYTHONPATH=sources .venv/bin/python -m media.acceptance_report \
  --bundle build/media/w39-allen-root/manifest.json \
  --output build/media/my-acceptance-report
```

Open `report.md` for the two contact sheets and profile statuses. `report.json`
contains all 72 cases, their shared slice reference IDs, scientific provenance,
bundle/source hashes and image hashes. Twelve slice images are shared across
the camera and draw-order cases; the CPU images do not render those inputs.
The report verifies that each reference matches the case's exact slice and plane
hashes. It rejects existing output directories and aborts without `report.json`
if source, manifest or generated image bytes change during the run.

The default `--profile cpu-reference` completes reference preparation with exit
code 0 while native acceptance stays pending. `--profile shared-wboit` or
`--profile plane-depth-cutout` writes the same CPU evidence with an explicit
`pending-unsupported-profile` result and exits 2. These profiles perform no native
capture or acceptance comparison. Use a new output destination for each run;
`--dpi 50` provides smaller contact sheets for a quick check.

Recording needs the component-enabled ibl-datoviz checkout, NumPy, jsonschema
and Pillow in the configured environment. The workstation has a separate ignored
`build/media/video-runtime` environment and `runtime-video-candidate.json` receipt;
the ordinary interactive runtime does not supply Pillow. On another workstation,
prepare an isolated environment and your own receipt; do not alter shared environments.

```sh
python -m sources.media.launch recording \
  --config build/media/runtime-video-candidate.json --mode features \
  --output build/media/my-feature-preview --capture-preview
python -m sources.media.launch recording \
  --config build/media/runtime-video-candidate.json --mode sweep \
  --output build/media/my-sweep-preview --capture-preview
PYTHONPATH=sources .venv/bin/python -m media.export \
  build/media/my-feature-preview --output build/media/my-feature-preview.mp4
```

Use `--frame-count 12 --width 960 --height 540` for a short capture check. All
output destinations must be new. The native scene stays alive across frames;
owner-thread updates precede `render_once` and synchronous RGBA readback. Captured
state is checked against the plan without repairing stale state. Frames have
provisional scientific identifiers and AP readouts, with no interactive controls.
Source or library changes during capture abort it without a success manifest.

`plan.json`, `capture.json` and the adjacent MP4 JSON receipt retain scientific
hashes, source receipts, actual component limits, and output hashes. FFmpeg/ffprobe
must be on PATH. Export verifies PNG hashes/dimensions and encoded frame count,
duration, rate, dimensions and H.264/BT.709 limited-range YUV420 metadata. Encoding
is lossy; its RGB values are not byte-identical to scientific reference PNGs.
The preview status is preserved through export. Publication through ibl-media
and final mixed-transparency/depth acceptance remain separate steps.

## Explicit physical recording profiles (October 26 follow-up)

The historical preview above remains available as `legacy-preview` (the default).
The current package additionally exposes physical textured planes and WBOIT
points. Request these explicitly; no failed native profile falls back to overlay:

- `--render-profile shared-wboit`: envelope, points and physical plane use WBOIT;
  the separate 2-D prediction panel remains an overlay.
- `--render-profile plane-depth-cutout`: physical plane uses alpha mask (cutoff
  0.5) and depth writes; points/envelope use WBOIT. This is a diagnostic profile,
  not a new accepted opacity design.
- `--reverse-order`: reverse attachment of all three 3-D transparent families.

Use a **new ignored receipt** selecting an audited existing source/facade/library
pair, not a refreshed hash on the stale October 13 receipt. Run the package's
strict doctor, ctypes ABI validation and focused geometric native tests first.
Never rebuild, switch shared checkouts or change dependency pins for recording.
A receipt does not independently certify the build's origin.

With the Vulkan environment configured and a private display on headless Linux:

```sh
RUN=build/media/my-new-review
mkdir -p "$RUN"
# Create $RUN/runtime-candidate.json using the schema above after auditing it.
xvfb-run -a python -m sources.media.launch native_acceptance \
  --config "$RUN/runtime-candidate.json" --output "$RUN/native-probes"
for MODE in features sweep; do
  xvfb-run -a python -m sources.media.launch recording \
    --config "$RUN/runtime-candidate.json" --mode "$MODE" \
    --render-profile shared-wboit --capture-preview --output "$RUN/$MODE"
  PYTHONPATH=sources .venv/bin/python -m media.export "$RUN/$MODE" \
    --output "$RUN/$MODE.mp4"
done
PYTHONPATH=sources .venv/bin/python -m media.review_packet \
  --bundle build/media/w39-allen-root/manifest.json \
  --features "$RUN/features" --sweep "$RUN/sweep" --output "$RUN/packet"
```

First use `--frame-count 12 --width 960 --height 540` with a separate diagnostic
destination. Current recording defaults are 360 feature frames/300 sweep frames,
30 fps and 2560×1440; the 540-frame/720p descriptions below are historical.
`native_acceptance` compares the 72 real scientific cases in both draw orders,
repeats captures to test settling, isolates fixed-camera feature updates, checks
linked AP updates, and probes invisible plane texels with labelled negative
controls. Diagnostic altered texels never replace scientific bundle data or
appear in review exports. Native geometric package tests remain necessary to
establish depth ordering, mask cutoff and depth writes independently.

`review_packet` rechecks every PNG, scientific frame state, export receipt and
ffprobe metadata, then creates the specified boundary contact sheets and edge/
overlap stills. Its result is technical evidence, **not** scientific/editorial
signoff or normal-speed motion acceptance. Review both encoded MP4s manually;
confirm camera, framing, opacity, orbit/loop, snapped sweep, caption wording,
amplitude units and the final immutable snapshot before publication. Outputs
stay under ignored `build/`; no canonical asset or ibl-media publication occurs.

### Historical October 26 fixed-layout presentation check

The native panels now reserve a 96 px header at 720p, with 30 px bold titles in
recorded frames. Pillow must be able to resolve `DejaVuSans.ttf` and
`DejaVuSans-Bold.ttf` (install the DejaVu Sans system fonts if missing); no silent
small/default-font substitution is made. Interactive panels reserve the same
header and use the same fixed native gutter; the existing interactive GUI still
shows the feature/AP. Native colorbar ticks, exact LUT, domains and unit titles
remain native in both paths. The gutter is sized once from every feature's ticks,
with a minimum 160 px reserve and fixed label lane, because native reserve is a
content-aware minimum rather than an exact width.

Before a full recording, run the bounded real-bundle presentation diagnostic at
full 1280×720 resolution (using the same audited runtime and Vulkan environment):

```sh
xvfb-run -a python -m sources.media.launch presentation_check \
  --config "$RUN/runtime-candidate.json" --output "$RUN/diagnostic"
```

This captures actual full-timeline boundaries, compares native resolved plot
rectangles and projection matrices, verifies pixel-exact colorbar ramps and
repeated captures, and checks fixed-camera envelope pixels across all three
features with colored families hidden **only in labelled diagnostics**. Full
recordings record native rectangles/matrices on every frame and reject layout
changes. `review_packet` revalidates that evidence; older captures without layout
receipts are explicitly labelled as such. Do not rerun the broad transparency or
package suite solely for a presentation change; preserve its separate strict
real-workload draw-order failure and outstanding scientific/manual gates.

## Short native 1440p exports (current recording CLI defaults)

`recording` now defaults deliberately to **2560×1440, 30 fps**, with **360
frames / 12 s features** (120-frame holds, cuts at 4/8 s, one complete orbit
without a duplicate closing pose) and **300 frames / 10 s sweep** (fixed camera,
both actual bundle AP endpoints included and snapped by the controller).
`VideoTimeline`'s low-level historical 540-frame default remains for old callers;
CLI options override dimensions, FPS and count explicitly for repeatability.
Existing captures are never reused or resized. Scientific PNGs are the lossless
render masters; H.264/YUV420p MP4 is a lossy, Mac-compatible viewing derivative.
Export uses CRF18 and the slow preset by default; `--crf 16` is a higher-bitrate
option. No H.264 4:4:4 requirement is introduced.

The October 26 exports used the following historical geometry, superseded by the
November 11 design revision above. At1440p that presentation was 2× its 720p baseline: 192px header,
60px bold title, 320px fixed colorbar gutter, 40px native ramp, 24px plot gap,
64px outer margins, 24px tick labels, 32px colorbar title and doubled point sizes.
The audited prebuilt colorbar API has **no font-size fields** and hardcodes native
12/16px text. Therefore capture **explicitly replaces only the gutter's text/tick
strokes with fresh target-resolution DejaVu Sans glyphs**, using the real native
plot rectangle and the same exact five values/labels/units. The native ramp,
LUT, domains, camera, data and plot pixels are retained without resizing. Native
interactive colorbar text remains the API's fixed size; this is a capture
composition, not a claim to have changed the native engine. Missing layout/fonts
fail rather than silently selecting small or resized text.

From the repository root, with an audited local runtime receipt (see above) and
the compatible prebuilt Vulkan environment already enabled:

```sh
RUN=build/media/retina-short-20261026  # choose a NEW run directory on repeat
CONFIG="$RUN/runtime-candidate.json"
xvfb-run -a python -m sources.media.launch presentation_check \
  --config "$CONFIG" --width 2560 --height 1440 --output "$RUN/diagnostic"
for MODE in features sweep; do
  COUNT=360; test "$MODE" = features || COUNT=300
  xvfb-run -a python -m sources.media.launch recording --config "$CONFIG" \
    --mode "$MODE" --width 2560 --height 1440 --fps 30 --frame-count "$COUNT" \
    --render-profile shared-wboit --capture-preview --output "$RUN/videos/$MODE"
  python -m sources.media.export "$RUN/videos/$MODE" \
    --crf 18 --output "$RUN/videos/$MODE.mp4"
  ffmpeg -v error -i "$RUN/videos/$MODE.mp4" -f null -
done
python -m sources.media.review_packet --bundle build/media/w39-allen-root/manifest.json \
  --features "$RUN/videos/features" --sweep "$RUN/videos/sweep" --output "$RUN/packet"
```

The CPU export/packet commands need NumPy and Pillow (the isolated video Python
may be used with `PYTHONPATH=sources` and `-m media.export`/`media.review_packet`).
`review_packet` derives all boundary indices from the shot count: features
0/119/120/239/240/359; sweep 0/1/149/150/151/298/299. It recomputes every scientific
state and verifies every PNG, actual ramp hash and native viewport/camera receipt.
PNG/frame counts, MP4 receipt/hash and ffprobe metadata are checked; full FFmpeg
decode is a separate command above. These technical checks never imply scientific,
editorial, normal-speed motion or strict native draw-order acceptance.

## Lossless WBOIT investigation (not an acceptance override)

`transparency_capture` replays all 36 scientific grid pairs at native 2560×1440
and 13 states from the **actual** short-video plans. It requires the same bundle,
validated prebuilt source/facade/library receipt and compatible GPU environment;
it never builds native code. It requires exact settled repeats, original-video
native RGBA hashes, matched native geometry and invariant scientific inputs.
The names inherited from the old CPU cases describe points/plane order, but the
renderer reverses **mesh, points and plane**, not just two families.

Choose fresh ignored output directories; existing evidence is never overwritten:

```sh
RUN=build/media/my-new-transparency-investigation
CONFIG=build/media/my-audited-runtime.json
VIDEOS=build/media/retina-short-20261026/videos
xvfb-run -a python -m sources.media.launch transparency_capture \
  --config "$CONFIG" --video-root "$VIDEOS" --output "$RUN/baseline"
xvfb-run -a python -m sources.media.launch transparency_capture \
  --config "$CONFIG" --video-root "$VIDEOS" --ablate "$RUN/baseline/results.json" \
  --output "$RUN/ablations"
# Optional bounded follow-up of an actual captured outlier (not a new search):
xvfb-run -a python -m sources.media.launch transparency_capture \
  --config "$CONFIG" --video-root "$VIDEOS" --ablate "$RUN/baseline/results.json" \
  --case-id video-features-000240 --output "$RUN/video-outlier"
PYTHONPATH=sources "$ANALYSIS_PYTHON" -m media.transparency_packet \
  --reports "$RUN/baseline/results.json" "$RUN/ablations/results.json" \
    "$RUN/video-outlier/results.json" \
  --old build/media/autonomous-20261026/native-final-verified/results.json \
  --output "$RUN/packet"
```

`ANALYSIS_PYTHON` is any existing compatible Python with NumPy/Pillow. The packet
builder creates all quantitative/image evidence and an offline `index.html`.
Add the investigation's authored `REPORT.md` and `SOURCE_AUDIT.md` alongside it
before delivery (the viewer links to those documents). Run its `validate()` after
adding documents to refresh `SHA256SUMS`; validate HTML document links too.
No server, network access, browser canvas readback or image fetch API is needed.
Identical PNG bytes are shared by relative path; all exact A/B cases are retained.
Ordinary cases have optional location boxes; diagnostic cases use heatmaps/top
coordinates instead. Crops retain original RGB and offer nearest-neighbour4×;
raw absolute RGB deltas, labelled heatmaps and ×32 views are separate diagnostics.
Alpha metrics, raw channel histograms, whole-ROI and changed-pixel statistics,
8-connected components, strict failures and both severity/area ranks are retained.
Earlier640 evidence has no recorded native ROI: its ROI fallback is explicitly
full-frame, not a reconstructed or resolution-controlled comparison.

Ablations use all three singles, all three pairs and all-three, with deterministic
100%/25%/≈6.25% point rows. They never change source arrays or export videos.
Subsets, quarter-alpha, zero/hidden and reversed-point-record controls are
**nonproduction diagnostics**, not proposals to remove scientific channels.
`select_ablations()` picks a max-delta grid tie, broadest grid case and broadest
video case; `--case-id` can add a bounded actual max-delta follow-up. No candidate
can be claimed without independently validating its source/library/facade receipt.
This tooling reports failures; it never changes the ≤1 RGBA8 gate.

Focused CPU checks (existing environments; no native build required):

```sh
PYTHONPATH=.:sources:"$IBL_DATOVIZ_ROOT":"$ANATOMY_ROOT/src" \
  .venv/bin/python -m pytest -q sources/media/tests tests
.venv/bin/ruff check sources/media
.venv/bin/ruff format --check sources/media
git diff --check
```

The completed October 26 investigation is under ignored
`build/media/transparency-investigation-20261026/`. Transfer `packet.tar.gz`;
extract and open `packet/index.html` in Safari/Chrome, or use `packet/Preview/`
PNG sheets/crops in Preview. `REPORT.md` records the user's acceptance of the
small draw-order discrepancy for the current videos. The strict threshold,
renderer and baseline are unchanged; final motion and scientific acceptance
remain pending.


## Repeat the redesigned capture

Use a new ignored output directory and an audited runtime JSON as above. The
recording/diagnostic/export commands are unchanged. Both paper apps reserve the
new scientific view geometry; branded labels are explicitly composed in capture.
Native interactive text still uses the prebuilt API's fixed-size fonts.

The original runtime's shared `ibl-datoviz` checkout has since evolved. The
November 11 run therefore uses an isolated detached worktree at the original
`6a29c332ecb048db5e64853d67780ad3cf8657d5` commit, recorded in its runtime JSON.
All 46 package, 11 Datoviz and 18 anatomy source files match the October 26 capture,
as does the audited native library. The shared checkouts, pins and environment
were not changed. Never silently point an old receipt at incompatible source.

Before full capture, run `presentation_check` at target size. It now requires at
least 200 distinct native ramp colors, in addition to settled repeats and exact
invariant ramp/layout checks. Full captures reject font/logo asset changes as
well as Python/native changes during recording. Keep the new run's
`design-verification.json`, `independent-review.txt`, export receipts and lossless
PNG masters beside the MP4 viewing copies. The local `verify-design.py` audits
all-frame clearance and exact scientific continuity against the October 26 plans.
