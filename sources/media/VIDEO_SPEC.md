# ElectRA paper videos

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
Earlier exports, audit evidence and raw scientific inputs remain preserved.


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


**Status (November 11, 2026):** both redesigned short-retina review exports are complete.
The October 26 override at the end of this document governs current dimensions,
durations and feature boundaries: native 2560×1440 at 30 fps, features 12s and
sweep 10s. The 18s/720p storyboards and frame indices below are historical.
Use `NEXT_STEPS.md` for the current review checklist and acceptance record.

## Implemented design revision — November 11, 2026

The independent design audit is implemented on the existing
`feature/datoviz-media` branch. The October 26 exports remain comparison artifacts.
New renders are in `build/media/design-revision-20261111/`; the independent visual
reviewer accepted the sampled design at full size and 720p. Final motion,
scientific and delivery decisions remain separate.

The first revision uses a white scientific canvas with bundled Inter Regular
and Semibold, the authentic IBL Core logo, navy `#004D89` headings and restrained
cyan `#009FD7` rules. The logo supplies the magenta accent. Keep the exact
scientific Viridis LUT, signed source values, fixed scalar ranges, channel
population, W39 inputs, shot lengths, camera orbit count and snapped AP endpoints.

Starting targets at 2560×1440 (scale proportionally at other capture sizes):

- Shared 80px horizontal inset; 320px header and 112px footer reservations. Align panel
  headings and notes to actual native plot rectangles, and give AP one fixed
  right-aligned metadata position.
- Main title 64px Semibold; panel headings 40px Semibold; essential notes, AP
  and colorbar ticks 32px Regular. Explicit font assets replace system fallback.
- A fixed compact vertical native colorbar, approximately 640px high and 32px
  wide, with five exact ticks and a horizontal feature/unit heading. Identify
  its shared role in the sweep. Native LUT pixels remain native; only text and
  branding are composed at target resolution outside scientific plot rectangles.
- Fit and center the entire feature orbit with at least 64px content clearance
  inside each plot at 1440p. Do not enlarge the brain simply to fill lateral
  whitespace. Balance the two sweep content columns after reserving the legend;
  preserve physical slice aspect ratio and fixed fitting throughout the sweep.
- Explain points versus regional plane explicitly; distinguish recorded channels
  from the learned prediction. Scientific wording remains subject to final signoff.

A native still-frame prototype was reviewed at full size and 720p display size,
then both complete exports were regenerated. The visual
reviewer is GPT-6.1 Sol at high effort; implementation uses GPT-6.1 Sol at medium
effort. One implementation writer owns each file; the main agent owns integration,
native capture and commits. No effort above high is used.

The changing AP annotation uses one fixed baseline derived from the bundled
font's reference metrics. Do not vertically anchor changing numeric strings to
their ink bounds: rounded digit overshoots shift the static AP/mm glyphs. The
regression check compares those static letters pixel-for-pixel across signed
coordinates at both 720p and 1440p; verify the encoded AP position as well.

Acceptance requires settled boundary captures, fixed native plots and legend
across feature changes, full-orbit content clearance, constant sweep camera,
correct slice aspect, source/asset provenance, all-frame scientific/hash checks,
valid MP4 metadata and full decodes. Record independent visual findings and any
remaining normal-speed playback, scientific and editorial decisions separately.
Keep the accepted small WBOIT draw-order limitation documented without changing
its diagnostic tolerance. Appearance, orientation cues, timing changes and
outreach title/end cards are follow-ups only if the first comparison supports them.

The original October 13 defaults describe deterministic implementation and
review. They do not set final editorial, codec, color-management or publication
settings. The current W39 bundle is for development; select and freeze the final paper snapshot before
production.

The videos use the white-background native scenes described in `README.md`.
Keep the recorded image free of application controls, cursor and desktop chrome.
GUI controls remain available during interactive review, outside the capture.

## Shared development defaults

- Frame rate: **30 fps**.
- Frame size: **1280 × 720** pixels, landscape.
- Shot duration: **18 seconds** at 30 fps: `N = duration × fps = 540` frames,
  indexed `0…539`. Frame timestamp is `t = frame_index / fps`; the last sample
  is at `17.9667 s`, and 540 encoded frames give an 18-second stream. These are
  timeline defaults, not a final delivery profile.
- Use deterministic state derived from integer frame index. Capture must wait
  until the requested scientific state and camera pose are present in that
  frame. A final-frame snapshot alone does not establish recording correctness.
- Use a clean, white composition with unobstructed anatomy, channels, sampled
  planes, colorbars and captions. Keep camera and data motion smooth; use direct
  cuts between the two videos unless editing review selects another transition.

The current named presets (`balanced`, `channels-first`, `slice-first`) are
starting appearance variants, not accepted production looks. Review the live
GPU captures for transparency, label legibility and framing before choosing
camera and opacity values. Preserve the physical aspect ratio of the sweep's
right-hand slice. Do not change scientific inputs, palette or scalar ranges to
make a shot look more dramatic.

## Video 1: regional channel features

Show the bilateral channel point cloud and the regional feature plane at a
fixed **AP = −1200 µm**. Hold the camera target and distance fixed while making
one full **360° orbit over 18 seconds**. The angle is `360° × i / 540` for frame
index `i`; frame 539 is at 359⅓°, omitting a duplicate closing pose. Playback
returns to the starting orientation across the loop boundary. Orbit direction
and starting angle are provisional and should be chosen from the reviewed camera
poses.

Cycle three features in this order, holding each for six seconds:

| Timeline | Frames at 30 fps | Feature label |
| --- | ---: | --- |
| 0–6 s | 0–179 | LF RMS |
| 6–12 s | 180–359 | AP RMS |
| 12–18 s | 360–539 | Spike amplitude |

Feature changes occur at frame 180 (6 s) and frame 360 (12 s). Each feature
holds for exactly 180 frames. Frame 539 is the final encoded sample at 17.9667 s.

Suggested on-screen identifiers: feature name, AP position, colorbar with
units, and a concise note that regional values are pooled bilateral regional
means displayed on both hemispheres. The plane colors represent regional
summaries, while point colors represent actual channel values. Do not describe
the regional plane as a local average of points near the plane.

## Video 2: linked channel and predicted LF RMS sweep

Show the 3D channel cloud with the sampled LF RMS prediction slice in a second
panel. Keep the camera stationary for the complete 18-second shot. Move one AP
coordinate anterior-to-posterior over the full AP bounds of the prepared bundle.
The same snapped AP coordinate must control the plane, prediction slice,
proximity fading and position readout on every frame.

For 540 frames, let `i` be the frame index. Before voxel snapping, calculate
`AP(i) = AP_max − (AP_max − AP_min) × i / 539`. AP increases anteriorly, so
frame 0 is the anterior bound (`AP_max`) and frame 539 is the posterior bound
(`AP_min`), including both physical endpoints. All intermediate requested
values are evenly spaced in time; use the controller's documented voxel-center
snap for the actual displayed AP. Bounds come from the selected bundle, not
hard-coded W39 values. Report the actual snapped coordinate in the readout.

Suggested identifiers: “LF RMS”, “predicted LF RMS” on the prediction panel,
the current AP coordinate, a shared-range colorbar with units, and a note that
channel-point alpha encodes distance from the current AP plane. The prediction
is a learned spatial prediction, not a smoothed rendering of the displayed
channels. Zero-valued W39 outside-brain sentinels, nonfinite values and invalid
regions are transparent; confirm these policies against the final snapshot.

## Scientific definitions and caption drafts

Use these definitions when preparing captions, then confirm exact wording and
release references against the manuscript and final immutable data snapshot:

- “Regional feature values are arithmetic means of pooled bilateral channel
  observations; each regional mean is shown on both anatomical hemispheres.”
- “Channel points show individual channel values.” For the sweep, point
  opacity fades with Gaussian distance from the current AP plane. This alpha
  encodes proximity, not uncertainty or measurement confidence.
- “The LF RMS slice shows a learned spatial prediction.” Do not imply that the
  volume is interpolated from or smoothed over the visible points.
- RMS values are in dB relative to volts. Spike amplitude retains signed source
  values. The current W39 release descriptor lacks amplitude units; the local
  `V` overlay follows a pinned waveform definition and still needs scientific
  review. Keep the amplitude unit overlay out of final publication until that
  review is complete. If approved, review whether an on-screen µV conversion is
  preferable; any conversion must preserve signed values and be stated clearly.
- Color ranges are fixed per feature from the published channel population's
  5th and 95th percentiles, and remain fixed while the camera or AP position
  moves. Predicted slices use those same ranges. Values clamp only for color
  presentation; source values are unchanged. Verify the final snapshot's
  ranges and palette provenance before rendering.

## Acceptance frames and gates

Review rendered frames at least at the following indices, plus the complete
motion at normal playback speed:

- Video 1: frames 0, 179, 180, 359, 360 and 539. Check feature boundaries,
  near-complete orbit motion, loop closure across playback, label and unit
  changes, channel visibility and plane readability from front, back and
  edge-on views.
- Video 2: frames 0, 1, 269, 270, 271, 538 and 539. Check anterior and
  posterior bounds, monotonic anterior-to-posterior travel, interior sampling,
  voxel snapping, synchronized panels, proximity fading, transparent holes and
  stationary camera.
- For both: inspect representative transparency overlap, white-background
  color contrast, colorbar ticks/units, crop, panel alignment, legible captions
  and absence of controls, cursor or desktop chrome. Compare data colors and
  ranges to the CPU gallery references where positions match.

Before a production export is accepted, require: a final immutable snapshot and
verified provenance; scientific caption and amplitude-unit review; accepted
camera/appearance design; deterministic integer-frame timelines; a capture
barrier proving each frame contains its requested state; and export checks for
frame count, duration, dimensions, frame rate, color and playback. Record the
snapshot identity, code/environment receipts, timeline settings and output
hashes alongside the export. Review the encoded video itself, not only still
frames. Final codec, pixel format, color profile, bitrate, transitions and
delivery container remain to be selected with editorial review.

## Scope

The required shots use the reference envelope, arbitrary channel points,
sampled plane and deterministic capture. Independent 3D region highlights,
hemisphere cutaways, insertion trajectories, direct item picking, volume
rendering and notebook integration are optional additions. They are not
prerequisites for either storyboard above.

## Approved presentation follow-up — October 26 2026

Keep a fixed 96 px header at 720p, with a fixed-position **30 px bold** feature
name: LF RMS, AP RMS or Spike amplitude. Sweep uses LF RMS as the main title,
Measured channels / Predicted LF RMS as panel labels, and a separate AP readout.
Scientific notes are smaller. Titles change directly, without layout animation.
The header is reserved in native panel geometry, not painted over anatomy.

Size one native colorbar gutter for the worst tick labels/units across all three
features (minimum 160 px). Native `reserve_px` is a lower bound: content-aware
margins can exceed it. A shared padded tick-label lane also fixes the rotated
colorbar title position. Keep the actual plot rectangle, projection/framing and
colorbar ramp constant at feature changes; retain the intended orbit, sweep,
scientific ranges, units, palette and rendering profile. No cropping/rescaling of
native captures is used. This presentation approval does not waive the strict
real-workload draw-order failure or final motion/scientific review.

## Current short-retina override — October 26, 2026

Recording CLI defaults supersede the historical 18s/720p review targets:
2560×1440 native capture, 30 fps; features 360 frames/12s with 120-frame holds
and 4s/8s cuts; sweep 300 frames/10s including both snapped actual AP endpoints.
One feature orbit, fixed sweep camera, unchanged scientific state/ranges/LUT.
All presentation geometry is 2×; see README for the explicit capture-side
colorbar text composition required by the prebuilt API's fixed native font sizes.
Primary viewing files are CRF18 slow H.264/YUV420p; retain the lossless PNG
sequences as scientific render masters. No rescaling of prior 720p exports.
Final motion, scientific and delivery acceptance remain pending. After Mac
image review on October 26, the user accepted the small WBOIT draw-order
discrepancy for these two videos. The strict numerical gate remains failed with
unchanged tolerance as a documented limitation; further native precision work
is optional for these exports. This acceptance does not establish other depth
acceptance or approve publication.
