# Ephys Atlas paper videos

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
