# Ephys Atlas media implementation handoff

## Ubuntu typography throughout — November 12, 2026

The latest successful delivery is `build/media/ubuntu-typography-20261112/site/` on
fractal; the local `build/media/latest/{features,sweep}.mp4` files are updated.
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


**Current status:** the November 11 design revision is implemented and both full
review videos have been regenerated on `feature/datoviz-media`. Independent
GPT-6.1 Sol high review accepted the sampled layout/readability at full size and
720p. Final scientific, normal-speed playback and delivery acceptance remain
separate. Older validation and planning sections are historical evidence.

## Design revision complete — November 11, 2026

New artifacts: `build/media/design-revision-20261111/`, with
`videos/{features,sweep}.mp4`, lossless PNG sequences, native/export receipts,
`packet/`, `review.html`, `design-verification.json` and `independent-review.txt`.
The design specification is in `VIDEO_SPEC.md`. Implementation used GPT-6.1 Sol
medium; independent visual review used GPT-6.1 Sol high as requested.

Changes: bundled Inter fonts and authentic IBL logo; shared navy/cyan hierarchy,
fixed text positions, equal sweep columns, explicit point/plane/prediction labels,
compact native colorbar with horizontal labels, and a fixed full-orbit camera fit.
The original fixed sweep view and scientific states are preserved. The CPU suite
passes 148 tests with zero skips; lint/format/whitespace and bounded native app
startups pass. Technical all-frame/export evidence is stored in the run directory.

The shared package checkout had changed API since October 26. This run uses an
isolated detached checkout of the original 6a29c33 package revision. All 75 audited
dependency Python files and the native library match the earlier capture. No
shared source, dependency pin, native build or environment was changed. The old
review exports and packets hash-verify unchanged. Earlier package branch names
below are historical context, not instructions to switch the shared checkout.

## Current video checklist — November 11, 2026

The sweep AP label now uses a fixed typographic baseline, resolving the reported
1–2px vertical movement as digits change. The latest sweep is
`build/media/ap-baseline-fix-20261111/videos/sweep.mp4`; the feature export remains
in the design-revision run. `baseline-verification.json` in the correction run
records all-frame AP glyph stability and exact native/scientific continuity.
The current CPU suite passes 150 tests, including the reproduced jitter regression
at both 720p and 1440p. Earlier design-review runs remain comparison evidence.


The current pair is the design-revision `features.mp4` (12 seconds) and the
AP-baseline-fix `sweep.mp4` (10 seconds), both native 2560×1440 at 30 fps. Deterministic capture,
fixed layout, all-frame scientific/hash checks, export metadata and full decode
checks are complete; the current CPU suite passes 150 tests with zero skips.

Remaining work:

1. Review both encoded MP4s at normal speed on Mac. Check feature cuts at 4/8s,
   orbit speed and loop boundary, sweep endpoints and linked motion, framing,
   overlap, colorbars and text. Still-image review does not establish motion
   acceptance. The feature camera was refit for at least 64px internal clearance
   at 1440p across the complete orbit. Measured feature margins are
   597/78/597/82px left/top/right/bottom; the previous closest margin was 9px.
2. Approve scientific captions and units against the manuscript: bilateral
   pooled means, learned LF RMS prediction, proximity fading, signed amplitude
   values and µV labels, RMS dB reference, fixed ranges and palette provenance.
3. Select and freeze the final immutable paper snapshot. W39 remains the
   development selection; render and validate again if approved inputs change.
4. Approve final presentation and delivery settings, then separately authorize
   publication through ibl-media. Current MP4s are CRF18 slow H.264/YUV420p viewing
   copies; retain the lossless scientific PNG masters and provenance receipts.

The October 26 Mac image review accepted the small WBOIT draw-order discrepancy
for these two videos. The strict numerical diagnostic remains failed, with its
original tolerance and evidence preserved. Further native precision work is
optional for these exports; other depth/native acceptance gates remain separate.

Sections below retain dated implementation history. Their older requests to add
timelines, synchronized capture and export, or resolve this video discrepancy,
are superseded by the completed exports and acceptance recorded above. The
original run packets/checklists are preserved as evidence; use this checklist
and the acceptance entry below for current status.

## Cross-repository context

Continue paper production tooling on `feature/datoviz-media` and all package
work on ibl-datoviz's single `feature/datoviz-v04` branch. Older package branch
names below identify historical batches; those branches have been consolidated.
Region/hemisphere appearance, multiple independent insertions and volume-free
navigation are implemented in the package. They are optional for these videos.

The follow-up implements reproducible restored-feature examples, an
acceptance-report runner and an isolated installed-wheel CPU check. Shared
mesh/point/plane transparency and depth-correct sampled planes remain Datoviz
gates. The current video checklist above governs remaining video review.

## User acceptance of the video draw-order discrepancy — October 26, 2026

After reviewing the lossless comparison images in the local browser on the Mac,
the user confirmed that the differences look satisfactory and accepted this small
rendering discrepancy for the current two videos. Record it as a documented
limitation; further precision investigation or a native fix is not required for
these videos on the basis of this discrepancy alone.

This decision covers the current fixed-order W39 review renders and the reviewed
order-comparison evidence. The strict <=1 RGBA8 diagnostic still fails; its results
and tolerance remain unchanged. Point-record reversal reaching delta14 remains a
separate diagnostic caveat. Finite-precision accumulation is the leading explanation,
not proven causality. No renderer, scientific values, native baseline or videos
were changed by this acceptance. New material rendering changes should be evaluated
on their own evidence. Final scientific captions/units, immutable paper snapshot,
production presentation/delivery and publication remain separate decisions.

## Lossless WBOIT significance investigation — October 26, 2026

The authorized investigation is complete under ignored
`build/media/transparency-investigation-20261026/`; videos and earlier runs are
unchanged. Native/package/main sources, dependency pins and baseline are unchanged.
No native build, tolerance change, baseline promotion or publication occurred.

- All **36 original scientific pairs rerendered at 2560×1440** still fail the
  strict ≤1 RGBA8 gate: max RGB6, **11,015 pixels >1**, 0.008300% of compared
  full-frame pixels (0.014078% of actual 3-D scene ROI). Alpha is identical.
- **13 exact short-video states** use the 360/300-frame plans, not540:11 strict
  failures, max RGB**7** at features240;1,878 pixels >1, 0.003919% full frame.
  Every A image exactly matches its original video's native RGBA hash and layout.
  All266 new capture states have exact settled repeats; no temporal-flicker test.
- **84 focused diagnostic pairs** isolate all singles/pairs/full3 families,
  100%/25%/≈6.25% deterministic points, alpha/hidden controls and associated
  point-record reversal. Zero-alpha equals hidden exactly in24 comparisons.
  Mesh+plane contributes interior differences without points; errors are not
  confined to dense point overlap or silhouettes. Point-record reversal reaches
  max14 in a separate diagnostic. Reducing density/alpha is not a monotonic cure
  and is not proposed for the scientific population.
- Read-only source shows RGBA16F/R16F additive accumulation and log-transmittance,
  common WBOIT routing, depth tests and disabled accumulation depth writes.
  Finite-precision accumulation/resolve is the leading inference, not proved
  causality. WBOIT's approximation to sorted transparency is a separate issue.
- Consolidated rc4/integration f99b2e01 was discovered; import/212 ctypes layouts
  pass, but its available binary lacks validated hash-linked source/build origin.
  No candidate comparison or higher-precision result is claimed. Baseline retains
  strict doctor/210 layout evidence and library9116d2ca/source73d0f0bc identity.

`packet/REPORT.md`, `index.html`, `Preview/`, all169 exact historical/new case
pairs, raw/cropped PNGs, static sheets, CSV/JSON, source snapshots and checksums
form a self-contained offline Mac review packet (<200MB, identical assets shared).
Unamplified 1:1 and nearest4× crops are separate from labelled diagnostic maps.
Focused analysis/packet tests and the paper CPU suite pass; file:// browser smoke
opens every case without network/errors. Full details are in `FINAL_REPORT.md`.

**User decision recorded:** the user reviewed the comparison images on the Mac
and accepted this discrepancy for the current videos; see the acceptance entry
above. The strict numerical gate remains failed as evidence of the documented
limitation, rather than an unresolved visual-review blocker for these exports.
Further native precision work is optional. If requested later, start with a
validated RGBA32F/R32F/intermediate-attachment experiment on these exact scenes.
Scientific and motion acceptance remain separate. Portable repeat commands and
explicit candidate restrictions are in README.

## Short native retina exports — October 26, 2026

The current user-authorized follow-up supersedes the earlier 18s/720p targets.
Two fresh **native 2560×1440 / 30 fps** review exports are complete under ignored
`build/media/retina-short-20261026/`; old runs are preserved. Features is **360
frames / 12s**, three 120-frame holds with cuts at 4/8s and one full orbit at AP
−1200µm. Sweep is **300 frames / 10s**, fixed camera and linked snapped actual
AP endpoints +5400…−7750µm. PNGs are lossless scientific render masters;
`videos/{features,sweep}.mp4` are CRF18 slow H.264/YUV420p viewing copies.

All presentation geometry is 2× the earlier baseline, including 60px main title,
320px fixed gutter, native ramp/gaps/margins, annotations and point sizes. Source
and supported facade inspection established that native colorbar fonts are fixed
12/16px without a size setter. Capture therefore explicitly composes fresh
24/32px exact tick/unit text in the reserved gutter, anchored to the actual
native viewport, while retaining the native LUT ramp and all scientific pixels.
No bitmap text resizing, old-video upscaling, native build or pin change occurred.
Native interactive text remains fixed-size; this is a documented capture path.

Validation: **117 CPU tests, zero skips**, lint/format/whitespace, both three-frame
1440p native app startups, settled full-size boundary diagnostics and all-frame
checks pass. All **660 scientific states and PNG hashes** revalidate, as do MP4
hashes/metadata/full decodes. Actual plot rectangles are exactly 2× their earlier
720p equivalents within 0.0001px; normalized model/projection matrices are
unchanged, sweep view stays constant and native ramp pixels are invariant across
all frames. Minimum feature plot margin is 9px (retain for user framing review).
Title/tick crops were inspected at 1:1 against 720p, including encoded tick text;
contact sheets and boundary/edge stills were inspected, not motion accepted.

Evidence: `diagnostic-final/results.json`, `full-layout-results.json`,
`packet/results.json`, `native-font-api-audit.txt`, `FINAL_REPORT.md`,
`DELIVERABLES.sha256` and timestamped `STATUS.md` in the run directory.
`review-packet.tar.gz` packages the contact sheets, edge/overlap stills, results
and manual checklist for copying alongside the two MP4s. Portable repeat commands
and deliberately changed CLI defaults are in README; packet boundaries are now
count-derived instead of assuming 540 frames.

MP4 SHA256:

- Features: `9b5bebac8b7c998cf50f264dd4f6f883861aef60ac63108ca69ce4bd93fdf9f8`
- Sweep: `4d2882fde90303df10ca43587f50a3d27d3c38c56ea554e4b4237430a4004732`

The existing audited prebuilt source/library/facade pairing and dependency bytes
are unchanged. Package remains `6a29c33`; no package/native/main or shared
environment changes. Old original run (1,386 files) and prior presentation run
(1,166 files) preservation hashes pass. Broad native/package suites were not
rerun for this paper-only change. **All 36 strict real-workload WBOIT draw-order
comparisons (max RGBA8 delta6) remain numerically failed** without tolerance
changes; the later October 26 user acceptance above permits this documented
limitation for the current videos. Scientific,
editorial, Mac playback and normal-speed motion acceptance remain with the user;
no publication or canonical asset replacement occurred.

## Fixed-layout presentation follow-up — October 26 2026

The user-requested presentation fix is implemented and both complete videos were
regenerated under ignored `build/media/presentation-20261026/`. The entire
`autonomous-20261026/` original run was hash-verified unchanged for comparison.
No package/native code, dependency pins, shared environment or main branch changed.

- Native attached colorbar reserves are **minimums**, not fixed widths. The renderer
  now sizes one worst-case gutter across all three features (160 px for W39),
  with a shared padded tick-label lane that also fixes native colorbar title
  positioning. Exact native LUT, values, signed µV labels, ticks and units remain.
- Native panels reserve a fixed 96 px title area at 720p. Capture uses a fixed
  30 px bold LF RMS / AP RMS / Spike amplitude title, smaller scientific notes
  and separate AP readout. Sweep uses LF RMS with Measured channels and Predicted
  LF RMS panel labels. Changes are direct cuts, without layout animation.
- `presentation_check.py` captures full-resolution timeline boundaries, requires
  settled repeats and pixel-exact colorbar ramps, and isolates fixed-camera
  envelope pixels across all features. Native plot rectangles, model/projection
  matrices and the gutter are checked on **every** full recording frame and
  revalidated by `review_packet`; sweep native view matrices also stay constant.
  The intended feature orbit is preserved, not frozen. No capture crop or scale
  workaround is used; native interactive layout shares the fixed reservations.

Evidence: `diagnostic-verified/results.json`, `full-layout-results.json`,
`packet/results.json`, `STATUS.md` and `FINAL_REPORT.md` in that run directory.
Both MP4s are `videos/{features,sweep}.mp4`; contact sheets and review checklist
are `packet/{features,sweep}-contact-sheet.png` and `packet/MANUAL_REVIEW.md`.
Both remain 1280×720, 30 fps, 540 frames / 18 seconds, H.264/YUV420P, BT.709 limited.
All 1,080 scientific states/provenance match the originals exactly. All PNG and
MP4 hashes, states, metadata and full decode checks pass. The native ramp is
pixel-exact across all 1,080 frames. Visible content stays inside the plot borders
throughout (closest feature margin 5 px); full-size stills/contact sheets were
inspected for title hierarchy, framing and legibility, not accepted motion.

Validation: **113 paper CPU tests passed, zero skips**, Ruff lint/format and
whitespace passed; both paper apps pass three-frame native startup. The original
audited prebuilt source/library/facade pairing is reused without modifications;
new captures verify identical native-library and dependency Python bytes to the
originals. The broad 72-case transparency/package suites were intentionally not
rerun for this presentation-only change.

**Not production accepted:** carry forward all 36 strict real-workload WBOIT
order failures, max RGBA8 channel delta 6, from the unchanged original native
report. No tolerance was relaxed. Normal-speed encoded motion, scientific
captions/units, physical-plane appearance and final immutable snapshot still need
user review. No canonical asset replacement or media publication was performed.

## Fresh autonomous review packet — October 26 2026

Paper-only migration and review exports are complete on `feature/datoviz-media`.
The existing package `feature/datoviz-v04` remains at `6a29c33`; no package or
native source, shared environment, revision or dependency pin was changed.
October 13 exports and all previous runtime receipts are preserved byte-for-byte.

The stale October 13 runtime was not refreshed. The new ignored run receipt
selects the existing pinned scientific prebuilt checkout `73d0f0bcdd595d2f76e2cdffcc2dd89c25a56858`
with library SHA256 `9116d2cada10cb9802ef2f1c2076bf7b75fc1f781055a6b4124d5ede02fc9b3f`.
Strict package doctor, 210 ctypes ABI layouts, native geometric tests and real
captures validate this exercised Linux pairing, not independently reproducible
build origin, a baseline upgrade or another platform.

Implemented paper fixes/tooling:

- Explicit `shared-wboit` and diagnostic `plane-depth-cutout` recording profiles,
  plus reversed attachment order for all three 3-D families. The original overlay
  remains the explicit/default `legacy-preview`; failures never select it silently.
- Renderer-owned immutable copies of direct mesh attribute uploads. Existing
  component ownership, callback/scene lifetime and synchronous capture stay intact.
- `native_acceptance.py`: 72 real-bundle cases, repeated-capture settling,
  per-family real pixel contributions, fixed-camera feature transitions, separate
  3-D/prediction AP-update pixel evidence and transparent-hole negative controls.
- `review_packet.py`: all-frame scientific recomputation and PNG verification,
  MP4 provenance/ffprobe checks, exact requested contact sheets and edge/overlap
  stills. Portable commands are in `README.md`.

New ignored artifacts are under `build/media/autonomous-20261026/`:

- `videos/{features,sweep}.mp4`, adjacent export receipts, complete PNG sequences,
  frame plans, capture receipts and native/export/decode logs.
- `packet/{features,sweep}-contact-sheet.png`, full-resolution edge/overlap stills,
  `results.json` and `MANUAL_REVIEW.md`.
- `native-final-verified/results.json` and 93 diagnostic images; `cpu-reference/`
  contains the independent 72-case/12-slice CPU report and reference sheets.
- `pairing-audit.json`, `abi.log`, `runtime-candidate.json`, baseline/check logs,
  timestamped `STATUS.md` and `FINAL_REPORT.md`.

Both videos pass technical export acceptance: 1280×720, 30 fps, 540 frames,
18 seconds, H.264/YUV420P, BT.709 limited range. All 1,080 PNGs and scientific
frame states revalidate. Features retain AP −1200 µm with three 180-frame holds;
sweep retains a fixed camera and linked snapped AP +5400…−7750 µm. Its 264 unique
native images across 540 frames reflect the 264 voxel centers, not dropped frames.

**Native production acceptance remains open.** All real repeated captures settle
exactly, each 3-D family contributes pixels, fixed-camera scientific updates change
the appropriate image regions, and front/back zero-alpha/mask-hole controls pass.
However, all 36 real WBOIT order comparisons fail the deliberately strict one-LSB
criterion; maximum RGBA8 channel delta is 6. The threshold was not relaxed. The
package's controlled geometric depth/cutout/order tests pass, but do not override
this full-population failure. No upstream native implementation was modified.

Validation: 106 paper CPU tests, zero skips; Ruff lint/format and whitespace pass.
The unchanged package passes 1,177 tests with two existing optional skips, plus
57 focused component/physical-profile tests without skips, strict doctor, lint,
strict documentation and both bounded headless review apps. Both paper apps also
pass bounded startup. Clean logs are not a claim of enabled Vulkan validation-layer
coverage. Initial probe attempts and their failures are retained; the dependency
receipt initialization bug was fixed and the complete final probe rerun.

Contact sheets, short diagnostics and representative full-size stills were visually
inspected for legibility, transitions, framing and linked slices. This does **not**
establish normal-speed motion, editorial or scientific acceptance. The user must
review both encoded videos, orbit/loop, snapped sweep, camera/opacity, pooled-mean
and learned-prediction captions, signed amplitude V/µV overlay and the final immutable
snapshot. No canonical asset replacement or ibl-media publication was performed.

## Acceptance reporting follow-up — October 13 2026

`acceptance_report.py` links the existing 72 scientific cases to 12 shared CPU
slice references, two contact sheets and JSON/Markdown reports. Input provenance,
source bytes, scientific array hashes and image hashes are retained. Camera and
draw-order aliases are explicit; the CPU images do not render those inputs.
The default completes CPU preparation; requested `shared-wboit` or
`plane-depth-cutout` profiles record pending results and exit 2. No native
acceptance is claimed. Existing output directories, mismatched references and
changed source/manifest/image bytes fail without a success receipt.

Validation: **98 paper CPU tests pass, zero skips**; Ruff lint/formatting and
whitespace checks pass. A real W39 report is in ignored
`build/media/review-followup-acceptance/`, including `report.md`, `report.json`
and `references/`. Both sheets were inspected. The package follow-up passes
404 tests with zero skips, new real-data example startup/capture, strict docs
and isolated Python 3.10/3.13 wheel CPU checks. See its `docs/NEXT_STEPS.md`.
No anatomy or Datoviz source/build/pin was changed. Final native mixed-profile
acceptance, video presentation and scientific review remain open.

## Implemented video production batch — October 13 2026

Paper branch: `feature/datoviz-media`. Package branch: `feature/video-components`
in ibl-datoviz, based on its reference-envelope work. The new components and
production code are committed in focused steps; unrelated untracked data/scripts
and package files are untouched. No website, anatomy, iblatlas, ibleatools or
Datoviz source/build/pin was changed by this batch.

Implemented:

- `VIDEO_SPEC.md`: provisional shots, timings, captions and scientific decisions.
- `timeline.py`: direct integer-frame scientific state and absolute camera poses.
  Both defaults contain 540 frames at 30 fps (18 seconds); feature holds contain
  180 frames, and the sweep includes both AP volume endpoints.
- ibl-datoviz `PointCollection` / `SampledPlane` and their caller-owned native
  adapters: explicit RGBA/scalar colors, retained updates, empty/restore,
  visibility, texture resize, rollback and cleanup. Existing ProbeSites semantics
  remain independent. Unsupported point WBOIT or true plane depth is rejected.
- `acceptance.py`: 72 CPU-prepared real-data cases spanning feature/mode, AP,
  front/back/edge camera and transparent draw order. Scientific hashes and mask
  counts are ready; native mixed-profile comparisons remain pending.
- `recording.py`: one persistent GUI-free offscreen scene, owner-thread state
  updates followed by `render_once` and synchronous RGBA capture. It checks the
  observed state without correcting stale state, validates frame ordering/shape,
  records source/library/scientific hashes, and rejects source changes during
  recording. Provisional identifiers and snapped AP are added to preview frames.
- `export.py`: verifies the PNG sequence and exports H.264/YUV420 MP4 with
  BT.709 limited-range metadata, frame-count/rate/duration/dimension checks and
  provenance receipts. Preview status is retained. Video encoding is lossy.

Validation: **89 paper CPU tests pass, zero skips**; **327 package tests pass,
zero skips**, with both real asset roots and native rendering. The package's 53
component checks include native pixel changes, retained point ranges, texture
resize, empty/restore, visibility and caller-scene survival after close.
Paper Ruff lint/formatting, package lint/changed-file formatting, strict package
MkDocs and whitespace checks pass. Unrelated package files have pre-existing
formatting differences, which were not changed.

The engine was updated independently during implementation. Compatibility checks
use source `858bdf261fe4b8a41b4102a89684e60071e3df66` and native-library SHA256
`1275a85fdf34149fc2a42afea837ca5c8709c9ff21c769b15b2e3bc8190e26c5`.
The old runtime receipt rejected the changed library as intended. Both updated
interactive apps pass bounded native rendering, then the default ignored receipt
was refreshed; its original is preserved as `runtime-before-video-components.json`.
The dedicated recording receipt is `runtime-video-candidate.json`, using an
isolated ignored environment with NumPy, jsonschema and Pillow. Shared environments
and dependency pins remain unchanged. This is development pairing evidence, not
release-artifact or cross-platform certification.

Final local development previews are in ignored `build/media/video-review-final/`:

- `features.mp4` and `sweep.mp4`: each 1280×720, 30 fps, 540 frames, 18 seconds.
- `features/` and `sweep/`: frame PNGs, `plan.json` and `capture.json`.
- Adjacent `.mp4.json` files: verified encoding, source context and output hashes.
- `features.log` and `sweep.log`: native runs under the configured Vulkan SDK
  environment, with no render/validation errors logged.

Representative native frames were inspected for feature changes, plane/slice
appearance and readable identifiers. These are development previews; full
subjective motion/design acceptance is not established. One capture was rejected
when a new source module appeared during rendering, retained as an incomplete
local diagnostic, and rerun successfully after the source tree stabilized.
CPU logs are `build/media/video-tests.log`; real case preparation is
`build/media/video-acceptance-cases.json`. See `README.md` for repeatable commands.

Remaining production gates: final paper release and caption/amplitude-unit review,
accepted camera/appearance, shared mesh/point/plane WBOIT, depth-correct plane
cutout and mixed-scene pixel acceptance, then review of encoded motion. Independent
region/hemisphere controls and multiple trajectories remain optional restoration
work. Publication through ibl-media is a later authorized step.

## Video production and package restoration plan — October 13 2026

This historical planning record is superseded by the implementation section above.
The two targets remain the rotating regional-feature scene and the linked
channel/predicted-LF-RMS AP sweep described in `README.md`.

The historical ibl-datoviz snapshot `9901a35b5991b72ad79ec92d774aff32e05e5995`
provides the restoration inventory: arbitrary scalar/RGBA points with size,
alpha and visibility updates; independent regional appearance and hemisphere
controls; and multiple identified insertions with independent appearance and
visibility. Preserve these behaviors through current ownership and coordinate
contracts rather than copying the old implementation or requiring its API.

For these videos, the required reusable components are the existing reference
envelope, arbitrary channel points, a world-space sampled plane, and deterministic
recording. Independent 3D regional meshes, hemisphere cutaways, multiple insertion
trajectories, direct item picking and notebook integration are optional additions
to the current storyboards. Regional feature colors on a slice do not require
independent 3D regional meshes. Predicted slices do not require 3D volume rendering.

### First implementation batch

1. **Paper: production specification.** Draft the shot sequence, camera poses,
   feature holds, sweep endpoints, labels, transitions and export settings.
   Keep provisional editorial choices explicit. Track scientific decisions:
   final immutable release, pooled bilateral means, fixed color ranges,
   amplitude units and predicted-volume captions.
2. **Paper: deterministic timeline.** Calculate scientific state and absolute
   camera pose directly from integer frame index and FPS. Verify out-of-order
   access, exact feature boundaries, snapped AP positions and replay independence
   on CPU. Preserve the interactive wall-clock mode separately.
3. **ibl-datoviz: component contracts.** Design a renderer-independent arbitrary
   point collection and a sampled-plane adapter that can compose in a caller's
   scene/panel. Define world units, scalar/RGBA presentation, owned buffers,
   retained updates, visibility, replacement and cleanup. Retain ProbeSites for
   typed site/table semantics. Avoid introducing a generic scene framework.
4. **ibl-datoviz: component implementation.** Implement CPU models first, then
   native adapters for supported paths. Do not certify unsupported point/plane
   WBOIT or plane-depth behavior through an alpha-blending fallback.
5. **Paper: shared-component integration and acceptance scenes.** Reuse the
   package components in the existing persistent renderer. Prepare selected
   real-data AP/camera cases, reversed transparent order, zero-alpha slice holes,
   point fading and update/lifecycle checks. Preserve scientific arrays and LUTs.
6. **Paper: recording scaffold.** Add frame manifests, provenance, clean output
   layout, encoding and frame-count/duration/dimension/color checks. Native capture
   must prove that each frame contains its requested updates before export is
   accepted. A final-frame PNG is not a recording barrier.

Datoviz's authoritative dependency plan is
`spec/scene/slices/V04_SCIENTIFIC_3D_PROFILE.md`, with execution in
`agents/now/SCIENTIFIC_3D_PROFILE_HANDOFF.md` in the Datoviz repository. Required
engine acceptance includes shared mesh/point/sampled-plane WBOIT and correct
3D plane depth/cutout. Complete final capture and visual acceptance against the
reviewed candidate, updating source/library receipts only after compatibility
validation. Keep upstream engine implementation separate from this batch.

### Broader restoration and adjacent repositories

After the video components, restore independent region/hemisphere visibility
and appearance, including alpha-mode selection based on effective palette alpha.
Restore multiple identified trajectories afterward unless a trajectory shot is
added. These are useful package goals, not video completion prerequisites.

The website/ibleatools can independently resolve scientific feature metadata
and final-release provenance. ibl-anatomy already supplies the envelope and
anatomy contracts needed here; no new anatomy feature is presently required.
Prepare ibl-media descriptions, credits and provenance locally; publish only
when reviewed exports and publication authorization are available.

### Delegation, validation and commit boundaries

Use inexpensive agents for bounded source inventories, documentation checks
and independent verification. Use a GPT-6.1 Sol agent at high reasoning for the
point/plane composition and native ownership design, with one coordinator
reviewing integration. Delegate only independent files/tasks and serialize edits
to shared renderer/viewer modules. Architectural review should produce a concrete
contract before dependent implementation begins.

Anticipate roughly 8–10 focused commits across paper-ephys-atlas and ibl-datoviz
for the first batch, split by specification, timeline, point model/adapter,
plane model/adapter, integration, acceptance cases and recording/export.
Engine delivery and broader feature restoration are additional work. Run focused
checks and each repository's required validation before committing; report CPU,
native and inspected-pixel evidence separately. Record branch choices before
changes in each repository and preserve unrelated working-tree files.

Push validated feature branches at the end when authorized and GitHub identity
can be verified. The paper repository initially had HTTPS origin URLs; at the
user's request both now use `git@github.com`, with SSH authentication verified as
`rossant`. Recheck the target repository's fetch/push routing and authentication
before each GitHub write. Do not infer the account from repository ownership.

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
