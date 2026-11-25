# ElectRA video delivery — November 25, 2026

Status: locally generated and validated on `feature/datoviz-media`; not pushed
or published. Source implementation: `26e78e0` (Rename video branding to ElectRA).

The shared header now reads **ElectRA** (Electrophysiology Reference Atlas),
with the existing cyan Ubuntu Sans Condensed SemiBold presentation and IBL Core
logo. The delivery preview expands the name. Manuscript, paper figures,
scientific inputs and unrelated files were not modified.

## Local artifacts

Open `build/media/latest/site/index.html` for both videos and their posters.
The retained run is `build/media/electra-20261125/`. Generated binaries and
capture sequences remain ignored; this record identifies their exact bytes.
The standard delivery CLI verified the package, updated `latest`, and pruned
superseded exports according to `sources/media/AGENTS.md`.

Both videos are 2560 × 1440 at 30 fps. `features.mp4` is 360 frames / 12 seconds;
`sweep.mp4` is the established 598-frame middle-start loop / 19.933 seconds,
derived from the unchanged 300-frame one-way master. Its seam is one normal
50 µm AP step, without scientific interpolation.

| Delivered file | SHA-256 |
| --- | --- |
| `features.mp4` | `4ad8885622e28c621757d91e0a7cd1b18e327b1cc5ab87cf6f24563a2ab73eff` |
| `sweep.mp4` | `e3a5cf271216d91900bf2854098e475ebae4b83424244eee31bb3aee718123e2` |
| `features-poster.png` | `c84d38f1974ac18c7931127ef834805be04128816ce79f30fe7af7fff899123e` |
| `sweep-poster.png` | `f6524903847433ae3fe3e780511eea42fec9ab2e0da874f08e4c8a5033fb454f` |

## Validation

- 179 CPU tests pass across `sources/media/tests` and `tests`; Ruff lint and
  formatting checks pass.
- Focused native presentation diagnostics pass at 2560 × 1440.
- All 660 master frames have identical scientific states, native RGBA hashes,
  native ramps, camera/layout matrices and channel-selection artifacts to the
  November 12 Ubuntu typography delivery.
- Every lossless pixel outside the wordmark rectangle `[304, 76, 644, 154)` is
  identical to the preceding delivery. Only the text changes.
- The delivery validator independently recomputes every scientific frame state,
  checks all PNG hashes and ramps, verifies MP4 receipts/metadata and checks
  loop continuity. All delivered file hashes match `site/delivery.json`.
- Both master MP4s and the delivered sweep loop pass full FFmpeg decoding.
- Chromium loads both delivered videos at their expected dimensions and
  durations; the ElectRA preview title, expanded name and width selector pass.

The all-frame comparison script, `verification.json`, previous plan/capture
receipts under `baseline/`, native diagnostics, export/decode logs and delivery
review packet remain in the retained run. Existing scientific/editorial and
subjective motion-acceptance qualifications remain unchanged.

Exact source and replacement capture-manifest hashes:

| Master | Previous capture | ElectRA capture |
| --- | --- | --- |
| features | `82c8602768512e4dfa3c72ca76e80beb49c4b7a832f091d57c66e4f9410835a2` | `7c8e4d201ed23aa37f1b725adb46697a3deb2dcc8e3476151458810c6df63213` |
| sweep | `74f2f37c1c35c0c87f72a67d8b356cdb978b15dc75a5a7037465d9db2c4f92e1` | `bfdefac3d0175c1e36003c01a5e5f8e481e3ad0fd34b2c08160f749a2057f531` |
