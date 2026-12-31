# KERNELX Launch Film — Visual & Technical Review

## 1. Creative Direction & Storyline

- **Selected storyline (modeled on `ref-launch-video`):** 13-scene alternating Light (`#F7F6F3`) ↔ Obsidian Dark (`#07080B`) editorial launch film anchored by Molten Rust Vermilion (`#D94E1F`) and Verified Emerald (`#16A34A`), synced to the 95 BPM launch soundtrack (`80.5 s`, 1920×1080 @ 30 fps).
- **Alternative storylines not built:**
  1. *Terminal-first single-take speedrun:* 45 s continuous camera dive inside one live PowerShell terminal showing `kernelx doctor` → `run` → `export` without graphical diagrams.
  2. *GPU Hardware Anatomy explainer:* 60 s architectural tour of SMs, warps, shared memory banks, and DRAM buses explaining kernel fusion before introducing KERNELX at the end.

## 2. Automated Gate & Visual Inspection Summary

- **`npx hyperframes check --json`:** `ok: true` (`lint: 0 errors / 0 warnings`, `runtime: 0 errors`, `layout: 0 errors`, `motion: 0 errors`, `contrast: 0 errors / 0 warnings`, `audio: 0 errors / 0 warnings`).
- **Visual contact sheets inspected:**
  - Full 26-beat review sheets (`review-beats-1.jpg`, `review-beats-2.jpg`) and 360 px mobile sheets (`review-phone-1.jpg`, `review-phone-2.jpg`).
  - Post-fix verification sheet (`7.9 s`, `22.6 s`, `38.0 s`, `80.25 s`) plus decoded frames directly from the rendered `kernelx-launch.mp4`.
- **Polish fixes applied after first visual pass:**
  - `s02-reveal.html` (`7.9 s`): completed `"Introducing"` exit by `1.20 s` before `#s02-lockup` centered at `1.24 s` to remove brief overlap.
  - `s06-unified.html` (`22.6 s`): widened pill track to `1260 px` and thumb to `610 px` so both labels breathe cleanly.
  - `s09-walkthrough.html` (`38.0 s`): widened slide-out drawer to `820 px`, added deterministic strategy label swap (`#s09-sel-a` → `#s09-sel-b`), and added `data-layout-allow-occlusion` for the intentional drawer overlay.
- **Warnings kept intentionally:**
  - Craft `line_unread` advisories on fast 1-beat montage cards (`s05-proof-orbit`, `s11-modules`, `s12-pipeline`) and table cells: intentionally beat-synced to the 95 BPM reference cut rhythm where visual patterns and headlines carry comprehension rather than long prose reading.

## 3. Rendered Output & Audio Measurement

- **Output file:** `launch-video/kernelx-launch.mp4` (`15.5 MB`, 1920×1080, 30 fps, H.264 `looks` CRF 16, `80.5 s`).
- **Audio verification:** Measured programmatically via `hyperframes audio kernelx-launch.mp4 --json` and `ffprobe` (present stereo AAC track, continuous non-silent 95 BPM music bed across `0–80.5 s` with smooth 2.0 s fade-out tail; measured programmatically without playback listening).

## 4. Weakest Shot & Future Iteration

- **Weakest shot:** `s09-walkthrough.html` table cells on the left side remain static while the right drawer runs search; a future revision could also cross-fade Row 4's `"Pending"` badge into `"395.83 µs · 1.228×"` in sync with the drawer's emerald lock.
