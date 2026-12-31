# KERNELX Launch Film — Director's Spec

GOAL:    Make an engineer or hiring manager immediately grasp what KERNELX solves, trust its real RTX 5070 silicon proof, and open the GitHub repository.
OUTPUT:  HyperFrames, 1920 x 1080, 30 fps
TIME:    80.5 s x 30 fps = 2415 frames; 95 BPM (0.6316 s / beat, 2.526 s / bar) synced to `assets/soundtrack.mp3`
LOOK:    Alternating editorial polarity modeled on the reference film's rhythm:
         - Light World ground: #F7F6F3 (warm ceramic alabaster), ink: #0B0D12, muted ink: #525866, hairline: #DFDDD6, card surface: #FFFFFF with 2px solid #E5E3DC border and 0 24px 64px rgba(11,13,18,0.10) shadow
         - Dark World ground: #07080B (obsidian silicon), ink: #F7F6F3, muted ink: #9AA1B2, hairline: rgba(247,246,243,0.16), card surface: #11141C with 2px solid rgba(247,246,243,0.14)
         - Accent: #D94E1F (Molten Rust Vermilion) rationed to focal highlights, primary action button, sweep beam, and key metrics; #16A34A (Verified Emerald) strictly for PASS / sanitizer-clean status badges; #D97706 (Telemetry Amber) strictly for warning/clock badges
         - Display face: Outfit (700/800), 64–112 px, tracking -0.03em; UI body: Inter (400/500/600/700), 28–42 px; Code/metrics: JetBrains Mono (500/700), 26–36 px
         - Depth: subtle radial ambient glow (18% opacity) only on dark spotlights and split showcase; crisp solid planes everywhere else (no banding linear full-screen dark gradients)
OBJECTS:
         - KERNELX Emblem: crisp geometric hexagonal wafer mark with inner X kernel-grid cut (SVG, consistent across scenes 01, 02, 12, 13)
         - GPU Bottleneck Radar Dial: 560 px diameter SVG ring with radial conic/arc sweep beam and 6 positioned GPU bottleneck labels
         - Interactive Pointer Cursor: crisp 58 px bold black/white stroked SVG arrow cursor (5.4% frame height) entering from off-screen and causing clicks on exact frame
         - KERNELX Lab Interface: authentic CLI/report/search workspace displaying real verified RTX 5070 metrics (`1.228x`, `395.83 us`, `0 hazards`, `1.43e-6 err`)
         - Bezier Pipeline Graph: glowing 3-branch SVG path converging into a single bus feeding the brand mark and vertical target drum
MOTION:  Enter: expo.out / power4.out (14–22 frames); Camera & toggle glides: power2.inOut (14–20 frames); Exits & punch-throughs: power3.in (8–12 frames); Dial sweep & orbital arcs: linear; Springs: back.out(1.3) on pills/cursors only (never opacity).
SHOTS:
         - s01-radar       (0.00–6.62 s, Light):  Frame 0 holds KERNELX emblem -> shrinks into center of rotating GPU Bottleneck Dial -> 3 edge punch-ins lighting 6 real GPU failures -> pulls back & collapses into mark.
         - s02-reveal      (6.62–9.15 s, Light):  "Introducing [Mark] KERNELX" kinetic lockup -> isolates mark -> hard polarity flip to Dark.
         - s03-workspace   (9.15–12.32 s, Dark):  "The Rust-native lab" above rising KERNELX Live Overview -> camera pans left-to-right to "for verified GPU kernels."
         - s04-not-wrapper (12.32–16.73 s, Dark): Bold cursor clicks & dismisses "Cloud LLM Codegen" and "Blind Benchmarks" -> clean direct link Math Spec -> Native CUBIN ("Zero cloud keys.").
         - s05-proof-orbit (16.73–20.52 s, Dark): "Silicon-level proof" centered while 6 real proof cards sweep in radial depth -> zoom through white card into Light World.
         - s06-unified     (20.52–23.68 s, Light): Large pill toggle glides between "Rust Control Plane" and "CUDA C++ Silicon" under "One unified architecture."
         - s07-loop        (23.68–27.47 s, Dark): Twin-arc spinning orbital ring framing rapid verbs: "An offline loop" / "searches" / "compiles" / "verifies" / "and benchmarks".
         - s08-verified    (27.47–32.52 s, Light): "every GPU operator. Verified." -> Live Sanitizer & Correctness Gate card animates 4 real bars -> closes with "Verified. Measured."
         - s09-walkthrough (32.52–43.26 s, Light): Full interactive cursor demo: clicks Search Runs -> glides over 2048x4096 candidate table -> opens Run Config drawer -> picks Evolutionary -> clicks "Run GPU Search" -> molten sweep locks 395.83 us / 1.228x / 98.2% Roofline.
         - s10-insights    (43.26–57.16 s, Dark->Light->Dark): Spark -> horizontal track (Memory -> Correctness -> Throughput) -> Light vertical timeline of 4 real RTX 5070 bugs/findings -> Dark full-screen case study "167.8 MB -> 134.2 MB DRAM eliminated".
         - s11-modules     (57.16–65.36 s, Light+Split): 4 icon tiles orbit -> dock left beside rich dark-copper showcase cycling Fused RMSNorm, FlashAttention, INT4/INT8 Dequant, FERRUM ABI v1 on each bar.
         - s12-pipeline    (65.36–74.21 s, Dark): "All verified offline." -> SVG line splits into 3 curved Bezier branches -> merges into KERNELX mark cycling vertical drum (Rust / CUDA / RTX 5070 / FERRUM).
         - s13-outro       (74.21–80.50 s, Light): Word-by-word climax "Take control of your GPU kernels." -> typed github.com/Vishallakshmikanthan/kernelx + KERNELX lockup + CLI command, held cleanly through fade.
BANNED:  Purple-blue AI neon gradients; dark void with tiny floating boxes; breathing/floating idle loops on headlines; text smaller than 26px; docked corner logo; fake invented numbers; CSS transform conflicts with GSAP; empty black frame 0.
QA:      Run `hyperframes check --json` (0 errors), inspect `snapshot --review` contact sheets + individual scene midpoints, verify audio presence/loudness via `hyperframes audio kernelx-launch.mp4 --json`.
