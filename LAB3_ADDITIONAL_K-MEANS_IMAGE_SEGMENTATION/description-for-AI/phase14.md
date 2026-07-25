# K-Evolution Artifact — Generated Inside Phase 7

**Status**: Complete  
**Notebook location**: Phase 7 code cell, not a separate notebook Phase 14  
**Outputs**: `output_fixed/k_evolution.gif`, `output_fixed/k_evolution.mp4`, `output_fixed/k_evolution_grid.png`, `output_fixed/k_evolution_animation.json`

---

## What this artifact does

The current notebook has Phase 1 to Phase 13 only. During Phase 7, it also
pre-computes segmentations for:

```text
K = 2..12
```

Then it renders the segmentation progression as:

- animated GIF
- MP4 video
- static grid
- metadata JSON

---

## Latest K evolution inertias

| K | Inertia | Frame index | Time |
|---:|---:|---:|---:|
| 2 | `334,191,328` | `0` | `0.00 s` |
| 3 | `233,000,144` | `1` | `0.91 s` |
| 4 | `156,339,664` | `2` | `1.82 s` |
| 5 | `121,024,536` | `3` | `2.73 s` |
| 6 | `104,845,008` | `4` | `3.64 s` |
| 7 | `90,723,480` | `5` | `4.55 s` |
| 8 | `78,623,144` | `6` | `5.45 s` |
| 9 | `70,464,888` | `7` | `6.36 s` |
| 10 | `64,426,112` | `8` | `7.27 s` |
| 11 | `58,870,120` | `9` | `8.18 s` |
| 12 | `54,091,240` | `10` | `9.09 s` |

---

## Animation metadata

| Metric | Value |
|---|---:|
| Total frames | `11` |
| FPS | `1.1` |
| Duration per frame | `909 ms` |
| Total duration | `9.999 s` |
| GIF frame shape | `(900, 1200, 3)` |
| Grid frame shape | `(600, 1600, 3)` |
| GIF size | `1,178,721 bytes` |
| Generated in phase | `7` |

---

## Outputs

```text
segment/output_fixed/k_evolution.gif
segment/output_fixed/k_evolution.mp4
segment/output_fixed/k_evolution_grid.png
segment/output_fixed/k_evolution_animation.json
```

Note: this file is kept for AI explanation continuity, but the current notebook
does not contain a separate Phase 14 markdown/code cell.

---

## Key point

The animation is useful for presentation because it shows the trade-off:

- small K gives coarse segmentation
- larger K gives more detail
- after the elbow, extra clusters mostly add refinements
