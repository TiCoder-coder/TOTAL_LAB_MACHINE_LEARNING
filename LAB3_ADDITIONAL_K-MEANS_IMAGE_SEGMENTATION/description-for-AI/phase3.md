# Phase 3 — Convert BGR to RGB and Display the Original

**Status**: Complete  
**Notebook cell**: code cell execution count 47  
**Outputs**: `output_fixed/bgr_vs_rgb.png`, `output_fixed/original_image.png`

---

## What this phase does

OpenCV reads image channels as BGR, while matplotlib expects RGB.

The notebook converts:

```python
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
```

---

## Latest RGB summary

| Metric | Value |
|---|---:|
| Shape | `(876, 1486, 3)` |
| Data type | `uint8` |
| Min / max value | `0 / 255` |
| Mean R | `114.61` |
| Mean G | `104.34` |
| Mean B | `156.28` |

---

## Outputs

```text
segment/output_fixed/bgr_vs_rgb.png
segment/output_fixed/original_image.png
```

---

## Key point

This phase prevents the common OpenCV/matplotlib colour-channel bug. All later
K-Means steps use the corrected RGB image.
