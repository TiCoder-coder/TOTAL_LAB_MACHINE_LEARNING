# Phase 2 — Load the Image

**Status**: Complete  
**Notebook cell**: code cell execution count 46  
**Output**: `output_fixed/phase02_loaded_preview.png`

---

## What this phase does

The notebook loads the current input image with OpenCV:

```text
../data_image/image-liquid.jpg
```

OpenCV loads images in BGR channel order, so this phase only verifies that the
file is readable. Colour correction happens in the next phase.

---

## Latest image properties

| Property | Value |
|---|---:|
| Shape | `(3264, 3264, 3)` |
| Data type | `uint8` |
| Min / max value | `0 / 255` |
| Total pixels | `10,653,696` |

---

## Output

```text
segment/output_fixed/phase02_loaded_preview.png
```

---

## Key point

The current project no longer uses the older sea images as the active input.
The latest notebook run uses `data_image/image-liquid.jpg`.
