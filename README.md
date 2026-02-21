# TCI Captcha Labeler

A browser-based tool for manually labeling TCI (Iran Telecom) captcha images and building
a dataset that drives automatic digit recognition.

---

## Features

| Feature | Details |
|---|---|
| Live captcha fetch | Downloads a new 306 × 64 captcha from TCI on each button press |
| Binarization | Converts dark-blue-on-white to black-on-white; threshold controlled by a slider |
| Noise removal | Removes dots (≤ 7 px) and 1-px-thin lines via connected-component analysis |
| Auto-segmentation | Column-projection detects digit boundaries; lines are draggable on the canvas |
| Three font modes | Radio buttons select which of the three Farsi fonts the captcha uses |
| Keyboard labeling | Press **0–9** to label the selected segment; **→/Tab** and **←** navigate |
| Template matching | Averaged per-class templates → nearest-match detection with confidence % |
| Sample persistence | Labeled samples saved as JSON files on the server (`data/` folder) |
| Export / Import | Download or upload the full sample dataset as a single JSON file |

---

## Quick Start

**Requirements:** Node.js ≥ 14 (no `npm install` needed — zero external dependencies)

```bash
# Clone / enter the repo
cd tci-captcha-test2

# Start the server (proxies TCI captcha to avoid CORS)
node server.js
# → TCI Captcha Labeler → http://localhost:3000
```

Open **http://localhost:3000** in your browser.

---

## Workflow

1. **Load New Captcha** — fetches a fresh image from the TCI server.
2. **Adjust threshold** — move the slider until the digits appear clean (default 128 works for most images).
3. **Select font** — choose which of the three Farsi fonts this captcha uses.
4. **Label digits** — click a segment strip (or use **←/→**), then press **0–9**.
5. **Repeat** until all digits in the image are labeled.
6. Repeat from step 1 to grow the dataset.
7. Click **▶ Run Detection** at any time to see what the algorithm predicts.

> **Tip:** After labeling ~5–10 samples per digit per font the detection accuracy
> improves substantially. Export your dataset regularly with **⬇ Export Samples**.

---

## Architecture

```
server.js              Node.js HTTP server (no dependencies)
  GET  /api/captcha    Proxies https://internet.tci.ir/panel/captcha/
  GET  /api/samples    Returns all saved samples as JSON
  POST /api/samples    Appends one labeled sample
  DELETE /api/samples  Removes all saved samples

public/
  index.html           UI shell
  style.css            Styles
  cv.js                Computer-vision module (runs in browser)
  app.js               Application logic

data/                  Auto-created; one JSON file per (font, digit) class
  font1_digit3.json    [{pixels:[…], width:24, height:48, ts:…}, …]
  …
```

### Computer Vision Pipeline (`cv.js`)

```
Original image (306×64, dark-blue on white)
  └─ binarize(threshold)          luminance < threshold → black
       └─ removeNoise()           remove components area<8 or width/height≤1
            └─ getColumnProj()    dark-pixel count per column
                 └─ findSegments() runs of non-zero columns → {left,right}[]
                      └─ per segment:
                           extractDigit → tightCrop → resizeImageData(24×48)
                                └─ toPixelArray → matchDigit (nearest avg template)
```