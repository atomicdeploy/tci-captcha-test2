/**
 * app.js — TCI Captcha Labeler application logic
 *
 * Workflow:
 *   1. User clicks "Load New Captcha" → fetches from /api/captcha proxy.
 *   2. Original image is drawn; binarization + noise removal are applied.
 *   3. Column-projection segmentation detects digit boundaries; user can
 *      drag the boundary lines on the processed canvas to correct them.
 *   4. User selects a digit segment (click on canvas or on the strip below)
 *      and presses 0–9 (or clicks a digit button) to label it.
 *   5. Labeled samples are stored server-side and used for template matching.
 *   6. "Run Detection" classifies all segments and shows the result.
 */

/* global CV */
'use strict';

// ─────────────────────────────────────────────────────────────
//  Constants
// ─────────────────────────────────────────────────────────────
const CAPTCHA_W = 306;
const CAPTCHA_H = 64;
const DISPLAY_SCALE = 2;          // processed / original canvas scale
const DIGIT_DISPLAY_SCALE = 4;    // selected-digit preview scale
const DRAG_HIT = 8;               // px on screen to grab a boundary line
const FARSI = ['۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹'];

// ─────────────────────────────────────────────────────────────
//  Application state
// ─────────────────────────────────────────────────────────────
const S = {
    threshold: 128,
    font: 1,
    segments: [],         // [{left, right}]
    selIdx: -1,           // selected segment index
    drag: null,           // {type:'left'|'right', segIdx}
    samples: {},          // key "font_digit" → [{pixels:Float32Array,…}]
    origData: null,       // original ImageData (at 1× = 306×64)
    binData: null,        // binarized ImageData
    cleanData: null,      // after noise removal
};

// ─────────────────────────────────────────────────────────────
//  DOM references (populated in init)
// ─────────────────────────────────────────────────────────────
let origCanvas, procCanvas, digitCanvas;
let origCtx, procCtx, digitCtx;
let threshSlider, threshVal;
let segContainer, selectedIdxEl;
let detectResultEl, sampleCountEl, statusEl;

// ─────────────────────────────────────────────────────────────
//  init
// ─────────────────────────────────────────────────────────────
function init() {
    origCanvas = document.getElementById('original-canvas');
    procCanvas = document.getElementById('processed-canvas');
    digitCanvas = document.getElementById('digit-canvas');
    origCtx  = origCanvas.getContext('2d');
    procCtx  = procCanvas.getContext('2d');
    digitCtx = digitCanvas.getContext('2d');

    threshSlider = document.getElementById('threshold');
    threshVal    = document.getElementById('threshold-value');
    segContainer = document.getElementById('segments-container');
    selectedIdxEl = document.getElementById('selected-index');
    detectResultEl = document.getElementById('detect-result');
    sampleCountEl  = document.getElementById('sample-count');
    statusEl       = document.getElementById('status');

    buildDigitButtons();
    bindEvents();

    loadSamples().then(() => loadCaptcha());
}

// ─────────────────────────────────────────────────────────────
//  Digit label buttons (0–9 with Farsi overlay)
// ─────────────────────────────────────────────────────────────
function buildDigitButtons() {
    const container = document.getElementById('digit-btns');
    for (let d = 0; d <= 9; d++) {
        const btn = document.createElement('button');
        btn.className = 'digit-btn';
        btn.dataset.digit = d;
        btn.title = `Label as ${d} / ${FARSI[d]}`;
        btn.innerHTML = `<span class="dw">${d}</span><span class="df">${FARSI[d]}</span>`;
        btn.addEventListener('click', () => labelSelected(d));
        container.appendChild(btn);
    }
}

// ─────────────────────────────────────────────────────────────
//  Event wiring
// ─────────────────────────────────────────────────────────────
function bindEvents() {
    threshSlider.addEventListener('input', onThresholdChange);
    document.getElementById('load-btn').addEventListener('click', loadCaptcha);
    document.getElementById('detect-btn').addEventListener('click', runDetection);
    document.getElementById('export-btn').addEventListener('click', exportSamples);
    document.getElementById('import-input').addEventListener('change', importSamples);

    document.querySelectorAll('input[name="font"]').forEach(r =>
        r.addEventListener('change', e => { S.font = parseInt(e.target.value); })
    );

    procCanvas.addEventListener('mousedown', onMouseDown);
    procCanvas.addEventListener('mousemove', onMouseMove);
    procCanvas.addEventListener('mouseup', onMouseUp);
    procCanvas.addEventListener('mouseleave', onMouseUp);

    document.addEventListener('keydown', onKeyDown);
}

// ─────────────────────────────────────────────────────────────
//  Load captcha via proxy
// ─────────────────────────────────────────────────────────────
async function loadCaptcha() {
    setStatus('Fetching captcha…');
    try {
        const resp = await fetch('/api/captcha?' + Date.now());
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

        const blob = await resp.blob();
        const imgUrl = URL.createObjectURL(blob);
        const img = new Image();

        img.onload = () => {
            // Draw original at display scale
            origCanvas.width  = CAPTCHA_W * DISPLAY_SCALE;
            origCanvas.height = CAPTCHA_H * DISPLAY_SCALE;
            origCtx.imageSmoothingEnabled = false;
            origCtx.drawImage(img, 0, 0, origCanvas.width, origCanvas.height);

            // Extract 1× pixel data for processing
            const tmp = document.createElement('canvas');
            tmp.width = CAPTCHA_W; tmp.height = CAPTCHA_H;
            tmp.getContext('2d').drawImage(img, 0, 0, CAPTCHA_W, CAPTCHA_H);
            S.origData = tmp.getContext('2d').getImageData(0, 0, CAPTCHA_W, CAPTCHA_H);

            URL.revokeObjectURL(imgUrl);
            processImage();
            setStatus('Captcha loaded. Select a digit segment and press 0–9 to label it.');
        };
        img.onerror = () => setStatus('Failed to decode captcha image.', true);
        img.src = imgUrl;
    } catch (err) {
        setStatus('Error loading captcha: ' + err.message, true);
    }
}

// ─────────────────────────────────────────────────────────────
//  Image-processing pipeline
// ─────────────────────────────────────────────────────────────
function processImage() {
    if (!S.origData) return;

    S.binData   = CV.binarize(S.origData, S.threshold);
    S.cleanData = CV.removeNoise(S.binData);

    const proj  = CV.getColumnProj(S.cleanData);
    S.segments  = CV.findSegments(proj);
    S.selIdx    = S.segments.length > 0 ? 0 : -1;

    redrawProcessed();
    refreshSegStrips();
    refreshDigitPreview();
}

// ─────────────────────────────────────────────────────────────
//  Draw processed canvas (binary image + boundary overlays)
// ─────────────────────────────────────────────────────────────
function redrawProcessed() {
    if (!S.cleanData) return;

    // Upscale the noise-free binary image
    const tmp = document.createElement('canvas');
    tmp.width = CAPTCHA_W; tmp.height = CAPTCHA_H;
    tmp.getContext('2d').putImageData(S.cleanData, 0, 0);

    procCanvas.width  = CAPTCHA_W * DISPLAY_SCALE;
    procCanvas.height = CAPTCHA_H * DISPLAY_SCALE;
    procCtx.imageSmoothingEnabled = false;
    procCtx.drawImage(tmp, 0, 0, procCanvas.width, procCanvas.height);

    // Overlay segment boundaries
    for (let i = 0; i < S.segments.length; i++) {
        const seg = S.segments[i];
        const sel = i === S.selIdx;
        const lx  = seg.left  * DISPLAY_SCALE;
        const rx  = (seg.right + 1) * DISPLAY_SCALE;

        // Highlight selected
        if (sel) {
            procCtx.fillStyle = 'rgba(255,220,0,0.22)';
            procCtx.fillRect(lx, 0, rx - lx, procCanvas.height);
        }

        // Boundary lines
        procCtx.lineWidth = 1;
        procCtx.strokeStyle = sel ? '#e06000' : '#0077dd';

        procCtx.beginPath();
        procCtx.moveTo(lx + 0.5, 0);
        procCtx.lineTo(lx + 0.5, procCanvas.height);
        procCtx.stroke();

        procCtx.beginPath();
        procCtx.moveTo(rx - 0.5, 0);
        procCtx.lineTo(rx - 0.5, procCanvas.height);
        procCtx.stroke();

        // Index label
        procCtx.fillStyle = sel ? '#e06000' : '#0077dd';
        procCtx.font = 'bold 10px monospace';
        procCtx.fillText(String(i + 1), lx + 2, 11);
    }
}

// ─────────────────────────────────────────────────────────────
//  Segment strips (mini canvases below processed image)
// ─────────────────────────────────────────────────────────────
function refreshSegStrips() {
    segContainer.innerHTML = '';

    if (!S.cleanData || S.segments.length === 0) {
        segContainer.textContent = 'No segments detected.';
        return;
    }

    for (let i = 0; i < S.segments.length; i++) {
        const seg = S.segments[i];
        const digitData = CV.extractDigit(S.cleanData, seg.left, seg.right);

        const wrap = document.createElement('div');
        wrap.className = 'seg-wrap' + (i === S.selIdx ? ' sel' : '');
        wrap.dataset.idx = i;

        const cv = document.createElement('canvas');
        const sc = 3;
        cv.width  = digitData.width * sc;
        cv.height = CAPTCHA_H * sc;
        cv.getContext('2d').putImageData(
            CV.resizeImageData(digitData, cv.width, cv.height), 0, 0
        );

        const lbl = document.createElement('div');
        lbl.className = 'seg-num';
        lbl.textContent = '#' + (i + 1);

        wrap.appendChild(cv);
        wrap.appendChild(lbl);
        wrap.addEventListener('click', () => selectSegment(i));
        segContainer.appendChild(wrap);
    }
}

// ─────────────────────────────────────────────────────────────
//  Big digit preview
// ─────────────────────────────────────────────────────────────
function refreshDigitPreview() {
    if (S.selIdx < 0 || !S.cleanData) {
        selectedIdxEl.textContent = '–';
        digitCtx.clearRect(0, 0, digitCanvas.width, digitCanvas.height);
        digitCanvas.width  = 1;
        digitCanvas.height = 1;
        return;
    }

    selectedIdxEl.textContent = S.selIdx + 1;
    const seg = S.segments[S.selIdx];
    const dd  = CV.extractDigit(S.cleanData, seg.left, seg.right);

    digitCanvas.width  = Math.max(40, dd.width  * DIGIT_DISPLAY_SCALE);
    digitCanvas.height = Math.max(40, CAPTCHA_H * DIGIT_DISPLAY_SCALE);
    digitCtx.imageSmoothingEnabled = false;
    digitCtx.putImageData(
        CV.resizeImageData(dd, digitCanvas.width, digitCanvas.height), 0, 0
    );
}

// ─────────────────────────────────────────────────────────────
//  Select segment
// ─────────────────────────────────────────────────────────────
function selectSegment(idx) {
    S.selIdx = idx;
    redrawProcessed();
    refreshSegStrips();
    refreshDigitPreview();
}

// ─────────────────────────────────────────────────────────────
//  Canvas mouse: drag boundary lines / click to select
// ─────────────────────────────────────────────────────────────
function canvasX(e) {
    const r = procCanvas.getBoundingClientRect();
    return (e.clientX - r.left) * (procCanvas.width / r.width);
}

function nearestBoundary(mx) {
    let best = null, bestDist = DRAG_HIT;
    for (let i = 0; i < S.segments.length; i++) {
        const seg = S.segments[i];
        const lx = seg.left * DISPLAY_SCALE;
        const rx = (seg.right + 1) * DISPLAY_SCALE;
        if (Math.abs(mx - lx) < bestDist) { bestDist = Math.abs(mx - lx); best = { type: 'left',  segIdx: i }; }
        if (Math.abs(mx - rx) < bestDist) { bestDist = Math.abs(mx - rx); best = { type: 'right', segIdx: i }; }
    }
    return best;
}

function onMouseDown(e) {
    const mx = canvasX(e);
    const hit = nearestBoundary(mx);
    if (hit) {
        S.drag = hit;
        procCanvas.style.cursor = 'ew-resize';
    } else {
        // Click inside a segment → select it
        const imgX = (mx / DISPLAY_SCALE) | 0;
        for (let i = 0; i < S.segments.length; i++) {
            const seg = S.segments[i];
            if (imgX >= seg.left && imgX <= seg.right) {
                selectSegment(i);
                break;
            }
        }
    }
}

function onMouseMove(e) {
    const mx = canvasX(e);
    if (!S.drag) {
        procCanvas.style.cursor = nearestBoundary(mx) ? 'ew-resize' : 'default';
        return;
    }
    const imgX = Math.max(0, Math.min(CAPTCHA_W - 1, (mx / DISPLAY_SCALE) | 0));
    const seg  = S.segments[S.drag.segIdx];
    if (S.drag.type === 'left') {
        seg.left  = Math.min(imgX, seg.right - 1);
    } else {
        seg.right = Math.max(imgX, seg.left + 1);
    }
    redrawProcessed();
    refreshSegStrips();
    refreshDigitPreview();
}

function onMouseUp() {
    S.drag = null;
    procCanvas.style.cursor = 'default';
}

// ─────────────────────────────────────────────────────────────
//  Threshold slider
// ─────────────────────────────────────────────────────────────
function onThresholdChange() {
    S.threshold = parseInt(threshSlider.value, 10);
    threshVal.textContent = S.threshold;
    processImage();
}

// ─────────────────────────────────────────────────────────────
//  Keyboard shortcuts
// ─────────────────────────────────────────────────────────────
function onKeyDown(e) {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

    const d = parseInt(e.key, 10);
    if (!isNaN(d) && d >= 0 && d <= 9) {
        labelSelected(d);
        return;
    }
    if (e.key === 'ArrowRight' || e.key === 'Tab') {
        e.preventDefault();
        if (S.selIdx < S.segments.length - 1) selectSegment(S.selIdx + 1);
    }
    if (e.key === 'ArrowLeft') {
        if (S.selIdx > 0) selectSegment(S.selIdx - 1);
    }
}

// ─────────────────────────────────────────────────────────────
//  Label the selected segment and save
// ─────────────────────────────────────────────────────────────
async function labelSelected(digit) {
    if (S.selIdx < 0 || !S.cleanData) {
        setStatus('No segment selected.', true);
        return;
    }

    const seg = S.segments[S.selIdx];
    const raw = CV.extractDigit(S.cleanData, seg.left, seg.right);
    const cropped = CV.tightCrop(raw);
    const sized   = CV.resizeImageData(cropped, CV.TEMPLATE_W, CV.TEMPLATE_H);
    const pixels  = CV.toPixelArray(sized);

    // Local state
    const key = `${S.font}_${digit}`;
    if (!S.samples[key]) S.samples[key] = [];
    S.samples[key].push({ pixels, width: CV.TEMPLATE_W, height: CV.TEMPLATE_H });

    updateSampleCount();

    // Persist to server
    try {
        const resp = await fetch('/api/samples', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                font: S.font,
                digit,
                pixels: Array.from(pixels),
                width: CV.TEMPLATE_W,
                height: CV.TEMPLATE_H,
            }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const { total } = await resp.json();
        setStatus(`Saved: digit ${digit} (${FARSI[digit]}) · Font ${S.font} · ${total} sample(s) for this class.`);
    } catch (err) {
        setStatus(`Warning: server save failed – ${err.message}`, true);
    }

    // Advance to next segment
    if (S.selIdx < S.segments.length - 1) {
        selectSegment(S.selIdx + 1);
    }
}

// ─────────────────────────────────────────────────────────────
//  Load samples from server
// ─────────────────────────────────────────────────────────────
async function loadSamples() {
    try {
        const resp = await fetch('/api/samples');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const raw = await resp.json();

        // Deserialize pixel arrays as Float32Array
        S.samples = {};
        for (const [key, arr] of Object.entries(raw)) {
            S.samples[key] = arr.map(s => ({
                ...s,
                pixels: new Float32Array(s.pixels),
            }));
        }
        updateSampleCount();
    } catch (err) {
        console.warn('Could not load samples from server:', err.message);
    }
}

// ─────────────────────────────────────────────────────────────
//  Sample count display
// ─────────────────────────────────────────────────────────────
function updateSampleCount() {
    let total = 0;
    for (const arr of Object.values(S.samples)) total += arr.length;

    // Per-digit stats tooltip
    const lines = [];
    for (let f = 1; f <= 3; f++) {
        for (let d = 0; d <= 9; d++) {
            const k = `${f}_${d}`;
            const n = S.samples[k] ? S.samples[k].length : 0;
            if (n > 0) lines.push(`Font${f}·${d}(${FARSI[d]}): ${n}`);
        }
    }
    sampleCountEl.textContent = `Samples: ${total}`;
    sampleCountEl.title = lines.join('\n') || 'No samples yet';
}

// ─────────────────────────────────────────────────────────────
//  Detection
// ─────────────────────────────────────────────────────────────
async function runDetection() {
    if (!S.cleanData || S.segments.length === 0) {
        setStatus('Load a captcha first.', true);
        return;
    }

    // Build average templates for the selected font
    const templates = {};
    for (let d = 0; d <= 9; d++) {
        const key = `${S.font}_${d}`;
        if (S.samples[key] && S.samples[key].length > 0) {
            templates[d] = CV.avgTemplate(S.samples[key].map(s => s.pixels));
        }
    }

    if (Object.keys(templates).length === 0) {
        setStatus('No samples for Font ' + S.font + '. Please label some digits first.', true);
        return;
    }

    let western = '', farsiStr = '';
    const details = [];

    for (const seg of S.segments) {
        const raw     = CV.extractDigit(S.cleanData, seg.left, seg.right);
        const cropped = CV.tightCrop(raw);
        const sized   = CV.resizeImageData(cropped, CV.TEMPLATE_W, CV.TEMPLATE_H);
        const pixels  = CV.toPixelArray(sized);
        const { digit, confidence } = CV.matchDigit(pixels, templates);

        if (digit !== null) {
            western  += digit;
            farsiStr += FARSI[digit];
            details.push(`${digit}(${(confidence * 100).toFixed(0)}%)`);
        } else {
            western  += '?';
            farsiStr += '?';
            details.push('?(0%)');
        }
    }

    detectResultEl.innerHTML =
        `<span class="res-w">${western}</span>` +
        `<span class="res-f"> · ${farsiStr}</span>` +
        `<span class="res-d"> [${details.join(' ')}]</span>`;

    setStatus('Detection: ' + western);
}

// ─────────────────────────────────────────────────────────────
//  Export / Import samples
// ─────────────────────────────────────────────────────────────
function exportSamples() {
    // Serialise Float32Arrays as regular arrays
    const out = {};
    for (const [key, arr] of Object.entries(S.samples)) {
        out[key] = arr.map(s => ({ ...s, pixels: Array.from(s.pixels) }));
    }
    const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'tci-captcha-samples.json';
    a.click();
    URL.revokeObjectURL(a.href);
}

async function importSamples(e) {
    const file = e.target.files[0];
    if (!file) return;
    try {
        const text = await file.text();
        const raw  = JSON.parse(text);
        // Merge into current state
        const requests = [];
        for (const [key, arr] of Object.entries(raw)) {
            const m = key.match(/^(\d+)_(\d+)$/);
            if (!m) continue;
            const font = m[1], digit = m[2];
            for (const s of arr) {
                const pixels = new Float32Array(s.pixels);
                const k = `${font}_${digit}`;
                if (!S.samples[k]) S.samples[k] = [];
                S.samples[k].push({ pixels, width: CV.TEMPLATE_W, height: CV.TEMPLATE_H });
                requests.push(
                    fetch('/api/samples', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ font, digit, pixels: Array.from(pixels), width: CV.TEMPLATE_W, height: CV.TEMPLATE_H }),
                    })
                );
            }
        }
        await Promise.all(requests);
        updateSampleCount();
        setStatus(`Imported ${requests.length} sample(s).`);
    } catch (err) {
        setStatus('Import failed: ' + err.message, true);
    }
    e.target.value = '';
}

// ─────────────────────────────────────────────────────────────
//  Status helper
// ─────────────────────────────────────────────────────────────
function setStatus(msg, isError = false) {
    statusEl.textContent = msg;
    statusEl.className   = 'status-bar' + (isError ? ' err' : '');
}

// ─────────────────────────────────────────────────────────────
//  Boot
// ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);
