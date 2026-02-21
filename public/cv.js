/**
 * cv.js — Computer Vision module for TCI Captcha processing
 *
 * Provides:
 *   binarize        – convert dark-blue-on-white to pure black-on-white via luminance threshold
 *   removeNoise     – delete connected components that are tiny dots or 1-px-thin lines
 *   getColumnProj   – column projection (dark pixel count per column)
 *   findSegments    – locate digit bounding boxes from the column projection
 *   extractDigit    – slice one digit strip out of a full image
 *   tightCrop       – crop to the smallest bounding box enclosing all dark pixels
 *   resizeImageData – bilinear-interpolated resize
 *   toPixelArray    – flatten ImageData to a Float32Array (1 = dark, 0 = light)
 *   matchDigit      – nearest-average-template matching
 *   avgTemplate     – compute per-class average from multiple samples
 */

/* exported CV */
const CV = (() => {
    // Standard template dimensions used for all stored samples
    const TEMPLATE_W = 24;
    const TEMPLATE_H = 48;

    // ------------------------------------------------------------------ //
    // binarize
    // ------------------------------------------------------------------ //
    /**
     * Convert an ImageData to pure black-and-white using a luminance threshold.
     * Pixels with luminance < threshold become black; everything else white.
     * @param {ImageData} src
     * @param {number} threshold 0–255
     * @returns {ImageData}
     */
    function binarize(src, threshold) {
        const { data, width, height } = src;
        const out = new Uint8ClampedArray(data.length);
        for (let i = 0; i < data.length; i += 4) {
            const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
            const v = lum < threshold ? 0 : 255;
            out[i] = out[i + 1] = out[i + 2] = v;
            out[i + 3] = 255;
        }
        return new ImageData(out, width, height);
    }

    // ------------------------------------------------------------------ //
    // Connected-component helpers
    // ------------------------------------------------------------------ //
    /**
     * BFS flood-fill starting at pixel index `start`.
     * Labels all dark (value 0 in red channel) connected pixels and returns
     * their indices together with the bounding box.
     */
    function floodFill(data, labels, width, height, start, label) {
        const queue = [start];
        labels[start] = label;
        const pixels = [];
        let minX = width, maxX = 0, minY = height, maxY = 0;
        let qi = 0;

        while (qi < queue.length) {
            const idx = queue[qi++];
            pixels.push(idx);
            const x = idx % width;
            const y = (idx / width) | 0;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;

            // 8-connected neighbours
            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                    if (dx === 0 && dy === 0) continue;
                    const nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue;
                    const ni = ny * width + nx;
                    if (data[ni * 4] === 0 && labels[ni] === -1) {
                        labels[ni] = label;
                        queue.push(ni);
                    }
                }
            }
        }
        return { pixels, minX, maxX, minY, maxY };
    }

    // ------------------------------------------------------------------ //
    // removeNoise
    // ------------------------------------------------------------------ //
    /**
     * Remove small connected components (dots ≈ 2 px) and 1-px-thin lines
     * from a binary ImageData.
     *
     * A component is removed if:
     *   • its pixel count < minArea, OR
     *   • its bounding box width ≤ maxThin OR height ≤ maxThin
     *     (i.e. it is a hair-line that spans only 1 pixel in one axis)
     *
     * @param {ImageData} src  Binary image (black foreground, white background)
     * @param {number} [minArea=8]   Components smaller than this are dots → removed
     * @param {number} [maxThin=1]   Bounding-box dimension threshold for thin lines
     * @returns {ImageData}
     */
    function removeNoise(src, minArea = 8, maxThin = 1) {
        const { data, width, height } = src;
        const work = new Uint8ClampedArray(data);
        const labels = new Int32Array(width * height).fill(-1);
        let label = 0;

        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const i = y * width + x;
                if (work[i * 4] !== 0 || labels[i] !== -1) continue;

                const comp = floodFill(work, labels, width, height, i, label++);
                const bw = comp.maxX - comp.minX + 1;
                const bh = comp.maxY - comp.minY + 1;

                if (comp.pixels.length < minArea || bw <= maxThin || bh <= maxThin) {
                    for (const pi of comp.pixels) {
                        work[pi * 4] = work[pi * 4 + 1] = work[pi * 4 + 2] = 255;
                    }
                }
            }
        }
        return new ImageData(work, width, height);
    }

    // ------------------------------------------------------------------ //
    // getColumnProj
    // ------------------------------------------------------------------ //
    /**
     * Return an array of length `width` where each element is the number
     * of dark (black) pixels in that column.
     * @param {ImageData} src
     * @returns {number[]}
     */
    function getColumnProj(src) {
        const { data, width, height } = src;
        const proj = new Array(width).fill(0);
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                if (data[(y * width + x) * 4] === 0) proj[x]++;
            }
        }
        return proj;
    }

    // ------------------------------------------------------------------ //
    // findSegments
    // ------------------------------------------------------------------ //
    /**
     * Convert a column-projection array into an array of digit-segment
     * bounding boxes { left, right }.
     *
     * @param {number[]} proj
     * @param {number} [minWidth=5]   Minimum segment width to keep
     * @param {number} [maxGap=2]     Merge adjacent segments whose gap ≤ this
     * @returns {{ left: number, right: number }[]}
     */
    function findSegments(proj, minWidth = 5, maxGap = 2) {
        const raw = [];
        let inSeg = false, start = 0;

        for (let x = 0; x < proj.length; x++) {
            if (proj[x] > 0 && !inSeg) {
                inSeg = true;
                start = x;
            } else if (proj[x] === 0 && inSeg) {
                inSeg = false;
                if (x - start >= minWidth) raw.push({ left: start, right: x - 1 });
            }
        }
        if (inSeg && proj.length - start >= minWidth) {
            raw.push({ left: start, right: proj.length - 1 });
        }

        // Merge segments with gaps ≤ maxGap
        const merged = [];
        for (const seg of raw) {
            if (merged.length === 0) {
                merged.push({ ...seg });
            } else {
                const last = merged[merged.length - 1];
                if (seg.left - last.right - 1 <= maxGap) {
                    last.right = seg.right;
                } else {
                    merged.push({ ...seg });
                }
            }
        }
        return merged;
    }

    // ------------------------------------------------------------------ //
    // extractDigit
    // ------------------------------------------------------------------ //
    /**
     * Extract the columns [left..right] from `src` as a new ImageData.
     * @param {ImageData} src
     * @param {number} left
     * @param {number} right  inclusive
     * @returns {ImageData}
     */
    function extractDigit(src, left, right) {
        const { data, width, height } = src;
        const dw = right - left + 1;
        const out = new Uint8ClampedArray(dw * height * 4).fill(255);
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < dw; x++) {
                const si = (y * width + left + x) * 4;
                const di = (y * dw + x) * 4;
                out[di] = data[si];
                out[di + 1] = data[si + 1];
                out[di + 2] = data[si + 2];
                out[di + 3] = 255;
            }
        }
        return new ImageData(out, dw, height);
    }

    // ------------------------------------------------------------------ //
    // tightCrop
    // ------------------------------------------------------------------ //
    /**
     * Crop `src` to the tightest bounding box enclosing all dark pixels.
     * Returns `src` unchanged if there are no dark pixels.
     * @param {ImageData} src
     * @returns {ImageData}
     */
    function tightCrop(src) {
        const { data, width, height } = src;
        let minX = width, maxX = -1, minY = height, maxY = -1;

        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                if (data[(y * width + x) * 4] === 0) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }

        if (maxX < 0) return src; // nothing to crop

        const nw = maxX - minX + 1;
        const nh = maxY - minY + 1;
        const out = new Uint8ClampedArray(nw * nh * 4).fill(255);

        for (let y = minY; y <= maxY; y++) {
            for (let x = minX; x <= maxX; x++) {
                const si = (y * width + x) * 4;
                const di = ((y - minY) * nw + (x - minX)) * 4;
                out[di] = data[si];
                out[di + 1] = data[si + 1];
                out[di + 2] = data[si + 2];
                out[di + 3] = 255;
            }
        }
        return new ImageData(out, nw, nh);
    }

    // ------------------------------------------------------------------ //
    // resizeImageData  (bilinear interpolation)
    // ------------------------------------------------------------------ //
    /**
     * Resize `src` to `nw × nh` using bilinear interpolation.
     * @param {ImageData} src
     * @param {number} nw  New width
     * @param {number} nh  New height
     * @returns {ImageData}
     */
    function resizeImageData(src, nw, nh) {
        if (nw <= 0 || nh <= 0) return new ImageData(Math.max(1, nw), Math.max(1, nh));
        const { data, width, height } = src;
        const out = new Uint8ClampedArray(nw * nh * 4);
        const xScale = (width - 1) / Math.max(nw - 1, 1);
        const yScale = (height - 1) / Math.max(nh - 1, 1);

        for (let ny = 0; ny < nh; ny++) {
            for (let nx = 0; nx < nw; nx++) {
                const sx = nx * xScale;
                const sy = ny * yScale;
                const x0 = sx | 0, x1 = Math.min(x0 + 1, width - 1);
                const y0 = sy | 0, y1 = Math.min(y0 + 1, height - 1);
                const wx = sx - x0, wy = sy - y0;

                const di = (ny * nw + nx) * 4;
                for (let c = 0; c < 3; c++) {
                    const v00 = data[(y0 * width + x0) * 4 + c];
                    const v10 = data[(y0 * width + x1) * 4 + c];
                    const v01 = data[(y1 * width + x0) * 4 + c];
                    const v11 = data[(y1 * width + x1) * 4 + c];
                    out[di + c] = Math.round(
                        v00 * (1 - wx) * (1 - wy) +
                        v10 * wx * (1 - wy) +
                        v01 * (1 - wx) * wy +
                        v11 * wx * wy
                    );
                }
                out[di + 3] = 255;
            }
        }
        return new ImageData(out, nw, nh);
    }

    // ------------------------------------------------------------------ //
    // toPixelArray
    // ------------------------------------------------------------------ //
    /**
     * Flatten an ImageData (grayscale or binary) to a Float32Array where
     * 1.0 = fully dark (black) and 0.0 = fully light (white).
     * @param {ImageData} src
     * @returns {Float32Array}
     */
    function toPixelArray(src) {
        const { data } = src;
        const arr = new Float32Array(src.width * src.height);
        for (let i = 0; i < arr.length; i++) {
            arr[i] = 1 - data[i * 4] / 255;
        }
        return arr;
    }

    // ------------------------------------------------------------------ //
    // avgTemplate
    // ------------------------------------------------------------------ //
    /**
     * Compute element-wise average of an array of Float32Arrays.
     * All arrays must have the same length.
     * @param {Float32Array[]} arrays
     * @returns {Float32Array|null}
     */
    function avgTemplate(arrays) {
        if (!arrays || arrays.length === 0) return null;
        const n = arrays[0].length;
        const avg = new Float32Array(n);
        for (const a of arrays) {
            for (let i = 0; i < n; i++) avg[i] += a[i];
        }
        const len = arrays.length;
        for (let i = 0; i < n; i++) avg[i] /= len;
        return avg;
    }

    // ------------------------------------------------------------------ //
    // matchDigit
    // ------------------------------------------------------------------ //
    /**
     * Find the closest digit class by normalized SAD against average templates.
     *
     * @param {Float32Array} pixels   Pixel array of the unknown digit
     *                                (must be TEMPLATE_W × TEMPLATE_H)
     * @param {Object.<string|number, Float32Array>} templates
     *        Map from digit label → average template Float32Array
     * @returns {{ digit: string|null, score: number, confidence: number }}
     *        score: 0 (perfect) – 1 (worst), confidence: 0 – 1
     */
    function matchDigit(pixels, templates) {
        let bestDigit = null;
        let bestScore = Infinity;

        for (const [digit, tmpl] of Object.entries(templates)) {
            if (!tmpl || tmpl.length !== pixels.length) continue;
            let sad = 0;
            for (let i = 0; i < pixels.length; i++) sad += Math.abs(pixels[i] - tmpl[i]);
            const score = sad / pixels.length;
            if (score < bestScore) {
                bestScore = score;
                bestDigit = digit;
            }
        }

        const confidence = bestDigit !== null ? Math.max(0, 1 - bestScore * 2) : 0;
        return { digit: bestDigit, score: bestScore, confidence };
    }

    // ------------------------------------------------------------------ //
    // Public API
    // ------------------------------------------------------------------ //
    return {
        TEMPLATE_W,
        TEMPLATE_H,
        binarize,
        removeNoise,
        getColumnProj,
        findSegments,
        extractDigit,
        tightCrop,
        resizeImageData,
        toPixelArray,
        avgTemplate,
        matchDigit,
    };
})();
