import FFT from 'fft.js';
import constants from './preprocessing.json' with { type: 'json' };

export const SAMPLE_RATE = 22050;
export const HOP_SIZE = 441;
export const BANDS = 128;
const FFT_SIZE = 1024;
const HALF_FFT = FFT_SIZE >>> 1;
const BINS = HALF_FFT + 1;
const INV_SQRT_FFT = 1000 / Math.sqrt(FFT_SIZE);
const window = Float32Array.from(constants.window);

// Flatten sparse mel filterbank into contiguous TypedArrays for cache-friendly band accumulation.
const bandOffsets = new Int32Array(BANDS + 1);
let totalWeights = 0;
for (let b = 0; b < BANDS; b++) { bandOffsets[b] = totalWeights; totalWeights += constants.filters[b].length; }
bandOffsets[BANDS] = totalWeights;
const filterBins = new Uint16Array(totalWeights);
const filterWeights = new Float64Array(totalWeights);
for (let b = 0, p = 0; b < BANDS; b++) {
    for (const [bin, weight] of constants.filters[b]) {
        filterBins[p] = bin;
        filterWeights[p] = weight;
        p++;
    }
}

// Reusable FFT plan and scratch buffers (realTransform fills bins 0..512 directly; no completeSpectrum needed).
const fft1024 = new FFT(FFT_SIZE);
const scratchSamples = new Float64Array(FFT_SIZE);
const scratchSpectrum = new Float64Array(FFT_SIZE * 2);
const scratchMagnitudes = new Float32Array(BINS);

/** Extract the reference log-mel features from mono 22,050 Hz PCM. */
export function extractFeatures(pcm: Float32Array, first = 0,
    count = Math.floor(pcm.length / HOP_SIZE) + 1, totalSamples = pcm.length, pcmOffset = 0) {
    const pcmLen = pcm.length;
    if (!Number.isSafeInteger(totalSamples) || totalSamples < 1 || !Number.isSafeInteger(first) || first < 0
        || !Number.isSafeInteger(count) || count < 1 || first + count > Math.floor(totalSamples / HOP_SIZE) + 1
        || !Number.isSafeInteger(pcmOffset) || pcmOffset < 0 || pcmOffset + pcmLen > totalSamples) {
        throw new RangeError('Invalid audio or feature window.');
    }
    for (let i = 0; i < pcmLen; i++) {
        const sample = pcm[i];
        if (sample - sample !== 0) throw new TypeError('Audio samples must be finite.');
    }
    const output = new Float32Array(count * BANDS);
    const maxReflectBase = 2 * totalSamples - 2;
    const pcmEnd = pcmOffset + pcmLen;
    for (let frame = 0; frame < count; frame++) {
        const frameStart = (first + frame) * HOP_SIZE - HALF_FFT;
        const frameEnd = frameStart + FFT_SIZE;
        if (frameStart >= pcmOffset && frameEnd <= pcmEnd) {
            const rel = frameStart - pcmOffset;
            for (let i = 0; i < FFT_SIZE; i++) {
                scratchSamples[i] = pcm[rel + i] * window[i];
            }
        } else {
            for (let i = 0; i < FFT_SIZE; i++) {
                let index = frameStart + i;
                if (index < 0) index = -index;
                if (index >= totalSamples) index = maxReflectBase - index;
                if (index >= 0 && index < totalSamples) {
                    if (index < pcmOffset || index >= pcmEnd) {
                        throw new RangeError('Audio window is missing required samples.');
                    }
                    scratchSamples[i] = pcm[index - pcmOffset] * window[i];
                } else {
                    // Very short recordings retain the reference port's zero padding beyond reflection.
                    scratchSamples[i] = 0;
                }
            }
        }
        fft1024.realTransform(scratchSpectrum, scratchSamples);
        for (let bin = 0; bin < BINS; bin++) {
            const idx = bin << 1;
            const real = scratchSpectrum[idx], imaginary = scratchSpectrum[idx + 1];
            scratchMagnitudes[bin] = Math.sqrt(real * real + imaginary * imaginary);
        }
        const outBase = frame * BANDS;
        for (let band = 0; band < BANDS; band++) {
            let value = 0;
            for (let p = bandOffsets[band], pEnd = bandOffsets[band + 1]; p < pEnd; p++) {
                value += scratchMagnitudes[filterBins[p]] * filterWeights[p];
            }
            output[outBase + band] = Math.log1p(value * INV_SQRT_FFT);
        }
    }
    return output;
}

/** Positive seven-frame local maxima, with the upstream plateau deduplication. */
export function peakTimes(logits: Float32Array) {
    const n = logits.length;
    const peaks: number[] = [];
    for (let i = 0; i < n; i++) {
        const v = logits[i];
        if (v - v !== 0) throw new TypeError('Model scores must be finite.');
        if (v <= 0) continue;
        const lo = i > 3 ? i - 3 : 0;
        const hi = i + 3 < n ? i + 3 : n - 1;
        let maximum = true;
        for (let j = lo; j <= hi; j++) {
            if (logits[j] > v) { maximum = false; break; }
        }
        if (maximum) peaks.push(i);
    }
    const result: number[] = [];
    for (let i = 0; i < peaks.length;) {
        let j = i + 1, sum = peaks[i], mean = peaks[i];
        while (j < peaks.length && peaks[j] - mean <= 1) {
            sum += peaks[j];
            mean += (peaks[j] - mean) / (j - i + 1);
            j++;
        }
        result.push(sum / (j - i) / 50);
        i = j;
    }
    return result;
}

/** Beat and downbeat times in seconds; downbeats snap to the nearest beat. */
export function postprocess(beat: Float32Array, downbeat: Float32Array) {
    if (beat.length !== downbeat.length) throw new RangeError('Beat and downbeat scores must have equal lengths.');
    const beats = peakTimes(beat), downbeats = peakTimes(downbeat);
    if (!beats.length || !downbeats.length) return { beats, downbeats };
    const snapped: number[] = [];
    const n = beats.length;
    let cursor = 0;
    for (let i = 0; i < downbeats.length; i++) {
        const time = downbeats[i];
        // Both beats and downbeats are strictly ascending, so advance a monotonic pointer in O(B + D).
        while (cursor + 1 < n && Math.abs(beats[cursor + 1] - time) < Math.abs(beats[cursor] - time)) cursor++;
        const best = beats[cursor];
        if (!snapped.length || snapped[snapped.length - 1] !== best) snapped.push(best);
    }
    return { beats, downbeats: snapped };
}
