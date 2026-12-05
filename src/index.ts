import * as ort from 'onnxruntime-web/webgpu';
import { BANDS, extractFeatures, HOP_SIZE, SAMPLE_RATE } from './dsp.js';
import { convertOnnxToMixedFp16 } from './fp16.js';
import { inferBeatThis, type Progress } from './inference.js';
import { inferSongs, type SongOptions } from './songs.js';

export { extractFeatures, peakTimes, postprocess, HOP_SIZE, SAMPLE_RATE } from './dsp.js';
export { inferBeatThis, type Progress, type FeatureWindow } from './inference.js';
export { inferSongs, type SongOptions } from './songs.js';

export type AudioSource = {
    /** Number of mono samples at 22,050 Hz. */
    sampleCount: number;
    read: (first: number, count: number) => Promise<Float32Array>;
};
export type BeatThisResult = {
    /** Event times in seconds. */
    beats: number[];
    downbeats: number[];
    /** Per-frame probabilities, starting at zero and spaced 20 ms apart. */
    beatConfidence: number[];
    downbeatConfidence: number[];
    /** Where one song ends and the next begins, in seconds. Empty unless `songs` is set. */
    changes: number[];
};
export type AnalyzeOptions = {
    onProgress?: Progress;
    signal?: AbortSignal;
    /** The audio holds several songs: find the changes, and track and count bars per song. Slower, and keeps the features in memory. */
    songs?: boolean | SongOptions;
};
export type BeatThis = {
    analyze: (audio: Float32Array | AudioSource, options?: AnalyzeOptions) => Promise<BeatThisResult>;
    dispose: () => Promise<void>;
};

type GpuNavigator = { gpu?: { requestAdapter: () => Promise<{ features?: { has: (name: string) => boolean } } | null> } };

function resolveWasmThreads(requested?: number): number {
    if (requested !== undefined) return Math.max(1, Math.floor(requested));
    const isolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;
    if (isolated && typeof SharedArrayBuffer !== 'undefined') {
        const cores = typeof globalThis.navigator !== 'undefined' ? (globalThis.navigator.hardwareConcurrency || 4) : 4;
        return Math.min(8, Math.max(1, cores));
    }
    return 1;
}

async function createOptimizedWebGpuSession(modelUrl: string, allowFp16: boolean): Promise<ort.InferenceSession | null> {
    const nav = (globalThis as { navigator?: GpuNavigator }).navigator;
    if (!nav?.gpu || typeof fetch !== 'function') return null;
    let modelBytes: Uint8Array | null = null;
    try {
        const [adapter, response] = await Promise.all([nav.gpu.requestAdapter(), fetch(modelUrl)]);
        if (!adapter || !response.ok) return null;
        modelBytes = new Uint8Array(await response.arrayBuffer());
        if (allowFp16 && adapter.features?.has('shader-f16')) {
            modelBytes = convertOnnxToMixedFp16(modelBytes);
        }
    } catch {
        return null;
    }
    try {
        const bytes = modelBytes;
        const fixed = await ort.InferenceSession.create(bytes, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
            freeDimensionOverrides: { frames: 1500 },
        });
        let dynamic: ort.InferenceSession | null = null;
        let heldBytes: Uint8Array | null = bytes;
        const wrapper = {
            async run(feeds: ort.InferenceSession.FeedsType, ...rest: unknown[]) {
                const spect = feeds.spect as ort.Tensor | undefined;
                if (spect?.dims?.length === 3 && spect.dims[1] === 1500) {
                    return (fixed.run as (...args: unknown[]) => Promise<ort.InferenceSession.ReturnType>)(feeds, ...rest);
                }
                if (!dynamic) {
                    dynamic = await ort.InferenceSession.create(heldBytes!, {
                        executionProviders: ['webgpu'],
                        graphOptimizationLevel: 'all',
                    });
                }
                return (dynamic.run as (...args: unknown[]) => Promise<ort.InferenceSession.ReturnType>)(feeds, ...rest);
            },
            async release() {
                heldBytes = null;
                const releases = [fixed.release()];
                if (dynamic) releases.push(dynamic.release());
                await Promise.all(releases);
            },
        };
        return wrapper as unknown as ort.InferenceSession;
    } catch {
        // Fall back to a standard dynamic session if the model doesn't expose a 'frames' free dimension.
        return ort.InferenceSession.create(modelBytes, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
        });
    }
}

/** Load a reusable tracker. Choose one execution provider; failures are surfaced. */
export async function createBeatThis(options: {
    modelUrl: string;
    executionProvider?: 'webgpu' | 'wasm';
    wasmPaths?: string;
    wasmThreads?: number;
    fp16?: boolean;
}): Promise<BeatThis> {
    if (!options?.modelUrl) throw new TypeError('Provide a Beat This ONNX model URL.');
    if (options.executionProvider && !['webgpu', 'wasm'].includes(options.executionProvider)) {
        throw new TypeError('Choose the webgpu or wasm execution provider.');
    }
    if (options.wasmPaths !== undefined) ort.env.wasm.wasmPaths = options.wasmPaths;
    const provider = options.executionProvider ?? 'webgpu';
    ort.env.wasm.numThreads = provider === 'wasm' ? resolveWasmThreads(options.wasmThreads) : 1;
    const session = (provider === 'webgpu' ? await createOptimizedWebGpuSession(options.modelUrl, options.fp16 ?? true) : null)
        ?? await ort.InferenceSession.create(options.modelUrl, {
            executionProviders: [provider], graphOptimizationLevel: 'all',
        });
    let busy = false, disposed = false;
    return {
        async analyze(audio, { onProgress, signal, songs } = {}) {
            if (disposed) throw new Error('This tracker has been disposed.');
            if (busy) throw new Error('This tracker is already analyzing audio.');
            signal?.throwIfAborted();
            const source: AudioSource = audio instanceof Float32Array
                ? { sampleCount: audio.length, read: async (first, count) => audio.subarray(first, first + count) } : audio;
            if (!source || !Number.isSafeInteger(source.sampleCount) || source.sampleCount < 1 || typeof source.read !== 'function') {
                throw new TypeError('Provide nonempty mono audio at 22,050 Hz.');
            }
            busy = true;
            try {
                const frames = Math.floor(source.sampleCount / HOP_SIZE) + 1;
                const features = async (first: number, count: number) => {
                    signal?.throwIfAborted();
                    const begin = Math.max(0, first * HOP_SIZE - 1024);
                    const end = Math.min(source.sampleCount, (first + count) * HOP_SIZE + 1024);
                    const pcm = await source.read(begin, end - begin);
                    signal?.throwIfAborted();
                    if (!(pcm instanceof Float32Array) || pcm.length !== end - begin) throw new TypeError('Invalid audio window.');
                    return extractFeatures(pcm, first, count, source.sampleCount, begin);
                };
                let result: { scores: Float32Array; beats: number[]; downbeats: number[]; changes?: number[] };
                if (songs) {
                    // Finding the songs takes several looks at the same audio, so keep its features.
                    const mel = new Float32Array(frames * BANDS);
                    for (let first = 0; first < frames; first += 1500) {
                        onProgress?.('Reading audio', first, frames);
                        mel.set(await features(first, Math.min(1500, frames - first)), first * BANDS);
                    }
                    result = await inferSongs(session, mel, onProgress, signal, songs === true ? {} : songs);
                } else result = await inferBeatThis(session, frames, features, onProgress, signal);
                const beatConfidence = new Array<number>(frames), downbeatConfidence = new Array<number>(frames);
                const scores = result.scores;
                for (let i = 0; i < frames; i++) {
                    const sIdx = i << 1;
                    beatConfidence[i] = 1 / (1 + Math.exp(-scores[sIdx]));
                    downbeatConfidence[i] = 1 / (1 + Math.exp(-scores[sIdx + 1]));
                }
                const duration = source.sampleCount / SAMPLE_RATE;
                return { beats: result.beats.filter(time => time < duration), downbeats: result.downbeats.filter(time => time < duration),
                    beatConfidence, downbeatConfidence, changes: result.changes ?? [] };
            } finally { busy = false; }
        },
        async dispose() {
            if (busy) throw new Error('Wait for analysis to finish before disposing this tracker.');
            if (!disposed) { disposed = true; await session.release(); }
        },
    };
}
