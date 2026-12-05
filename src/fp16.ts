// Zero-dependency ONNX protobuf rewriter that converts an FP32 Beat This! model into
// mixed-precision FP16 for WebGPU devices supporting `shader-f16`.
// Keeps numerically sensitive ops (RMSNorm/ReduceL2, RoPE/Sin/Cos, BatchNorm, stem, task heads)
// in FP32 while running MatMul, Conv, Softmax, and tensor-movement ops in FP16.

const FLOAT = 1;
const INT64 = 7;
const BOOL = 9;
const FLOAT16 = 10;

const FP32_OPS = new Set([
    'ReduceL2', 'Clip', 'Sqrt', 'BatchNormalization', 'Range', 'Pow', 'ConstantOfShape',
    'Shape', 'Gather', 'Constant', 'Cast', 'Equal', 'Where', 'Expand', 'NonZero',
    'Less', 'Greater', 'Not', 'And', 'Or', 'Erf',
]);

const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

type RawField = { fn: number; wt: number; rawStart: number; rawEnd: number; val: number; dataStart: number; dataEnd: number };

function readVarint(buf: Uint8Array, off: number): [number, number] {
    let lo = 0, hi = 0, shift = 0;
    while (shift < 28) {
        const b = buf[off++];
        lo |= (b & 0x7f) << shift;
        if (!(b & 0x80)) return [lo >>> 0, off];
        shift += 7;
    }
    let b = buf[off++];
    lo |= (b & 0x0f) << 28;
    hi = (b & 0x70) >>> 4;
    if (!(b & 0x80)) return [hi * 4294967296 + (lo >>> 0), off];
    shift = 3;
    while (true) {
        b = buf[off++];
        hi |= (b & 0x7f) << shift;
        if (!(b & 0x80)) return [(hi >>> 0) * 4294967296 + (lo >>> 0), off];
        shift += 7;
    }
}

function parseFields(buf: Uint8Array, start: number, end: number): RawField[] {
    const fields: RawField[] = [];
    let off = start;
    while (off < end) {
        const rawStart = off;
        const [tag, o1] = readVarint(buf, off);
        const fn = tag >>> 3, wt = tag & 7;
        if (wt === 0) {
            const [val, o2] = readVarint(buf, o1);
            fields.push({ fn, wt, rawStart, rawEnd: o2, val, dataStart: o1, dataEnd: o2 });
            off = o2;
        } else if (wt === 2) {
            const [len, o2] = readVarint(buf, o1);
            const dataEnd = o2 + len;
            fields.push({ fn, wt, rawStart, rawEnd: dataEnd, val: len, dataStart: o2, dataEnd });
            off = dataEnd;
        } else if (wt === 1) {
            const o2 = o1 + 8;
            fields.push({ fn, wt, rawStart, rawEnd: o2, val: 0, dataStart: o1, dataEnd: o2 });
            off = o2;
        } else if (wt === 5) {
            const o2 = o1 + 4;
            fields.push({ fn, wt, rawStart, rawEnd: o2, val: 0, dataStart: o1, dataEnd: o2 });
            off = o2;
        } else {
            throw new Error(`Unsupported protobuf wire type ${wt}`);
        }
    }
    return fields;
}

class ByteWriter {
    private chunks: Uint8Array[] = [];
    private total = 0;

    pushBytes(bytes: Uint8Array) {
        if (!bytes.length) return;
        this.chunks.push(bytes);
        this.total += bytes.length;
    }

    pushVarint(value: number) {
        const tmp: number[] = [];
        let v = value;
        while (v >= 0x80) {
            tmp.push((v & 0x7f) | 0x80);
            v = Math.floor(v / 128);
        }
        tmp.push(v & 0x7f);
        this.pushBytes(new Uint8Array(tmp));
    }

    pushTag(fn: number, wt: number) {
        this.pushVarint((fn << 3) | wt);
    }

    pushString(fn: number, s: string) {
        const bytes = textEncoder.encode(s);
        this.pushTag(fn, 2);
        this.pushVarint(bytes.length);
        this.pushBytes(bytes);
    }

    pushLengthDelimited(fn: number, payload: Uint8Array) {
        this.pushTag(fn, 2);
        this.pushVarint(payload.length);
        this.pushBytes(payload);
    }

    finish(): Uint8Array {
        const out = new Uint8Array(this.total);
        let off = 0;
        for (const chunk of this.chunks) { out.set(chunk, off); off += chunk.length; }
        return out;
    }
}

function readString(buf: Uint8Array, f: RawField): string {
    return textDecoder.decode(buf.subarray(f.dataStart, f.dataEnd));
}

// Convert IEEE-754 float32 bits to IEEE-754 binary16 (round-to-nearest-even, finite clamp to ±65504).
function float32BitsToFloat16(u32: number): number {
    const sign = (u32 >>> 16) & 0x8000;
    const exp = (u32 >>> 23) & 0xff;
    const mant = u32 & 0x7fffff;
    if (exp === 255) {
        return mant ? (sign | 0x7e00) : (sign | 0x7c00);
    }
    const newExp = exp - 127 + 15;
    if (newExp >= 31) {
        // Clamp overflow to max finite float16 (65504) to avoid Inf in weights.
        return sign | 0x7bff;
    }
    if (newExp <= 0) {
        if (newExp < -10) return sign;
        const m = mant | 0x800000;
        const shift = 14 - newExp;
        const half = (m >>> shift);
        const rem = m & ((1 << shift) - 1);
        const halfway = 1 << (shift - 1);
        return sign | (rem > halfway || (rem === halfway && (half & 1)) ? half + 1 : half);
    }
    const halfMant = mant >>> 13;
    const rem = mant & 0x1fff;
    let res = sign | (newExp << 10) | halfMant;
    if (rem > 0x1000 || (rem === 0x1000 && (halfMant & 1))) res++;
    return res;
}

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function convertFloat32BufferToFloat16(src: Uint8Array): Uint8Array {
    const count = src.byteLength >>> 2;
    const out = new Uint8Array(count * 2);
    if (IS_LITTLE_ENDIAN && (src.byteOffset & 3) === 0) {
        const u32 = new Uint32Array(src.buffer, src.byteOffset, count);
        const u16 = new Uint16Array(out.buffer, 0, count);
        for (let i = 0; i < count; i++) u16[i] = float32BitsToFloat16(u32[i]);
        return out;
    }
    const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
    const outView = new DataView(out.buffer);
    for (let i = 0; i < count; i++) {
        outView.setUint16(i << 1, float32BitsToFloat16(view.getUint32(i << 2, true)), true);
    }
    return out;
}

function makeCastNode(input: string, output: string, to: number, name: string): Uint8Array {
    const attr = new ByteWriter();
    attr.pushString(1, 'to');
    attr.pushTag(3, 0); attr.pushVarint(to);
    attr.pushTag(20, 0); attr.pushVarint(2); // AttributeProto.INT = 2
    const node = new ByteWriter();
    node.pushString(1, input);
    node.pushString(2, output);
    node.pushString(3, name);
    node.pushString(4, 'Cast');
    node.pushLengthDelimited(5, attr.finish());
    return node.finish();
}

type ParsedNode = {
    fields: RawField[];
    inputs: string[];
    outputs: string[];
    name: string;
    opType: string;
    castTo?: number;
    constDataType?: number;
};

function parseNode(buf: Uint8Array, f: RawField): ParsedNode {
    const fields = parseFields(buf, f.dataStart, f.dataEnd);
    const inputs: string[] = [], outputs: string[] = [];
    let name = '', opType = '';
    let castTo: number | undefined, constDataType: number | undefined;
    for (const nf of fields) {
        if (nf.fn === 1 && nf.wt === 2) inputs.push(readString(buf, nf));
        else if (nf.fn === 2 && nf.wt === 2) outputs.push(readString(buf, nf));
        else if (nf.fn === 3 && nf.wt === 2) name = readString(buf, nf);
        else if (nf.fn === 4 && nf.wt === 2) opType = readString(buf, nf);
        else if (nf.fn === 5 && nf.wt === 2) {
            const afs = parseFields(buf, nf.dataStart, nf.dataEnd);
            let aName = '';
            for (const af of afs) if (af.fn === 1 && af.wt === 2) aName = readString(buf, af);
            if (aName === 'to') {
                for (const af of afs) if (af.fn === 3 && af.wt === 0) castTo = af.val;
            } else if (aName === 'value') {
                for (const af of afs) {
                    if (af.fn === 5 && af.wt === 2) {
                        for (const tf of parseFields(buf, af.dataStart, af.dataEnd)) {
                            if (tf.fn === 2 && tf.wt === 0) constDataType = tf.val;
                        }
                    }
                }
            } else if (aName === 'value_float' || aName === 'value_floats') constDataType = FLOAT;
            else if (aName === 'value_int' || aName === 'value_ints') constDataType = INT64;
        }
    }
    return { fields, inputs, outputs, name, opType, castTo, constDataType };
}

function parseValueInfo(buf: Uint8Array, f: RawField): { name: string; elemType: number } {
    let name = '', elemType = 0;
    for (const vf of parseFields(buf, f.dataStart, f.dataEnd)) {
        if (vf.fn === 1 && vf.wt === 2) name = readString(buf, vf);
        else if (vf.fn === 2 && vf.wt === 2) {
            for (const tf of parseFields(buf, vf.dataStart, vf.dataEnd)) {
                if (tf.fn === 1 && tf.wt === 2) {
                    for (const ttf of parseFields(buf, tf.dataStart, tf.dataEnd)) {
                        if (ttf.fn === 1 && ttf.wt === 0) elemType = ttf.val;
                    }
                }
            }
        }
    }
    return { name, elemType };
}

function parseInitializerMeta(buf: Uint8Array, f: RawField): { name: string; dataType: number; fields: RawField[] } {
    const fields = parseFields(buf, f.dataStart, f.dataEnd);
    let name = '', dataType = 0;
    for (const tf of fields) {
        if (tf.fn === 2 && tf.wt === 0) dataType = tf.val;
        else if (tf.fn === 8 && tf.wt === 2) name = readString(buf, tf);
    }
    return { name, dataType, fields };
}

function rewriteInitializerToFp16(buf: Uint8Array, fields: RawField[]): Uint8Array {
    const w = new ByteWriter();
    const floatDataFloats: number[] = [];
    for (const tf of fields) {
        if (tf.fn === 2 && tf.wt === 0) {
            w.pushTag(2, 0); w.pushVarint(FLOAT16);
        } else if (tf.fn === 9 && tf.wt === 2) {
            const fp16Bytes = convertFloat32BufferToFloat16(buf.subarray(tf.dataStart, tf.dataEnd));
            w.pushLengthDelimited(9, fp16Bytes);
        } else if (tf.fn === 4 && tf.wt === 5) {
            const dv = new DataView(buf.buffer, buf.byteOffset + tf.dataStart, 4);
            floatDataFloats.push(dv.getUint32(0, true));
        } else if (tf.fn === 4 && tf.wt === 2) {
            const fp16Bytes = convertFloat32BufferToFloat16(buf.subarray(tf.dataStart, tf.dataEnd));
            w.pushLengthDelimited(9, fp16Bytes);
        } else {
            w.pushBytes(buf.subarray(tf.rawStart, tf.rawEnd));
        }
    }
    if (floatDataFloats.length) {
        const out = new Uint8Array(floatDataFloats.length * 2);
        const dv = new DataView(out.buffer);
        for (let i = 0; i < floatDataFloats.length; i++) dv.setUint16(i << 1, float32BitsToFloat16(floatDataFloats[i]), true);
        w.pushLengthDelimited(9, out);
    }
    return w.finish();
}

function rewriteNodeWithInputs(buf: Uint8Array, fields: RawField[], newInputs: string[]): Uint8Array {
    const w = new ByteWriter();
    let inputIdx = 0;
    for (const nf of fields) {
        if (nf.fn === 1 && nf.wt === 2) {
            w.pushString(1, newInputs[inputIdx++]);
        } else {
            w.pushBytes(buf.subarray(nf.rawStart, nf.rawEnd));
        }
    }
    return w.finish();
}

/**
 * Convert an FP32 ONNX model buffer into a mixed-precision FP16 ONNX model buffer for WebGPU.
 * Returns the original buffer untouched if the model already uses FP16 weights or has no convertible nodes.
 */
export function convertOnnxToMixedFp16(modelBytes: Uint8Array): Uint8Array {
    const topFields = parseFields(modelBytes, 0, modelBytes.length);
    const graphField = topFields.find(f => f.fn === 7 && f.wt === 2);
    if (!graphField) return modelBytes;

    const gFields = parseFields(modelBytes, graphField.dataStart, graphField.dataEnd);

    const vtypes = new Map<string, number>();
    const initMetaByFieldIndex = new Map<number, { name: string; dataType: number; fields: RawField[] }>();
    const initNames = new Set<string>();
    const nodeFieldIndices: number[] = [];
    const parsedNodes: ParsedNode[] = [];
    const outputNames: string[] = [];

    for (let i = 0; i < gFields.length; i++) {
        const gf = gFields[i];
        if (gf.fn === 11 && gf.wt === 2) {
            const vi = parseValueInfo(modelBytes, gf);
            if (vi.name && vi.elemType) vtypes.set(vi.name, vi.elemType);
        } else if (gf.fn === 12 && gf.wt === 2) {
            const vi = parseValueInfo(modelBytes, gf);
            if (vi.name) outputNames.push(vi.name);
        } else if (gf.fn === 5 && gf.wt === 2) {
            const meta = parseInitializerMeta(modelBytes, gf);
            if (meta.dataType === FLOAT16) return modelBytes; // Already FP16
            initMetaByFieldIndex.set(i, meta);
            if (meta.name) {
                initNames.add(meta.name);
                vtypes.set(meta.name, meta.dataType);
            }
        } else if (gf.fn === 1 && gf.wt === 2) {
            nodeFieldIndices.push(i);
            parsedNodes.push(parseNode(modelBytes, gf));
        }
    }

    // Trace tensor element types through the graph
    for (const n of parsedNodes) {
        if (n.opType === 'Constant') {
            if (n.outputs[0] && n.constDataType) vtypes.set(n.outputs[0], n.constDataType);
        } else if (n.opType === 'Cast') {
            if (n.outputs[0] && n.castTo) vtypes.set(n.outputs[0], n.castTo);
        } else if (n.opType === 'Shape' || n.opType === 'Size' || n.opType === 'NonZero') {
            for (const o of n.outputs) vtypes.set(o, INT64);
        } else if (n.opType === 'Equal' || n.opType === 'Less' || n.opType === 'Greater' || n.opType === 'Not' || n.opType === 'And' || n.opType === 'Or') {
            for (const o of n.outputs) vtypes.set(o, BOOL);
        } else if (n.opType === 'Range') {
            if (n.outputs[0]) vtypes.set(n.outputs[0], vtypes.get(n.inputs[0]) ?? INT64);
        } else if (n.opType === 'ConstantOfShape') {
            if (n.outputs[0]) vtypes.set(n.outputs[0], n.constDataType ?? FLOAT);
        } else {
            let dt: number | undefined;
            for (const inp of n.inputs) {
                const t = vtypes.get(inp);
                if (t !== undefined) { dt = t; break; }
            }
            if (dt !== undefined) for (const o of n.outputs) vtypes.set(o, dt);
        }
    }

    // Select compute nodes to run in FP16
    const isFp16 = new Uint8Array(parsedNodes.length);
    let fp16Count = 0;
    for (let idx = 0; idx < parsedNodes.length; idx++) {
        const n = parsedNodes[idx];
        if (FP32_OPS.has(n.opType)) continue;
        const low = n.name.toLowerCase();
        if (low.includes('rotary') || low.includes('norm') || low.includes('bn') || low.includes('stem') || low.includes('task_heads')) continue;
        let hasFloat = false;
        for (const x of n.inputs) if (vtypes.get(x) === FLOAT) { hasFloat = true; break; }
        if (!hasFloat) for (const x of n.outputs) if (vtypes.get(x) === FLOAT) { hasFloat = true; break; }
        if (hasFloat) { isFp16[idx] = 1; fp16Count++; }
    }
    if (fp16Count === 0) return modelBytes;

    // Identify float initializers used exclusively by FP16 nodes
    const initUsedFp16 = new Set<string>();
    const initUsedFp32 = new Set<string>();
    for (let idx = 0; idx < parsedNodes.length; idx++) {
        const n = parsedNodes[idx];
        const target = isFp16[idx] ? initUsedFp16 : initUsedFp32;
        for (const inp of n.inputs) {
            if (initNames.has(inp) && vtypes.get(inp) === FLOAT) target.add(inp);
        }
    }
    const convertInitSet = new Set<string>();
    for (const name of initUsedFp16) if (!initUsedFp32.has(name)) convertInitSet.add(name);

    // Track produced dtype for every tensor
    const prodType = new Map<string, number>(vtypes);
    for (const name of convertInitSet) prodType.set(name, FLOAT16);
    for (let idx = 0; idx < parsedNodes.length; idx++) {
        if (!isFp16[idx]) continue;
        for (const o of parsedNodes[idx].outputs) {
            if (vtypes.get(o) === FLOAT) prodType.set(o, FLOAT16);
        }
    }

    // Build rewritten node list with minimal deduplicated Cast insertions
    const castCache = new Map<string, string>();
    const rewrittenNodes: Uint8Array[] = [];
    let castCounter = 0;

    const ensureType = (name: string, target: number): string => {
        if (!name) return name;
        const orig = vtypes.get(name);
        if (orig !== FLOAT && orig !== FLOAT16) return name;
        const cur = prodType.get(name) ?? orig;
        if (cur === target) return name;
        const key = `${name}\0${target}`;
        const existing = castCache.get(key);
        if (existing) return existing;
        const outName = `${name}__fp16cast_${target}`;
        rewrittenNodes.push(makeCastNode(name, outName, target, `__fp16cast_${castCounter++}`));
        castCache.set(key, outName);
        prodType.set(outName, target);
        return outName;
    };

    for (let idx = 0; idx < parsedNodes.length; idx++) {
        const n = parsedNodes[idx];
        const rawField = gFields[nodeFieldIndices[idx]];
        if (n.opType === 'Cast' || n.opType === 'Shape') {
            rewrittenNodes.push(modelBytes.subarray(rawField.dataStart, rawField.dataEnd));
            continue;
        }
        const target = isFp16[idx] ? FLOAT16 : FLOAT;
        let changed = false;
        const newInputs = n.inputs.slice();
        for (let i = 0; i < newInputs.length; i++) {
            const orig = vtypes.get(newInputs[i]);
            if (orig === FLOAT || orig === FLOAT16) {
                const mapped = ensureType(newInputs[i], target);
                if (mapped !== newInputs[i]) { newInputs[i] = mapped; changed = true; }
            }
        }
        rewrittenNodes.push(changed
            ? rewriteNodeWithInputs(modelBytes, n.fields, newInputs)
            : modelBytes.subarray(rawField.dataStart, rawField.dataEnd));
    }

    // Assemble rewritten GraphProto (strip stale value_info field 13; insert rewritten nodes and fp16 initializers)
    const graphWriter = new ByteWriter();
    let wroteNodes = false;
    for (let i = 0; i < gFields.length; i++) {
        const gf = gFields[i];
        if (gf.fn === 1 && gf.wt === 2) {
            if (!wroteNodes) {
                for (const nodePayload of rewrittenNodes) graphWriter.pushLengthDelimited(1, nodePayload);
                wroteNodes = true;
            }
        } else if (gf.fn === 5 && gf.wt === 2) {
            const meta = initMetaByFieldIndex.get(i)!;
            if (convertInitSet.has(meta.name)) {
                graphWriter.pushLengthDelimited(5, rewriteInitializerToFp16(modelBytes, meta.fields));
            } else {
                graphWriter.pushBytes(modelBytes.subarray(gf.rawStart, gf.rawEnd));
            }
        } else if (gf.fn === 13) {
            // Strip value_info so ONNX Runtime infers clean FP16/FP32 types
            continue;
        } else {
            graphWriter.pushBytes(modelBytes.subarray(gf.rawStart, gf.rawEnd));
        }
    }
    void outputNames;

    // Reassemble top-level ModelProto
    const modelWriter = new ByteWriter();
    for (const tf of topFields) {
        if (tf.fn === 7 && tf.wt === 2) {
            modelWriter.pushLengthDelimited(7, graphWriter.finish());
        } else {
            modelWriter.pushBytes(modelBytes.subarray(tf.rawStart, tf.rawEnd));
        }
    }
    return modelWriter.finish();
}
