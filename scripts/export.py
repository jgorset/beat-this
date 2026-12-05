"""Export the upstream final0 checkpoint and its exact preprocessing constants."""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import onnx
import torch
from beat_this.inference import Audio2Frames


class BeatThisExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spect):
        result = self.model(spect)
        return result["beat"], result["downbeat"]


def convert_mixed_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert compute ops and weights to FP16 while keeping norms, RoPE, stem, and heads in FP32."""
    from onnx import TensorProto, helper, numpy_helper

    vtypes = {vi.name: vi.type.tensor_type.elem_type for vi in model.graph.input}
    for init in model.graph.initializer:
        vtypes[init.name] = init.data_type
    for n in model.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    vtypes[n.output[0]] = a.t.data_type
                elif a.name in ("value_float", "value_floats"):
                    vtypes[n.output[0]] = TensorProto.FLOAT
                elif a.name in ("value_int", "value_ints"):
                    vtypes[n.output[0]] = TensorProto.INT64
        elif n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to":
                    vtypes[n.output[0]] = a.i
        elif n.op_type in ("Shape", "Size", "NonZero"):
            for o in n.output:
                vtypes[o] = TensorProto.INT64
        elif n.op_type in ("Equal", "Less", "Greater", "Not", "And", "Or"):
            for o in n.output:
                vtypes[o] = TensorProto.BOOL
        elif n.op_type == "Range":
            vtypes[n.output[0]] = vtypes.get(n.input[0], TensorProto.INT64)
        elif n.op_type == "ConstantOfShape":
            dt = TensorProto.FLOAT
            for a in n.attribute:
                if a.name == "value":
                    dt = a.t.data_type
            vtypes[n.output[0]] = dt
        else:
            dt = next((vtypes[x] for x in n.input if x in vtypes), None)
            if dt is not None:
                for o in n.output:
                    vtypes[o] = dt

    fp32_ops = {
        "ReduceL2", "Clip", "Sqrt", "BatchNormalization", "Range", "Pow", "ConstantOfShape",
        "Shape", "Gather", "Constant", "Cast", "Equal", "Where", "Expand", "NonZero",
        "Less", "Greater", "Not", "And", "Or", "Erf",
    }
    fp16_idx = set()
    for idx, n in enumerate(model.graph.node):
        if n.op_type in fp32_ops:
            continue
        low = n.name.lower()
        if any(k in low for k in ("rotary", "norm", "bn", "stem", "task_heads")):
            continue
        if any(vtypes.get(x) == TensorProto.FLOAT for x in list(n.input) + list(n.output)):
            fp16_idx.add(idx)

    init_map = {init.name: init for init in model.graph.initializer}
    init_fp16, init_fp32 = set(), set()
    for idx, n in enumerate(model.graph.node):
        bucket = init_fp16 if idx in fp16_idx else init_fp32
        for inp in n.input:
            if inp in init_map and init_map[inp].data_type == TensorProto.FLOAT:
                bucket.add(inp)
    for name in init_fp16 - init_fp32:
        init = init_map[name]
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), name=name))
        vtypes[name] = TensorProto.FLOAT16

    prod_type = dict(vtypes)
    for idx, n in enumerate(model.graph.node):
        if idx in fp16_idx:
            for o in n.output:
                if vtypes.get(o) == TensorProto.FLOAT:
                    prod_type[o] = TensorProto.FLOAT16

    cast_cache = {}
    new_nodes = []

    def ensure_type(name: str, target: int) -> str:
        if not name or name not in vtypes:
            return name
        cur = prod_type.get(name, vtypes.get(name))
        if cur not in (TensorProto.FLOAT, TensorProto.FLOAT16) or cur == target:
            return name
        key = (name, target)
        if key in cast_cache:
            return cast_cache[key]
        out_name = f"{name}__fp16cast_{target}"
        new_nodes.append(helper.make_node("Cast", [name], [out_name], to=target, name=f"__fp16cast_{len(cast_cache)}"))
        cast_cache[key] = out_name
        prod_type[out_name] = target
        return out_name

    for idx, n in enumerate(model.graph.node):
        if n.op_type in ("Cast", "Shape"):
            new_nodes.append(n)
            continue
        target = TensorProto.FLOAT16 if idx in fp16_idx else TensorProto.FLOAT
        for i, inp in enumerate(n.input):
            if vtypes.get(inp) in (TensorProto.FLOAT, TensorProto.FLOAT16):
                n.input[i] = ensure_type(inp, target)
        new_nodes.append(n)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.value_info[:]
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".tmp/export"))
    parser.add_argument("--fp16", action="store_true", help="Also emit a mixed-precision FP16 model for WebGPU.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tracker = Audio2Frames(checkpoint_path="final0", device="cpu")
    model = BeatThisExport(tracker.model).eval()
    with torch.inference_mode():
        model(torch.zeros(1, 1500, 128))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            torch.onnx.export(model, torch.zeros(1, 1500, 128), args.out / "beat-this.onnx",
                              opset_version=17, dynamo=False, input_names=["spect"],
                              output_names=["beat", "downbeat"],
                              dynamic_axes={"spect": {1: "frames"}, "beat": {1: "frames"}, "downbeat": {1: "frames"}})
    onnx.checker.check_model(str(args.out / "beat-this.onnx"))
    if args.fp16:
        fp16_model = convert_mixed_fp16(onnx.load(str(args.out / "beat-this.onnx")))
        onnx.save(fp16_model, str(args.out / "beat-this-fp16.onnx"))
        onnx.checker.check_model(str(args.out / "beat-this-fp16.onnx"))
    filters = tracker.spect.spect_class.mel_scale.fb.numpy().astype(np.float32)
    window = tracker.spect.spect_class.spectrogram.window.numpy().astype(np.float32)
    assert filters.shape == (513, 128) and window.shape == (1024,)
    preprocessing = {"window": window.tolist(), "filters": [
        [[int(bin_), float(filters[bin_, band])] for bin_ in np.flatnonzero(filters[:, band])]
        for band in range(128)
    ]}
    (args.out / "preprocessing.json").write_text(json.dumps(preprocessing, separators=(",", ":")), encoding="utf8")
    model_bytes = (args.out / "beat-this.onnx").read_bytes()
    print(json.dumps({"checkpoint": "final0", "bytes": len(model_bytes), "sha256": hashlib.sha256(model_bytes).hexdigest()}))


if __name__ == "__main__":
    main()
