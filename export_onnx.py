"""Export a checkpoint to ONNX (FP32) and quantize it to INT8 with ONNX Runtime.

    python export_onnx.py --ckpt checkpoints/adv_pgd.pt --out-dir artifacts

The exported graph takes a raw (batch, 16000) float32 waveform, so the DSP
front end (STFT -> log-mel -> MFCC) runs inside ONNX Runtime and the edge
device needs nothing but onnxruntime and numpy.

Quantization is static, QDQ format, per-channel INT8 weights, calibrated on
validation clips. The front-end nodes stay in FP32: the log-mel features span
a wide dynamic range and the mel/DCT matrices are tiny, so quantizing them
costs accuracy for no real size gain. Every Conv and the final Gemm are INT8.
"""

import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from kws import config as C
from kws.data import load_split
from kws.model import load_checkpoint


class ClipReader(CalibrationDataReader):
    def __init__(self, waves: np.ndarray, input_name: str, batch: int = 32):
        self.batches = iter([waves[i : i + batch] for i in range(0, len(waves), batch)])
        self.input_name = input_name

    def get_next(self):
        batch = next(self.batches, None)
        return None if batch is None else {self.input_name: batch}


def frontend_nodes(model: onnx.ModelProto) -> list[str]:
    """Names of all nodes upstream of the first Conv (i.e. the DSP front end)."""
    producers = {out: node for node in model.graph.node for out in node.output}
    first_conv = next(n for n in model.graph.node if n.op_type == "Conv")
    seen, stack = set(), [first_conv.input[0]]
    while stack:
        node = producers.get(stack.pop())
        if node is None or node.name in seen:
            continue
        seen.add(node.name)
        stack.extend(node.input)
    return sorted(seen)


def onnx_accuracy(path: str, x: np.ndarray, y: np.ndarray) -> float:
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    correct = 0
    for i in range(0, len(y), 256):
        logits = sess.run(None, {name: x[i : i + 256]})[0]
        correct += (logits.argmax(1) == y[i : i + 256]).sum()
    return correct / len(y)


def to_float(waves: np.ndarray) -> np.ndarray:
    return waves.astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--name", default="kws")
    ap.add_argument("--data", default="data/speech_commands")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--calib-clips", type=int, default=512)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fp32_path = os.path.join(args.out_dir, f"{args.name}_fp32.onnx")
    prep_path = os.path.join(args.out_dir, f"{args.name}_fp32_prep.onnx")
    int8_path = os.path.join(args.out_dir, f"{args.name}_int8.onnx")

    # 1. Export FP32 (front end + CNN in one graph, dynamic batch).
    model = load_checkpoint(args.ckpt, "cpu")
    example = torch.zeros(1, C.CLIP_SAMPLES)
    batch = torch.export.Dim("batch", min=1, max=1024)
    torch.onnx.export(model, (example,), fp32_path, input_names=["waveform"],
                      output_names=["logits"], dynamic_shapes=({0: batch},),
                      opset_version=18, dynamo=True, external_data=False)

    # 2. Pre-process (shape inference + graph optimization, folds BN into Conv).
    quant_pre_process(fp32_path, prep_path, skip_symbolic_shape=True)  # no STFT rule

    # 3. Static INT8 quantization calibrated on validation clips.
    val_x, _ = load_split(args.data, "val", args.cache)
    rng = np.random.default_rng(0)
    calib = to_float(val_x[rng.choice(len(val_x), args.calib_clips, replace=False)])
    prep = onnx.load(prep_path)
    exclude = frontend_nodes(prep)
    quantize_static(prep_path, int8_path, ClipReader(calib, "waveform"),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    nodes_to_exclude=exclude)
    os.remove(prep_path)

    # 4. Sanity check: PyTorch vs FP32 ONNX vs INT8 ONNX accuracy on the test split.
    test_x, test_y = load_split(args.data, "test", args.cache)
    test_x = to_float(test_x)
    with torch.no_grad():
        correct = sum(
            (model(torch.from_numpy(test_x[i : i + 256])).argmax(1).numpy() == test_y[i : i + 256]).sum()
            for i in range(0, len(test_y), 256))
    torch_acc = correct / len(test_y)
    print(f"front-end nodes kept in FP32: {len(exclude)}")
    for label, path in (("fp32", fp32_path), ("int8", int8_path)):
        size = os.path.getsize(path) / 1024
        print(f"{label}: {path}  {size:8.1f} KiB  test_acc {onnx_accuracy(path, test_x, test_y) * 100:.2f}%")
    print(f"pytorch test_acc {torch_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
