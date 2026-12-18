"""Model size and CPU latency of the FP32 vs INT8 ONNX models.

    python bench.py --fp32 artifacts/kws_fp32.onnx --int8 artifacts/kws_int8.onnx

Latency is one 1-second clip (batch 1) through the full graph, DSP front end
included, on the ONNX Runtime CPU execution provider.
"""

import argparse
import os
import platform
import time

import numpy as np
import onnxruntime as ort


def latency_ms(path: str, runs: int, warmup: int, threads: int) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    clip = (rng.standard_normal((1, 16000)) * 0.05).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: clip})
    times = np.empty(runs)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: clip})
        times[i] = (time.perf_counter() - t0) * 1000
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="artifacts/kws_fp32.onnx")
    ap.add_argument("--int8", default="artifacts/kws_int8.onnx")
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    print(f"{platform.machine()} / {platform.processor() or platform.system()}, "
          f"onnxruntime {ort.__version__}, threads={args.threads}, runs={args.runs}\n")
    print(f"| Model | Size (KiB) | Mean latency (ms) | p95 latency (ms) |")
    print(f"|---|---:|---:|---:|")
    sizes = {}
    for label, path in (("FP32", args.fp32), ("INT8", args.int8)):
        sizes[label] = os.path.getsize(path) / 1024
        t = latency_ms(path, args.runs, args.warmup, args.threads)
        print(f"| {label} | {sizes[label]:.1f} | {t.mean():.3f} | {np.percentile(t, 95):.3f} |")
    print(f"\nsize reduction: {sizes['FP32'] / sizes['INT8']:.2f}x")


if __name__ == "__main__":
    main()
