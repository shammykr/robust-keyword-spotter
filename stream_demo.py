"""Streaming keyword spotting over 1-second sliding windows.

    python stream_demo.py --wav some_recording.wav
    python stream_demo.py --mic

Runs on onnxruntime + numpy only (sounddevice for --mic, soundfile for
--wav), so it is the script to copy onto a Raspberry Pi. A 1 s window slides
forward by --hop-ms; posteriors are averaged over the last few windows and a
keyword fires when its smoothed probability passes --threshold.
"""

import argparse
import queue
from collections import deque

import numpy as np
import onnxruntime as ort

from kws import config as C


class Spotter:
    def __init__(self, model_path: str, threshold: float, smooth: int, threads: int):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.threshold = threshold
        self.history = deque(maxlen=smooth)
        self.last_label = None

    def __call__(self, window: np.ndarray):
        logits = self.sess.run(None, {self.input: window[None, :].astype(np.float32)})[0][0]
        probs = np.exp(logits - logits.max())
        self.history.append(probs / probs.sum())
        avg = np.mean(self.history, axis=0)
        idx = int(avg.argmax())
        label, prob = C.LABELS[idx], float(avg[idx])
        if label in C.KEYWORDS and prob >= self.threshold:
            if label != self.last_label:  # suppress repeats of the same detection
                self.last_label = label
                return label, prob
        elif prob >= self.threshold:
            self.last_label = None
        return None


def resample(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == C.SAMPLE_RATE:
        return audio
    n_out = int(round(len(audio) * C.SAMPLE_RATE / sr))
    return np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio)


def run_wav(spotter: Spotter, path: str, hop: int):
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = resample(audio.mean(axis=1), sr).astype(np.float32)
    if len(audio) < C.CLIP_SAMPLES:
        audio = np.pad(audio, (0, C.CLIP_SAMPLES - len(audio)))
    for start in range(0, len(audio) - C.CLIP_SAMPLES + 1, hop):
        hit = spotter(audio[start : start + C.CLIP_SAMPLES])
        if hit:
            t = (start + C.CLIP_SAMPLES) / C.SAMPLE_RATE
            print(f"[{t:7.2f}s] {hit[0]:<5} p={hit[1]:.2f}")


def run_mic(spotter: Spotter, hop: int):
    import sounddevice as sd

    blocks: queue.Queue = queue.Queue()
    window = np.zeros(C.CLIP_SAMPLES, dtype=np.float32)

    def callback(indata, frames, time_info, status):
        blocks.put(indata[:, 0].copy())

    print("listening... (Ctrl+C to stop)")
    with sd.InputStream(samplerate=C.SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=hop, callback=callback):
        try:
            while True:
                block = blocks.get()
                window = np.concatenate([window[len(block):], block])
                hit = spotter(window)
                if hit:
                    print(f"{hit[0]:<5} p={hit[1]:.2f}")
        except KeyboardInterrupt:
            pass


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", help="16-bit/float WAV file (any rate, resampled to 16 kHz)")
    src.add_argument("--mic", action="store_true", help="stream from the default microphone")
    ap.add_argument("--model", default="artifacts/kws_int8.onnx")
    ap.add_argument("--hop-ms", type=int, default=250)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--smooth", type=int, default=3, help="windows to average")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    spotter = Spotter(args.model, args.threshold, args.smooth, args.threads)
    hop = C.SAMPLE_RATE * args.hop_ms // 1000
    if args.wav:
        run_wav(spotter, args.wav, hop)
    else:
        run_mic(spotter, hop)


if __name__ == "__main__":
    main()
