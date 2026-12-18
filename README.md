# Adversarially Robust Keyword Spotter

A small speech keyword spotting model for edge devices. It listens to 1-second
audio windows and classifies them as one of six keywords (`yes`, `no`, `up`,
`down`, `stop`, `go`), `_unknown_` (any other word) or `_silence_`.

The project covers the full path from training to deployment, with a security
angle:

- a DSP front end in torchaudio (STFT -> log-mel -> MFCC) feeding a compact CNN,
  trained on Google Speech Commands v2;
- an adversarial robustness evaluation with FGSM and PGD attacks applied
  directly to the raw waveform (L-inf budget);
- a PGD adversarial training mode, with a short security assessment in
  [REPORT.md](REPORT.md) comparing the clean and adversarially trained models;
- ONNX export and INT8 quantization with ONNX Runtime, plus notes for running
  on ARM boards such as a Raspberry Pi;
- a streaming demo that classifies sliding 1-second windows from a microphone
  or a WAV file.

## Architecture

```
 16 kHz waveform (1 s = 16000 samples)
        |
        v
 +--------------------------- DSP front end (torchaudio) ----------------------------+
 |  STFT (480-pt Hann, 10 ms hop) -> |X|^2 -> 40 mel bands -> log -> DCT-II (40 MFCC)  |
 +-----------------------------------------------------------------------------------+
        |  (1, 40, 101) feature map
        v
 +------------------------------- Compact CNN (~279K params) -------------------------+
 |  BN -> Conv3x3(32) -> Conv3x3/2(64) -> Conv3x3(64) -> Conv3x3/2(128) -> Conv3x3(128) |
 |  (each conv: BatchNorm + ReLU) -> global avg pool -> dropout -> Linear(8)           |
 +-----------------------------------------------------------------------------------+
        |
        v
 logits over [yes, no, up, down, stop, go, _unknown_, _silence_]
```

The front end is part of the PyTorch model, so it is differentiable end to end.
That matters twice: the attacks compute gradients with respect to the raw
waveform (the thing an attacker can actually change), and the ONNX export
contains the whole pipeline, so an edge device feeds it raw audio and needs
only `onnxruntime` and `numpy`.

## Layout

```
kws/
  config.py      labels, sample rate, front-end parameters
  frontend.py    STFT -> log-mel -> MFCC module (torchaudio)
  model.py       compact CNN and the end-to-end KeywordSpotter
  data.py        Speech Commands v2 loading, splits, caching, augmentation
  attacks.py     waveform-domain FGSM and PGD (L-inf)
train.py                  training, with optional PGD adversarial training (--adv pgd)
evaluate_adversarial.py   clean, FGSM and PGD robust accuracy on the test split
export_onnx.py            ONNX export (FP32) and INT8 static quantization
bench.py                  model size and CPU latency, FP32 vs INT8
stream_demo.py            sliding-window keyword spotting from a mic or WAV file
REPORT.md                 security assessment: clean vs adversarially trained
results/                  evaluation output (JSON) behind the tables below
```

## How to run

Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Speech Commands v2 (about 2.3 GB download)
mkdir -p data/speech_commands
curl -L http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz \
  | tar -xz -C data/speech_commands
```

Train the two models. The dataset is the six keywords plus an `_unknown_`
and a `_silence_` class, each capped at the mean keyword count (24.7K training
clips). `--max-per-class 1500` shrinks it to 12K clips, which is what the
results below use so that adversarial training finishes in about 15 minutes on
a laptop CPU. The first run decodes the WAV files once into `data/cache/`.

```bash
# standard training
python train.py --epochs 8 --max-per-class 1500 --out checkpoints/clean.pt

# PGD adversarial training (eps = 0.001 on the [-1, 1] waveform, 5 PGD steps per batch)
python train.py --adv pgd --eps 0.001 --pgd-steps 5 --epochs 8 --max-per-class 1500 \
  --out checkpoints/adv_pgd.pt
```

`--device cpu|mps|cuda` overrides the automatic device choice.

Evaluate clean and robust accuracy (FGSM and 10-step PGD at several epsilons):

```bash
python evaluate_adversarial.py --ckpt checkpoints/clean.pt   --json results/clean.json
python evaluate_adversarial.py --ckpt checkpoints/adv_pgd.pt --json results/adv_pgd.json
```

The attacks perturb the raw waveform before the front end and are projected
back into the L-inf ball after every PGD step. See [REPORT.md](REPORT.md) for
the threat model and findings.

Export to ONNX, quantize to INT8 and benchmark:

```bash
python export_onnx.py --ckpt checkpoints/adv_pgd.pt --name kws
python bench.py --fp32 artifacts/kws_fp32.onnx --int8 artifacts/kws_int8.onnx
```

Run the streaming demo:

```bash
python stream_demo.py --wav recording.wav            # any sample rate, resampled to 16 kHz
python stream_demo.py --mic                          # default microphone
python stream_demo.py --mic --model artifacts/kws_fp32.onnx --threshold 0.8
```

The demo slides a 1-second window forward every 250 ms (`--hop-ms`), averages
the class probabilities over the last three windows (`--smooth`) and prints a
keyword when its averaged probability passes `--threshold`.

## Running on ARM / Raspberry Pi

The exported model takes the raw waveform, so the device does not need
PyTorch or torchaudio.

1. Use a 64-bit OS (Raspberry Pi OS 64-bit or Ubuntu arm64) on a Pi 3, 4 or 5.
   ONNX Runtime publishes `aarch64` Linux wheels on PyPI; there are no official
   wheels for 32-bit `armv7l`.
2. Install the runtime dependencies only:
   ```bash
   sudo apt install libportaudio2 libsndfile1      # for sounddevice and soundfile
   pip install onnxruntime numpy soundfile sounddevice
   ```
3. Copy `kws/__init__.py`, `kws/config.py`, `stream_demo.py`, `bench.py` and
   `artifacts/kws_int8.onnx` to the board, keeping the same layout.
4. Check latency on the board and pick a thread count (the Pi has four cores):
   ```bash
   python bench.py --threads 1
   python bench.py --threads 4
   ```
5. Run `python stream_demo.py --mic`. A USB microphone shows up as an ALSA
   device; `python -c "import sounddevice; print(sounddevice.query_devices())"`
   lists it if the default device is not the right one.

Notes:

- The INT8 model uses QDQ format. ONNX Runtime fuses the QuantizeLinear /
  DequantizeLinear pairs into integer Conv kernels, which use the Arm dot-product
  instructions where the CPU has them (Cortex-A76 on the Pi 5; the Pi 4's
  Cortex-A72 falls back to slower integer paths).
- The demo runs one inference every 250 ms (the default hop), so each window
  has a 250 ms budget to keep up in real time. The latency numbers below come
  from an Apple M5, not a Pi; run `bench.py` on the board for real figures.

## Results

All numbers below were measured on an Apple M5 laptop (arm64, macOS) with
PyTorch 2.16 and ONNX Runtime 1.32. Accuracy is on the official Speech
Commands v2 test split (3,268 clips, 8 classes).

### Accuracy: clean vs adversarially trained

Both models: same 12,000-clip training subset, 8 epochs, same seed. Attacks
are white-box, waveform-domain, L-inf. PGD uses 10 steps with a random start.
An eps of 0.001 is a peak perturbation of about -60 dBFS.

| Attack | eps | Clean model | PGD adversarially trained (eps = 0.001) |
|---|---:|---:|---:|
| None | - | **94.52%** | 90.76% |
| FGSM | 0.0005 | 70.13% | 87.33% |
| FGSM | 0.001 | 70.96% | 85.71% |
| FGSM | 0.002 | 72.09% | 83.29% |
| FGSM | 0.004 | 73.01% | 79.25% |
| PGD-10 | 0.0005 | 6.00% | **80.91%** |
| PGD-10 | 0.001 | 3.34% | **75.31%** |
| PGD-10 | 0.002 | 2.66% | **66.83%** |
| PGD-10 | 0.004 | 1.74% | **50.73%** |

Adversarial training costs 3.8 points of clean accuracy and raises accuracy
under PGD at the training budget from 3.3% to 75.3%. A clean model trained
longer on the full 24.7K-clip set reaches 96.14% clean accuracy but is just as
fragile (3.34% under PGD-10 at eps = 0.001). FGSM numbers are much higher than
PGD for the clean model, so FGSM on its own overstates robustness; the report
explains why.

### ONNX export: FP32 vs INT8

The exported model is the adversarially trained one, with the DSP front end
inside the graph. `bench.py`, batch 1 (one 1-second clip), ONNX Runtime CPU
execution provider, 1,000 timed runs after 50 warm-up runs:

| Model | File size | Test accuracy | Mean latency | p95 latency |
|---|---:|---:|---:|---:|
| FP32 ONNX | 1,183.9 KiB | 90.76% | 3.10 ms | 3.14 ms |
| INT8 ONNX | 336.9 KiB | 90.82% | 2.87 ms | 2.90 ms |

- **Size:** the INT8 file is **3.51x smaller**. The CNN weights on their own
  shrink 3.90x (1,087 KiB -> 278 KiB, close to the ideal 4x for FP32 -> INT8;
  the rest is per-channel scales and INT32 biases). The whole file does not
  reach 4x because the front end's constants (mel filterbank, DCT matrix and
  STFT window, 46 KiB) are deliberately kept in FP32.
- **Accuracy:** static INT8 quantization (per-channel weights, calibrated on
  512 validation clips) does not lose accuracy here.
- **Latency:** with one thread INT8 is 1.08x faster. The model is small enough
  that the FP32 front end and the fixed per-call overhead account for a large
  share of the time. With `--threads 4` both models get slower (FP32 4.27 ms
  mean / 5.59 ms p95, INT8 4.48 ms / 4.87 ms): the work per call is too small
  to split across threads, so use one thread on the device.
- On a Raspberry Pi the absolute latency will be higher. Run `bench.py` on the
  board; the 250 ms hop of the streaming demo leaves a wide margin.
