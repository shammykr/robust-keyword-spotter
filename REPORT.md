# Security Assessment: Adversarial Robustness of the Keyword Spotter

## Summary

A keyword spotter trained the standard way is almost completely open to small,
quiet perturbations of the input audio. With a white-box PGD attack whose peak
amplitude is 0.001 of full scale (about -60 dBFS), its test accuracy drops from
94.5% to 3.3%. PGD adversarial training at the same budget raises accuracy
under that attack to 75.3%, at the cost of 3.8 points of clean accuracy
(94.5% -> 90.8%). For a device that acts on voice commands, the adversarially
trained model is the better default to ship.

## Threat model

- **Attacker goal:** make the device misclassify a clip: miss a real
  keyword, or fire a keyword (or the wrong one) that was never said.
- **Attacker knowledge:** white-box. The attacker has the model weights,
  including the DSP front end. This is the realistic worst case for a model
  that ships on a device someone can buy and take apart.
- **Attacker capability:** adds a perturbation `delta` to the raw 16 kHz
  waveform with `||delta||_inf <= eps`, then clips to the valid range [-1, 1].
  The attack runs through the full pipeline (STFT -> log-mel -> MFCC -> CNN),
  so it is a perturbation of the audio itself, not of the features.
- **Out of scope:** over-the-air playback (room acoustics, speaker and
  microphone response), universal or real-time perturbations, and attacks
  designed to get around adversarial training specifically (for example with
  expectation over transformations). The numbers below are for a digital
  attacker. Over the air, an attack would have to be stronger to get the
  same effect.

## Setup

| | |
|---|---|
| Data | Speech Commands v2: 6 keywords + `_unknown_` + `_silence_`, 1,500 training clips per class (12,000 total) to keep CPU training short. Official test split: 3,268 clips, every class balanced to the mean keyword count. |
| Model | torchaudio MFCC front end (40 coefficients, 101 frames) + 5-layer CNN, 279K parameters. |
| Training | Both models: 8 epochs, AdamW + one-cycle LR, time-shift and background-noise augmentation, same seed. |
| Adversarial training | PGD, eps = 0.001, 5 steps, step size 2.5 * eps / steps, random start. Every batch is replaced by its adversarial version (Madry et al.). |
| Attacks evaluated | FGSM (one step) and PGD (10 steps, random start) at eps in {0.0005, 0.001, 0.002, 0.004}, i.e. peak perturbation levels of -66, -60, -54 and -48 dBFS. |

## Results

Test accuracy (%) on the 3,268-clip test split.

| Attack | eps | Clean model | Adversarially trained |
|---|---:|---:|---:|
| None (clean) | - | **94.52** | 90.76 |
| FGSM | 0.0005 | 70.13 | 87.33 |
| FGSM | 0.001 | 70.96 | 85.71 |
| FGSM | 0.002 | 72.09 | 83.29 |
| FGSM | 0.004 | 73.01 | 79.25 |
| PGD-10 | 0.0005 | 6.00 | **80.91** |
| PGD-10 | 0.001 | 3.34 | **75.31** |
| PGD-10 | 0.002 | 2.66 | **66.83** |
| PGD-10 | 0.004 | 1.74 | **50.73** |

For reference, the same clean recipe trained on the full reduced dataset
(24,708 clips, 12 epochs) reaches 96.14% clean accuracy and is just as
vulnerable: 5.94% under PGD-10 at eps = 0.0005 and 3.34% at eps = 0.001.
More data and training do not buy robustness.

## Findings

1. **The undefended model is broken by inaudible-scale perturbations.** At
   eps = 0.0005, a peak level of -66 dBFS that sits well below the speech in a
   typical clip, PGD drives accuracy from 94.5% to 6.0%.

2. **FGSM badly underestimates the risk.** Against the clean model, FGSM
   leaves about 70% accuracy, and that number even goes *up* slightly as eps
   grows, while PGD at the same budget goes below 7%. The log in the log-mel
   stage makes the loss surface very non-linear around near-silent
   time-frequency bins, so a single gradient-sign step is a poor attack. A
   robustness claim backed only by FGSM numbers would be misleading; PGD is
   the number to quote.

3. **Adversarial training works, inside its budget.** At the training budget
   (eps = 0.001), PGD accuracy goes from 3.3% to 75.3%. At half the budget it
   is 80.9%. The protection weakens outside the budget it was trained for: at
   2x it is 66.8%, and at 4x (eps = 0.004) about half the clips are still
   fooled. That is still far better than the 1.7% of the clean model.

4. **Robustness costs clean accuracy.** The adversarially trained model loses
   3.8 points of clean accuracy (94.5% -> 90.8%) and took about 4x as long to
   train (105 s vs 27 s per epoch on CPU), because every batch needs five
   extra forward/backward passes to build the attack. This is the usual robustness/accuracy trade-off: the model gives up
   some fine, non-robust spectral cues that help on clean audio but are also
   what the attacker exploits.

5. **INT8 quantization does not change clean accuracy.** The INT8 ONNX export
   of the adversarially trained model scores 90.82% on the test split against
   90.76% for FP32. Robust accuracy of the INT8 model was not measured
   separately (the attacks need gradients, which the quantized ONNX graph does
   not provide).

## Robustness / accuracy trade-off

| | Clean | PGD-10 @ 0.0005 | PGD-10 @ 0.001 | PGD-10 @ 0.002 |
|---|---:|---:|---:|---:|
| Clean model | 94.52 | 6.00 | 3.34 | 2.66 |
| Adversarially trained | 90.76 | 80.91 | 75.31 | 66.83 |
| Change | -3.76 | +74.91 | +71.97 | +64.17 |

Giving up under 4 points of clean accuracy buys about 72 points of accuracy
under attack at the training budget.

## Recommendations

- Ship the adversarially trained model (`artifacts/kws_int8.onnx` is exported
  from it).
- Evaluate robustness with a multi-step attack (PGD or stronger), never FGSM
  alone.
- Do not let a keyword alone trigger a sensitive action (unlock, purchase).
  Use the streaming demo's posterior smoothing and threshold, and add a second
  confirmation step for anything with real consequences.
- If the expected attacker is stronger than eps = 0.001, retrain at a larger
  budget and expect clean accuracy to drop further. Longer training on the
  full dataset should recover part of that gap.

## Limitations

- White-box digital attacks only; no over-the-air or physical evaluation.
- One training budget (eps = 0.001) and one seed; no confidence intervals.
- Both models trained on a 12,000-clip subset for 8 epochs on CPU, so absolute
  accuracies are below what a full-length run reaches.
- PGD with 10 steps and one random restart. More steps or restarts would
  lower the robust numbers somewhat, so treat them as upper bounds.

Reproduce with:

```bash
python train.py --epochs 8 --max-per-class 1500 --out checkpoints/clean.pt
python train.py --adv pgd --eps 0.001 --pgd-steps 5 --epochs 8 --max-per-class 1500 --out checkpoints/adv_pgd.pt
python evaluate_adversarial.py --ckpt checkpoints/clean.pt
python evaluate_adversarial.py --ckpt checkpoints/adv_pgd.pt
```
