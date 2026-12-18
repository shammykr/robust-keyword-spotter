"""Shared constants for data, front end and model."""

SAMPLE_RATE = 16000
CLIP_SAMPLES = SAMPLE_RATE  # 1-second clips

KEYWORDS = ["yes", "no", "up", "down", "stop", "go"]
UNKNOWN = "_unknown_"
SILENCE = "_silence_"
LABELS = KEYWORDS + [UNKNOWN, SILENCE]
NUM_CLASSES = len(LABELS)

# DSP front end: 30 ms window, 10 ms hop -> 101 frames per 1 s clip.
N_FFT = 480
WIN_LENGTH = 480
HOP_LENGTH = 160
N_MELS = 40
N_MFCC = 40
F_MIN = 20.0
F_MAX = 7600.0
