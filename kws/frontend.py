"""DSP front end: waveform -> STFT power spectrum -> log-mel -> MFCC.

Every stage is a differentiable torchaudio op, so gradients flow from the
classifier back to the raw waveform. The adversarial attacks rely on that.
"""

import torch
import torch.nn as nn
import torchaudio
import torchaudio.functional as AF

from . import config as C


class MFCCFrontEnd(nn.Module):
    def __init__(self):
        super().__init__()
        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=C.N_FFT,
            win_length=C.WIN_LENGTH,
            hop_length=C.HOP_LENGTH,
            power=2.0,
            center=True,
        )
        self.mel = torchaudio.transforms.MelScale(
            n_mels=C.N_MELS,
            sample_rate=C.SAMPLE_RATE,
            f_min=C.F_MIN,
            f_max=C.F_MAX,
            n_stft=C.N_FFT // 2 + 1,
        )
        # DCT-II matrix (n_mels x n_mfcc), the same one torchaudio.transforms.MFCC uses.
        dct = AF.create_dct(C.N_MFCC, C.N_MELS, norm="ortho")
        self.register_buffer("dct", dct)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (batch, samples) in [-1, 1] -> (batch, 1, n_mfcc, frames)."""
        power = self.stft(wav)                      # (B, n_fft/2+1, T)
        log_mel = torch.log(self.mel(power) + 1e-6)  # (B, n_mels, T)
        mfcc = torch.matmul(log_mel.transpose(1, 2), self.dct).transpose(1, 2)
        return mfcc.unsqueeze(1)
