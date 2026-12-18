"""Waveform-domain L-inf attacks (FGSM and PGD).

The perturbation is added to the raw 16 kHz waveform before the DSP front end,
so it is something an attacker could in principle play into a microphone.
Waveforms live in [-1, 1]; an epsilon of 0.002 is about -54 dBFS.
"""

import torch
import torch.nn.functional as F


def fgsm(model, wav: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    wav = wav.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(wav), y)
    (grad,) = torch.autograd.grad(loss, wav)
    return (wav + eps * grad.sign()).clamp(-1.0, 1.0).detach()


def pgd(model, wav: torch.Tensor, y: torch.Tensor, eps: float, steps: int = 10,
        alpha: float | None = None, random_start: bool = True) -> torch.Tensor:
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    orig = wav.clone().detach()
    adv = orig.clone()
    if random_start:
        adv = (adv + torch.empty_like(adv).uniform_(-eps, eps)).clamp(-1.0, 1.0)
    for _ in range(steps):
        adv.requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        (grad,) = torch.autograd.grad(loss, adv)
        adv = adv.detach() + alpha * grad.sign()
        adv = torch.min(torch.max(adv, orig - eps), orig + eps).clamp(-1.0, 1.0)
    return adv.detach()
