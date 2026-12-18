"""Train the keyword spotter on Speech Commands v2.

    python train.py --out checkpoints/clean.pt
    python train.py --adv pgd --eps 0.002 --out checkpoints/adv_pgd.pt

With --adv pgd each training batch is replaced by PGD adversarial examples
generated against the current model (Madry et al. min-max training).
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from kws.attacks import pgd
from kws.data import ClipDataset, augment, load_noise, load_split
from kws.model import KeywordSpotter


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for wav, y in loader:
        pred = model(wav.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/speech_commands")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="checkpoints/clean.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="cap clips per class to shorten training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--adv", choices=["none", "pgd"], default="none",
                    help="adversarial training mode")
    ap.add_argument("--eps", type=float, default=0.002, help="L-inf budget for --adv pgd")
    ap.add_argument("--pgd-steps", type=int, default=7)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    train_x, train_y = load_split(args.data, "train", args.cache, args.max_per_class)
    val_x, val_y = load_split(args.data, "val", args.cache)
    noise = [torch.from_numpy(n) for n in load_noise(args.data)]
    train_loader = DataLoader(ClipDataset(train_x, train_y), batch_size=args.batch_size,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(ClipDataset(val_x, val_y), batch_size=256)
    print(f"device={device} train={len(train_y)} val={len(val_y)} adv={args.adv}")

    model = KeywordSpotter().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader))

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for wav, y in train_loader:
            wav = augment(wav, noise).to(device)
            y = y.to(device)
            if args.adv == "pgd":
                # Craft the attack with BN/dropout in eval mode, then train on it.
                model.eval()
                wav = pgd(model, wav, y, args.eps, args.pgd_steps)
                model.train()
            loss = F.cross_entropy(model(wav), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        val_acc = accuracy(model, val_loader, device)
        print(f"epoch {epoch:2d}  loss {running / len(train_loader):.3f}  "
              f"val_acc {val_acc:.4f}  ({time.time() - t0:.0f}s)")
        if val_acc >= best:
            best = val_acc
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "val_acc": val_acc}, args.out)
    print(f"best val_acc {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
