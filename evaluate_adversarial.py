"""Clean, FGSM and PGD robust accuracy on the Speech Commands test split.

    python evaluate_adversarial.py --ckpt checkpoints/clean.pt --eps 0.0005 0.001 0.002 0.004
"""

import argparse
import json

import torch
from torch.utils.data import DataLoader

from kws.attacks import fgsm, pgd
from kws.data import ClipDataset, load_split
from kws.model import load_checkpoint
from train import pick_device


def evaluate(model, loader, device, eps_list, pgd_steps):
    counts = {"clean": 0}
    for eps in eps_list:
        counts[f"fgsm@{eps}"] = 0
        counts[f"pgd{pgd_steps}@{eps}"] = 0
    total = 0
    for wav, y in loader:
        wav, y = wav.to(device), y.to(device)
        with torch.no_grad():
            counts["clean"] += (model(wav).argmax(1) == y).sum().item()
        for eps in eps_list:
            for name, adv in ((f"fgsm@{eps}", fgsm(model, wav, y, eps)),
                              (f"pgd{pgd_steps}@{eps}", pgd(model, wav, y, eps, pgd_steps))):
                with torch.no_grad():
                    counts[name] += (model(adv).argmax(1) == y).sum().item()
        total += len(y)
    return {k: v / total for k, v in counts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/speech_commands")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0005, 0.001, 0.002, 0.004])
    ap.add_argument("--pgd-steps", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--json", help="optional path to write results as JSON")
    args = ap.parse_args()

    device = pick_device(args.device)
    model = load_checkpoint(args.ckpt, device)
    test_x, test_y = load_split(args.data, "test", args.cache)
    loader = DataLoader(ClipDataset(test_x, test_y), batch_size=args.batch_size)

    results = evaluate(model, loader, device, args.eps, args.pgd_steps)
    print(f"{args.ckpt}  (n={len(test_y)}, device={device})")
    for name, acc in results.items():
        print(f"  {name:<16} {acc * 100:6.2f}%")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ckpt": args.ckpt, "n": len(test_y), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
