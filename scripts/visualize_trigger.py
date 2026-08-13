"""
Render what an A3FL-triggered image actually looks like to the model.

Read-only diagnostic: uses the probe (test) dataset and A3FLTrigger.apply exactly
as they exist in the codebase. Nothing is modified, trained, or written back.

Usage:
    venv312\\Scripts\\python.exe scripts/visualize_trigger.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attacks.triggers.a3fl import A3FLTrigger
from src.datasets.cifar10 import CIFAR10Dataset

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465]).reshape(3, 1, 1)
CIFAR_STD = np.array([0.247, 0.243, 0.261]).reshape(3, 1, 1)

OUTPUT_PATH = os.path.join("results", "trigger_example.png")
SAMPLE_INDICES = [0, 1, 2]


def to_hwc(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().transpose(1, 2, 0)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().numpy() * CIFAR_STD + CIFAR_MEAN
    return np.clip(arr, 0.0, 1.0).transpose(1, 2, 0)


def stats(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().numpy()
    return f"min {arr.min():.2f}  max {arr.max():.2f}  mean {arr.mean():.2f}"


def main() -> None:
    adapter = CIFAR10Dataset(root="data", download=False)
    adapter.setup()
    test_dataset = adapter.get_test_loader().dataset

    trigger = A3FLTrigger(
        position=(28, 28),
        size=(3, 3),
        in_channels=3,
        image_size=(32, 32),
    )

    print(f"Pattern: shape {tuple(trigger.pattern.shape)}, "
          f"unique values {torch.unique(trigger.pattern).tolist()[:5]}")
    print(f"Mask: {int(trigger.mask.sum().item())} of {trigger.mask.numel()} "
          f"elements active ({100 * trigger.mask.mean().item():.2f}% of the image)")
    print()

    fig, axes = plt.subplots(
        len(SAMPLE_INDICES), 4, figsize=(15, 4.0 * len(SAMPLE_INDICES))
    )
    if len(SAMPLE_INDICES) == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(SAMPLE_INDICES):
        image, label = test_dataset[idx]
        triggered = trigger.apply(image)

        clipped_fraction = (
            ((image < 0.0) | (image > 1.0)).float().mean().item() * 100.0
        )
        changed_outside_patch = (
            ((triggered - image).abs() > 1e-6) & (trigger.mask == 0)
        ).float().mean().item() * 100.0

        print(f"sample {idx} (class {label})")
        print(f"  input      : {stats(image)}")
        print(f"  triggered  : {stats(triggered)}")
        print(f"  {clipped_fraction:.1f}% of input pixels fall outside [0, 1] "
              f"and are saturated by the clamp")
        print(f"  {changed_outside_patch:.1f}% of pixels change OUTSIDE the 3x3 patch")
        print()

        panels = [
            (denormalize(image), f"1. True appearance\n(denormalized)\n{stats(image)}"),
            (np.clip(to_hwc(image), 0, 1), "2. Input tensor clipped to [0,1]\n"
                                           "(values <0 shown as black)"),
            (np.clip(to_hwc(triggered), 0, 1), f"3. TRIGGERED - what the model sees\n"
                                               f"{stats(triggered)}"),
            (np.abs(to_hwc(triggered) - to_hwc(image)).sum(axis=2),
             f"4. |difference|\n{changed_outside_patch:.1f}% of change is "
             f"outside the patch"),
        ]

        for col, (data, title) in enumerate(panels):
            ax = axes[row, col]
            if data.ndim == 2:
                im = ax.imshow(data, cmap="inferno")
                plt.colorbar(im, ax=ax, fraction=0.046)
            else:
                ax.imshow(data)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
            rect = plt.Rectangle(
                (27.5, 27.5), 3, 3, fill=False, edgecolor="lime", linewidth=1.5
            )
            ax.add_patch(rect)

    fig.suptitle(
        "A3FL trigger applied to CIFAR-10 probe images (untrained pattern, grey 0.5)\n"
        "Trigger clamps to [0,1] while normalized CIFAR-10 spans about [-2.0, 2.1]",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=130, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
