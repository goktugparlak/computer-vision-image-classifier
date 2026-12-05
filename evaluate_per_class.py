
import argparse
import json
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from models.cnn import CustomCNN
from models.transfer_model import create_resnet18
from utils.constants import CIFAR10_CLASSES
from utils.data import get_dataloaders


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["custom", "resnet"],
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    _, val_loader, test_loader = get_dataloaders(
        model_name=args.model
    )

    loader = val_loader if args.split == "val" else test_loader

    if args.model == "custom":
        model = CustomCNN(num_classes=10)
    else:
        model = create_resnet18(
            num_classes=10,
            freeze_backbone=True
        )

    checkpoint_path = Path("saved_models") / f"{args.model}_best.pth"

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device)
    )

    model.to(device)
    model.eval()

    n = len(CIFAR10_CLASSES)
    confusion = torch.zeros(n, n, dtype=torch.long)

    for images, labels in loader:
        images = images.to(device)
        predictions = model(images).argmax(dim=1).cpu()

        indices = labels * n + predictions

        confusion += torch.bincount(
            indices, minlength=n * n
        ).reshape(n, n)

    per_class = {}

    print(f"\nModel: {args.model}")
    print(f"Dataset: {args.split}")

    print(
        f"\n{'Class':<14}{'Precision':>12}"
        f"{'Recall':>12}{'F1-score':>12}{'Support':>10}"
    )

    print("-" * 60)

    for i, name in enumerate(CIFAR10_CLASSES):

        tp = confusion[i, i].item()
        actual = confusion[i].sum().item()
        predicted = confusion[:, i].sum().item()

        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        per_class[name] = {
            "accuracy": recall,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": actual,
        }

        print(
            f"{name:<14}{precision:>11.2%}"
            f"{recall:>12.2%}{f1:>12.2%}{actual:>10}"
        )

    accuracy = (
        confusion.diag().sum().item()
        / confusion.sum().item()
    )

    macro_precision = sum(
        m["precision"] for m in per_class.values()
    ) / n

    macro_recall = sum(
        m["recall"] for m in per_class.values()
    ) / n

    macro_f1 = sum(
        m["f1_score"] for m in per_class.values()
    ) / n

    print(f"\nOverall accuracy: {accuracy:.2%}")
    print(f"Macro precision: {macro_precision:.2%}")
    print(f"Macro recall: {macro_recall:.2%}")
    print(f"Macro F1-score: {macro_f1:.2%}")

    confusion_no_diag = confusion.clone()
    confusion_no_diag.fill_diagonal_(0)

    top_errors = confusion_no_diag.flatten().topk(5)

    mistakes = []

    print("\nMost common classification mistakes:")

    for count, idx in zip(
        top_errors.values.tolist(),
        top_errors.indices.tolist()
    ):
        true_class, predicted_class = divmod(idx, n)

        mistake = {
            "actual": CIFAR10_CLASSES[true_class],
            "predicted": CIFAR10_CLASSES[predicted_class],
            "count": count,
        }

        mistakes.append(mistake)

        print(
            f"{mistake['actual']} predicted as "
            f"{mistake['predicted']}: {count}"
        )

    output = {
        "model": args.model,
        "split": args.split,
        "overall_accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class_metrics": per_class,
        "most_common_mistakes": mistakes,
        "confusion_matrix": confusion.tolist(),
    }

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{args.model}_{args.split}"

    json_path = results_dir / f"{prefix}_per_class.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # Generate confusion matrix visualization

    fig, ax = plt.subplots(figsize=(11, 9))

    matrix = ax.imshow(
        confusion.numpy(),
        cmap="Blues"
    )

    fig.colorbar(matrix, ax=ax)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        CIFAR10_CLASSES,
        rotation=45,
        ha="right"
    )
    ax.set_yticklabels(CIFAR10_CLASSES)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(
        f"Confusion Matrix - {args.model} ({args.split})"
    )

    threshold = confusion.max().item() / 2

    for i in range(n):
        for j in range(n):
            value = confusion[i, j].item()

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black"
            )

    plt.tight_layout()

    image_path = results_dir / f"{prefix}_confusion_matrix.png"

    plt.savefig(image_path, dpi=150)
    plt.close()

    print(f"\nMetrics saved to: {json_path}")
    print(f"Confusion matrix saved to: {image_path}")


if __name__ == "__main__":
    main()
