
import json
from pathlib import Path


def read_metrics(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    custom_path = Path("results/custom_metrics.json")
    resnet_path = Path("results/resnet_metrics.json")

    missing = [
        str(p) for p in [custom_path, resnet_path]
        if not p.exists()
    ]

    if missing:
        print("Missing metrics files:")
        for path in missing:
            print(f"  - {path}")
        print("Train both models first.")
        return

    custom = read_metrics(custom_path)
    resnet = read_metrics(resnet_path)

    print("\nModel comparison")
    print("-" * 65)

    print(
        f"{'Model':<20}"
        f"{'Best val accuracy':>22}"
        f"{'Test accuracy':>20}"
    )

    print("-" * 65)

    print(
        f"{'Custom CNN':<20}"
        f"{custom['best_val_accuracy']:>21.2%}"
        f"{custom['test_accuracy']:>19.2%}"
    )

    print(
        f"{'ResNet18':<20}"
        f"{resnet['best_val_accuracy']:>21.2%}"
        f"{resnet['test_accuracy']:>19.2%}"
    )

    print("-" * 65)


if __name__ == "__main__":
    main()

