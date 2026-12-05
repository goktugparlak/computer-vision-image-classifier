import argparse
from pathlib import Path

import torch
import torch.nn as nn

from models.cnn import CustomCNN
from models.transfer_model import create_resnet18
from utils.data import get_dataloaders
from utils.training import train_one_epoch, evaluate, save_metrics


def build_model(model_name: str):
    if model_name == "custom":
        return CustomCNN(num_classes=10)

    if model_name == "resnet":
        return create_resnet18(num_classes=10, freeze_backbone=True)

    raise ValueError("Unknown model name")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["custom", "resnet"],
        required=True,
        help="Which model to train",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        model_name=args.model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = build_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()

    if args.model == "resnet":
        optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = -1.0
    history = []

    checkpoint_path = Path("saved_models") / f"{args.model}_best.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f} | "
            f"train acc={train_acc:.2%} | "
            f"val loss={val_loss:.4f} | "
            f"val acc={val_acc:.2%}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model -> {checkpoint_path}")
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device)
    )

    test_loss, test_acc = evaluate(
        model, test_loader, criterion, device
    )

    print(f"Test accuracy of best model: {test_acc:.2%}")    

    metrics = {
        "model": args.model,
        "best_val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "epochs": args.epochs,
        "history": history,
    }

    metrics_path = Path("results") / f"{args.model}_metrics.json"
    save_metrics(metrics, str(metrics_path))

    print(f"Training complete.")
    print(f"Best validation accuracy: {best_val_acc:.2%}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
