from pathlib import Path

import torch
from torchvision import transforms

from models.cnn import CustomCNN
from models.transfer_model import create_resnet18
from utils.constants import CIFAR10_CLASSES
from utils.data import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_inference_transform(model_name: str):
    if model_name == "custom":
        return transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    if model_name == "resnet":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    raise ValueError("model_name must be 'custom' or 'resnet'")


def load_model(model_name: str, device=None):
    device = device or get_device()

    if model_name == "custom":
        model = CustomCNN(num_classes=10)
    elif model_name == "resnet":
        # weights=None is not used by helper, so create and replace final layer,
        # then load our trained state dict.
        model = create_resnet18(num_classes=10, freeze_backbone=True)
    else:
        raise ValueError("model_name must be 'custom' or 'resnet'")

    checkpoint = Path("saved_models") / f"{model_name}_best.pth"

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. "
            f"Train the model first with: python train.py --model {model_name}"
        )

    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model


@torch.no_grad()
def predict_image(image, model, model_name: str, device=None, top_k: int = 3):
    device = device or get_device()
    transform = get_inference_transform(model_name)

    image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities, k=min(top_k, len(CIFAR10_CLASSES)), dim=1
    )

    results = []

    for probability, index in zip(
        top_probabilities[0].tolist(),
        top_indices[0].tolist(),
    ):
        results.append({
            "class": CIFAR10_CLASSES[index],
            "confidence": float(probability),
        })

    return results

def main():
    import argparse
    from PIL import Image

    parser = argparse.ArgumentParser(
        description="Run image classification using a trained model."
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image to classify",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["custom", "resnet"],
        default="custom",
        help="Model to use for prediction",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of predictions to display",
    )

    args = parser.parse_args()

    device = get_device()

    print(f"Using device: {device}")

    model = load_model(args.model, device)

    image = Image.open(args.image)

    predictions = predict_image(
        image=image,
        model=model,
        model_name=args.model,
        device=device,
        top_k=args.top_k,
    )

    print("\nPredictions:")

    for i, prediction in enumerate(predictions, start=1):
        class_name = prediction["class"]
        confidence = prediction["confidence"]

        print(
            f"{i}. {class_name}: {confidence * 100:.2f}%"
        )


if __name__ == "__main__":
    main()