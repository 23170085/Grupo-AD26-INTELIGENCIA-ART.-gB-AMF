# -*- coding: utf-8 -*-
"""Autoencoder convolucional para reconstruir imágenes MNIST."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"


class ConvAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=7),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=7),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 16, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                16, 1, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images))


def create_data_loaders(
    data_dir: Path, batch_size: int, device: torch.device
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    return (
        DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=device.type == "cuda",
        ),
        DataLoader(
            test_dataset,
            batch_size=10,
            shuffle=False,
            pin_memory=device.type == "cuda",
        ),
    )


def train(
    model: ConvAutoencoder,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> None:
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            reconstructed = model(images)
            loss = criterion(reconstructed, images)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)

        epoch_loss = total_loss / len(train_loader.dataset)
        print(f"Epoca [{epoch + 1}/{epochs}], perdida MSE: {epoch_loss:.4f}")


def save_reconstructions(
    model: ConvAutoencoder,
    test_loader: DataLoader,
    device: torch.device,
    output_path: Path,
    show_plot: bool,
) -> None:
    model.eval()
    images, _ = next(iter(test_loader))
    count = min(10, len(images))
    with torch.inference_mode():
        reconstructed = model(
            images[:count].to(device, non_blocking=device.type == "cuda")
        ).cpu()

    figure, axes = plt.subplots(2, count, figsize=(1.5 * count, 3.5))
    if count == 1:
        axes = axes.reshape(2, 1)

    for index in range(count):
        axes[0, index].imshow(images[index].squeeze(), cmap="gray")
        axes[0, index].axis("off")
        axes[1, index].imshow(reconstructed[index].squeeze(), cmap="gray")
        axes[1, index].axis("off")

    axes[0, 0].set_title("Originales", loc="left")
    axes[1, 0].set_title("Reconstruidas", loc="left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    if show_plot:
        plt.show()
    else:
        plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena un autoencoder convolucional con MNIST."
    )
    parser.add_argument("--epochs", type=int, default=5, help="Épocas de entrenamiento.")
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Tamaño del lote de entrenamiento."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Tasa de aprendizaje."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directorio de datos MNIST (por defecto, ./data junto al script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Directorio donde guardar el modelo y la imagen.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Guarda la imagen sin abrir una ventana.",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs debe ser mayor que cero.")
    if args.batch_size < 1:
        parser.error("--batch-size debe ser mayor que cero.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate debe ser mayor que cero.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    train_loader, test_loader = create_data_loaders(
        args.data_dir, args.batch_size, device
    )
    model = ConvAutoencoder().to(device)
    print("Iniciando entrenamiento del autoencoder convolucional...")
    train(model, train_loader, device, args.epochs, args.learning_rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "autoencoder_mnist.pth"
    image_path = args.output_dir / "reconstrucciones_mnist.png"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Modelo guardado en: {checkpoint_path}")

    save_reconstructions(
        model, test_loader, device, image_path, show_plot=not args.no_show
    )
    print(f"Imagen guardada en: {image_path}")


if __name__ == "__main__":
    main()
