"""Run MNIST architecture and hyperparameter experiments for Day 1 challenge."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_PATH = ROOT / "experiment_results.json"
BEST_MODEL_PATH = ROOT / "best_mnist_model.pth"

BASELINE_HIDDEN = [128, 64]
BASELINE_LR = 0.001
BASELINE_EPOCHS = 3
BATCH_SIZE = 64


@dataclass
class ExperimentResult:
    experiment_type: str
    name: str
    hidden_layers: list[int]
    learning_rate: float
    epochs: int
    train_seconds: float
    test_accuracy: float
    notes: str = ""


class FlexibleDigitClassifier(nn.Module):
    """Fully connected MNIST classifier with configurable hidden layer sizes."""

    def __init__(self, hidden_layers: list[int]):
        super().__init__()
        if not hidden_layers:
            raise ValueError("At least one hidden layer is required")

        layers: list[nn.Module] = []
        input_size = 784
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(input_size, hidden_size))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 10))
        self.layers = nn.ModuleList(layers)
        self.hidden_count = len(hidden_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 784)
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < self.hidden_count:
                x = F.relu(x)
        return x


def load_data() -> tuple[DataLoader, DataLoader, datasets.MNIST]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_dataset = datasets.MNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    return train_loader, test_loader, test_dataset


def evaluate(model: nn.Module, test_loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            predicted = output.argmax(dim=1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return 100.0 * correct / total


def train_and_evaluate(
    hidden_layers: list[int],
    learning_rate: float,
    epochs: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> tuple[float, float]:
    model = FlexibleDigitClassifier(hidden_layers)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    elapsed = time.perf_counter() - start
    accuracy = evaluate(model, test_loader)
    return elapsed, accuracy


def run_architecture_experiments(
    train_loader: DataLoader, test_loader: DataLoader
) -> list[ExperimentResult]:
    configs: list[tuple[str, list[int], str]] = [
        ("baseline_128_64", [128, 64], "Lab default: two hidden layers"),
        ("single_layer_128", [128], "Removed one hidden layer"),
        ("three_layers_128_64_32", [128, 64, 32], "Added a third hidden layer"),
        ("wider_256_128", [256, 128], "Increased neurons to 256 and 128"),
        ("narrow_64_32", [64, 32], "Reduced neurons to 64 and 32"),
        ("single_layer_256", [256], "Single wide hidden layer with 256 neurons"),
        ("single_layer_32", [32], "Single narrow hidden layer with 32 neurons"),
    ]

    results: list[ExperimentResult] = []
    for name, hidden_layers, notes in configs:
        elapsed, accuracy = train_and_evaluate(
            hidden_layers, BASELINE_LR, BASELINE_EPOCHS, train_loader, test_loader
        )
        results.append(
            ExperimentResult(
                experiment_type="architecture",
                name=name,
                hidden_layers=hidden_layers,
                learning_rate=BASELINE_LR,
                epochs=BASELINE_EPOCHS,
                train_seconds=round(elapsed, 2),
                test_accuracy=round(accuracy, 2),
                notes=notes,
            )
        )
        print(f"[arch] {name}: {accuracy:.2f}% in {elapsed:.1f}s")
    return results


def run_hyperparameter_experiments(
    train_loader: DataLoader, test_loader: DataLoader
) -> list[ExperimentResult]:
    results: list[ExperimentResult] = []

    for learning_rate in [0.01, 0.001, 0.0001]:
        elapsed, accuracy = train_and_evaluate(
            BASELINE_HIDDEN,
            learning_rate,
            BASELINE_EPOCHS,
            train_loader,
            test_loader,
        )
        results.append(
            ExperimentResult(
                experiment_type="learning_rate",
                name=f"lr_{learning_rate}",
                hidden_layers=BASELINE_HIDDEN,
                learning_rate=learning_rate,
                epochs=BASELINE_EPOCHS,
                train_seconds=round(elapsed, 2),
                test_accuracy=round(accuracy, 2),
                notes=f"Learning rate {learning_rate} with {BASELINE_EPOCHS} epochs",
            )
        )
        print(f"[lr] {learning_rate}: {accuracy:.2f}% in {elapsed:.1f}s")

    for epochs in [1, 3, 5, 10]:
        elapsed, accuracy = train_and_evaluate(
            BASELINE_HIDDEN,
            BASELINE_LR,
            epochs,
            train_loader,
            test_loader,
        )
        results.append(
            ExperimentResult(
                experiment_type="epochs",
                name=f"epochs_{epochs}",
                hidden_layers=BASELINE_HIDDEN,
                learning_rate=BASELINE_LR,
                epochs=epochs,
                train_seconds=round(elapsed, 2),
                test_accuracy=round(accuracy, 2),
                notes=f"{epochs} training epochs at lr {BASELINE_LR}",
            )
        )
        print(f"[epochs] {epochs}: {accuracy:.2f}% in {elapsed:.1f}s")

    return results


def train_best_model(
    best: ExperimentResult,
    train_loader: DataLoader,
) -> FlexibleDigitClassifier:
    model = FlexibleDigitClassifier(best.hidden_layers)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=best.learning_rate)

    model.train()
    for _ in range(best.epochs):
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    return model


def run_bonus_analysis(
    model: nn.Module, test_dataset: datasets.MNIST
) -> dict:
    model.eval()
    sample_indices = [0, 17, 42, 99, 123]
    samples = []

    for index in sample_indices:
        image, true_label = test_dataset[index]
        with torch.no_grad():
            output = model(image.unsqueeze(0))
            probabilities = F.softmax(output[0], dim=0)

        predicted = int(probabilities.argmax().item())
        confidence = float(probabilities[predicted].item())
        digit_probs = {str(d): round(float(probabilities[d].item()), 4) for d in range(10)}

        samples.append(
            {
                "index": index,
                "true_label": int(true_label),
                "predicted": predicted,
                "confidence": round(confidence, 4),
                "correct": predicted == int(true_label),
                "probabilities": digit_probs,
            }
        )

    wrong_confident = None
    max_wrong_confidence = 0.0
    for index in range(len(test_dataset)):
        image, true_label = test_dataset[index]
        with torch.no_grad():
            output = model(image.unsqueeze(0))
            probabilities = F.softmax(output[0], dim=0)
        predicted = int(probabilities.argmax().item())
        confidence = float(probabilities[predicted].item())
        if predicted != int(true_label) and confidence > max_wrong_confidence:
            max_wrong_confidence = confidence
            wrong_confident = {
                "index": index,
                "true_label": int(true_label),
                "predicted": predicted,
                "confidence": round(confidence, 4),
            }

    avg_confidence_by_digit: dict[str, float] = {}
    for digit in range(10):
        digit_confidences = [
            sample["confidence"]
            for sample in samples
            if sample["true_label"] == digit
        ]
        if digit_confidences:
            avg_confidence_by_digit[str(digit)] = round(
                sum(digit_confidences) / len(digit_confidences), 4
            )

    return {
        "sample_predictions": samples,
        "high_confidence_mistake": wrong_confident,
        "sample_confidence_by_true_digit": avg_confidence_by_digit,
    }


def main() -> None:
    torch.manual_seed(42)
    train_loader, test_loader, test_dataset = load_data()

    architecture_results = run_architecture_experiments(train_loader, test_loader)
    hyperparameter_results = run_hyperparameter_experiments(train_loader, test_loader)
    all_results = architecture_results + hyperparameter_results

    best = max(all_results, key=lambda result: result.test_accuracy)
    fastest = min(all_results, key=lambda result: result.train_seconds)

    best_model = train_best_model(best, train_loader)
    torch.save(best_model.state_dict(), BEST_MODEL_PATH)

    bonus = run_bonus_analysis(best_model, test_dataset)

    payload = {
        "architecture_results": [asdict(r) for r in architecture_results],
        "hyperparameter_results": [asdict(r) for r in hyperparameter_results],
        "best_configuration": asdict(best),
        "fastest_configuration": asdict(fastest),
        "bonus_analysis": bonus,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nBest: {best.name} -> {best.test_accuracy}%")
    print(f"Fastest: {fastest.name} -> {fastest.train_seconds}s")
    print(f"Saved results to {RESULTS_PATH}")
    print(f"Saved best model to {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
