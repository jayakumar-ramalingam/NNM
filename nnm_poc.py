"""Basic dependency-free neural network model POC.

This module trains a tiny MLP on XOR to demonstrate a complete learning loop:
initialization, forward pass, loss calculation, backpropagation, and inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable


Sample = tuple[tuple[float, float], float]

XOR_DATA: tuple[Sample, ...] = (
    ((0.0, 0.0), 0.0),
    ((0.0, 1.0), 1.0),
    ((1.0, 0.0), 1.0),
    ((1.0, 1.0), 0.0),
)


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def binary_cross_entropy(prediction: float, target: float) -> float:
    epsilon = 1e-9
    prediction = min(max(prediction, epsilon), 1.0 - epsilon)
    return -(target * math.log(prediction) + (1.0 - target) * math.log(1.0 - prediction))


@dataclass
class TrainingStats:
    epochs: int
    final_loss: float


class TinyNNM:
    """A small 2-2-1 neural network for binary classification."""

    def __init__(self, hidden_size: int = 2, seed: int = 7) -> None:
        rng = random.Random(seed)
        self.hidden_weights = [
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
            for _ in range(hidden_size)
        ]
        self.hidden_biases = [rng.uniform(-1.0, 1.0) for _ in range(hidden_size)]
        self.output_weights = [rng.uniform(-1.0, 1.0) for _ in range(hidden_size)]
        self.output_bias = rng.uniform(-1.0, 1.0)

    def forward(self, inputs: tuple[float, float]) -> tuple[list[float], float]:
        hidden = [
            sigmoid(
                neuron_weights[0] * inputs[0]
                + neuron_weights[1] * inputs[1]
                + neuron_bias
            )
            for neuron_weights, neuron_bias in zip(self.hidden_weights, self.hidden_biases)
        ]
        output_raw = sum(
            hidden_value * weight
            for hidden_value, weight in zip(hidden, self.output_weights)
        ) + self.output_bias
        return hidden, sigmoid(output_raw)

    def predict(self, inputs: tuple[float, float]) -> float:
        _, output = self.forward(inputs)
        return output

    def train(
        self,
        samples: Iterable[Sample] = XOR_DATA,
        epochs: int = 10_000,
        learning_rate: float = 0.7,
        log_every: int | None = None,
    ) -> TrainingStats:
        samples = tuple(samples)
        final_loss = 0.0

        for epoch in range(1, epochs + 1):
            total_loss = 0.0

            for inputs, target in samples:
                hidden, output = self.forward(inputs)
                total_loss += binary_cross_entropy(output, target)

                output_delta = output - target

                for index, hidden_value in enumerate(hidden):
                    self.output_weights[index] -= learning_rate * output_delta * hidden_value
                self.output_bias -= learning_rate * output_delta

                for index, hidden_value in enumerate(hidden):
                    hidden_delta = (
                        output_delta
                        * self.output_weights[index]
                        * hidden_value
                        * (1.0 - hidden_value)
                    )
                    self.hidden_weights[index][0] -= learning_rate * hidden_delta * inputs[0]
                    self.hidden_weights[index][1] -= learning_rate * hidden_delta * inputs[1]
                    self.hidden_biases[index] -= learning_rate * hidden_delta

            final_loss = total_loss / len(samples)
            if log_every and epoch % log_every == 0:
                print(f"epoch={epoch:05d} loss={final_loss:.6f}")

        return TrainingStats(epochs=epochs, final_loss=final_loss)


def main() -> None:
    model = TinyNNM()
    stats = model.train(log_every=2_000)

    print(f"trained epochs={stats.epochs} final_loss={stats.final_loss:.6f}")
    for inputs, _ in XOR_DATA:
        probability = model.predict(inputs)
        predicted_class = int(probability >= 0.5)
        print(
            f"{int(inputs[0])} xor {int(inputs[1])} -> {predicted_class} "
            f"(p={probability:.4f})"
        )


if __name__ == "__main__":
    main()

