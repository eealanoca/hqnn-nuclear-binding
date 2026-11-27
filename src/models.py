"""
Models for nuclear binding energy residual learning:
1. ClassicalMLP: Compact feed-forward neural network in PyTorch.
2. HybridQNN: Hybrid Quantum-Classical Neural Network using PennyLane + PyTorch.
"""

from __future__ import annotations

import pennylane as qml
import torch
import torch.nn as nn


class ClassicalMLP(nn.Module):
    """Compact classical MLP baseline for residual binding energy prediction."""

    def __init__(self, in_features: int = 7, hidden_dims: tuple[int, ...] = (32, 16)) -> None:
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.SiLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def create_quantum_layer(
    n_qubits: int = 4,
    n_layers: int = 3,
    ansatz: str = "strongly_entangling",
) -> qml.qnn.TorchLayer:
    """Create a batched PennyLane TorchLayer PQC on default.qubit (CPU)."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qnode(inputs: torch.Tensor, weights: torch.Tensor):
        # Angle embedding maps bounded classical features [-pi, pi] to qubit rotations
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        if ansatz == "strongly_entangling":
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        elif ansatz == "basic_entangler":
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RY)
        else:
            raise ValueError(f"Unknown ansatz: {ansatz}")
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    if ansatz == "strongly_entangling":
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    else:
        weight_shapes = {"weights": (n_layers, n_qubits)}

    return qml.qnn.TorchLayer(qnode, weight_shapes)


class HybridQNN(nn.Module):
    """Hybrid Quantum-Classical Neural Network (HQNN) for nuclear mass residuals.

    Architecture:
        x (in_features) -> Classical Encoder (Linear -> SiLU -> Linear -> pi * tanh)
        -> PQC (AngleEmbedding + Variational Ansatz -> <Z_i>)
        -> Classical Readout (Linear -> scalar residual dB)
    """

    def __init__(
        self,
        in_features: int = 7,
        enc_hidden: int = 16,
        n_qubits: int = 4,
        n_layers: int = 3,
        ansatz: str = "strongly_entangling",
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, enc_hidden),
            nn.SiLU(),
            nn.Linear(enc_hidden, n_qubits),
        )
        self.q_layer = create_quantum_layer(
            n_qubits=n_qubits,
            n_layers=n_layers,
            ansatz=ansatz,
        )
        self.head = nn.Linear(n_qubits, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * torch.tanh(self.encoder(x))
        q_out = self.q_layer(angles)
        return self.head(q_out).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
