"""Exact Fourier representation of the four-angle circuit and a classical control."""

from itertools import product

import pennylane as qml
import torch
from torch import nn

from models import HybridQNN


N_QUBITS = 4
ORDERS = torch.tensor([sum(j != 0 for j in term) for term in product(range(3), repeat=N_QUBITS)])


def fourier_basis(angles: torch.Tensor) -> torch.Tensor:
    """Return the orthonormal tensor products of (1, sqrt(2) sin, sqrt(2) cos)."""
    root_two = 2**0.5
    factors = torch.stack((torch.ones_like(angles), root_two * angles.sin(), root_two * angles.cos()), dim=-1)
    a, b, c, d = factors.unbind(dim=-2)
    ab = (a[:, :, None] * b[:, None, :]).flatten(start_dim=1)
    cd = (c[:, :, None] * d[:, None, :]).flatten(start_dim=1)
    return (ab[:, :, None] * cd[:, None, :]).flatten(start_dim=1)


def cnot_permutation(distance: int) -> torch.Tensor:
    """Return the output reindexing of the ordered CNOT ring in one layer."""
    indices = torch.arange(2**N_QUBITS)
    for control in range(N_QUBITS):
        target = (control + distance) % N_QUBITS
        control_bit = (indices >> (N_QUBITS - 1 - control)) & 1
        indices = indices ^ (control_bit << (N_QUBITS - 1 - target))
    return indices.argsort()


class SpectralHQNN(HybridQNN):
    """Evaluate the original HQNN through exact collocation, including during training."""

    def __init__(self) -> None:
        super().__init__()
        points = (0.0, -2 * torch.pi / 3, 2 * torch.pi / 3)
        grid = torch.tensor(list(product(points, repeat=N_QUBITS)), dtype=torch.float64)
        # This three-point grid is a discrete orthonormal quadrature for the basis.
        self.register_buffer("collocation", fourier_basis(grid).T / len(grid), persistent=False)
        bits = (torch.arange(2**N_QUBITS)[:, None] >> torch.arange(N_QUBITS - 1, -1, -1)) & 1
        half_angles = grid[:, None, :] / 2
        encoded_states = torch.where(bits.bool(), half_angles.sin(), half_angles.cos()).prod(dim=-1)
        self.register_buffer("encoded_states", encoded_states, persistent=False)
        self.register_buffer("pauli_z", 1 - 2 * bits, persistent=False)
        self.register_buffer(
            "cnot_permutations",
            torch.stack([cnot_permutation(distance) for distance in (1, 2, 3)]),
            persistent=False,
        )

    def coefficients(self) -> torch.Tensor:
        # Compose the input-independent unitary once and apply it to all grid states.
        weight = self.q_layer.weights
        angles = qml.Rot.compute_matrix(*weight.unbind(dim=-1))
        unitary = torch.eye(2**N_QUBITS, dtype=angles.dtype, device=angles.device)
        for layer, perm in zip(angles, self.cnot_permutations):
            local_rotation = torch.kron(torch.kron(layer[0], layer[1]), torch.kron(layer[2], layer[3]))
            unitary = (local_rotation @ unitary).index_select(0, perm)
        states = self.encoded_states.to(unitary) @ unitary.T
        probabilities = states.real.square() + states.imag.square()
        moments = probabilities @ self.pauli_z.to(probabilities)
        grid_values = self.head(moments).squeeze(-1)
        return self.collocation.to(weight) @ grid_values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * torch.tanh(self.encoder(x))
        return fourier_basis(angles) @ self.coefficients()

    def components(self, x: torch.Tensor) -> torch.Tensor:
        """Return five columns, grouped by the number of active circuit angles."""
        angles = torch.pi * torch.tanh(self.encoder(x))
        terms = fourier_basis(angles) * self.coefficients()
        order_mask = ORDERS[:, None] == torch.arange(N_QUBITS + 1)
        return terms @ order_mask.to(terms)


class FreeFourier(nn.Module):
    """Train the angle encoder and linear coefficients on a specified Fourier basis."""

    def __init__(self, basis: str = "full") -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, N_QUBITS))
        indices = None
        if basis == "additive":
            indices = torch.where(ORDERS <= 1)[0]
        elif basis == "even":
            # Under simultaneous angle reversal only the sine factors change sign.
            indices = torch.tensor([
                i for i, term in enumerate(product(range(3), repeat=N_QUBITS))
                if term.count(1) % 2 == 0
            ])
        elif basis != "full":
            raise ValueError(f"Unknown Fourier basis: {basis}")
        self.register_buffer("basis_indices", indices, persistent=False)
        n_terms = 3**N_QUBITS if indices is None else len(indices)
        self.readout = nn.Linear(n_terms, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = torch.pi * torch.tanh(self.encoder(x))
        features = fourier_basis(angles)
        if self.basis_indices is not None:
            features = features.index_select(1, self.basis_indices)
        return self.readout(features).squeeze(-1)
