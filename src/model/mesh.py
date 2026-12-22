from typing import cast, overload

import numpy as np
import torch

from .contants import PhysicalConstants as C
from .types import Array, State, StateNames, StateTensor, Tensor


class Mesh:
    """
    Representa a discretização espacial da coluna e a organização do vetor de estados.
    Útil para calcular derivadas espaciais.

    Também fornece utilitários para converter entre:
    - y: vetor 1D usado pelo solver ODE;
    - s: dicionário com cada variável do modelo separada (com os contornos).
    """

    def __init__(self, N: int):
        self.N = N
        self.NI = N - 2

        self.z = np.linspace(0.0, C.L, N)
        self.dz = float(self.z[1] - self.z[0])

        self.slices: dict[StateNames, slice] = {}
        idx = 0

        sizes: list[tuple[StateNames, int]] = [
            ("c1", self.NI),
            ("c2", self.NI),
            ("c3", self.NI),
            ("Tg", self.NI),
            ("q1", self.N),
            ("q2", self.N),
            ("q3", self.N),
            ("Tp", self.N),
            ("Tw", self.N),
        ]

        for name, size in sizes:
            self.slices[name] = slice(idx, idx + size)
            idx += size

        self.NTOT = idx

        # Constantes para reconstruir os contornos
        self.K_c = self.dz * C.uinlet / (C.Dax * C.eps_bed)
        self.K_Tg = self.dz * C.uinlet * C.Cgt0 * C.Cpmix / C.lam

    @overload
    def _reconstruct(self, interior: Tensor, K: float, inlet: float) -> Tensor: ...

    @overload
    def _reconstruct(self, interior: Array, K: float, inlet: float) -> Array: ...

    def _reconstruct(
        self, interior: Tensor | Array, K: float, inlet: float
    ) -> Tensor | Array:
        """
        Reconstrói o vetor incluindo os nós de contorno impondo:
        - z = 0: condição de Danckwerts;
        - z = L: condição de Neumann homogênea (gradiente espacial nulo).
        """
        if isinstance(interior, Tensor):
            first = (interior[:, :1] + K * inlet) / (1 + K)
            last = interior[:, -1:]
            return torch.cat([first, interior, last], dim=1)

        if isinstance(interior, Array):
            first = (interior[:1] + K * inlet) / (1 + K)
            last = interior[-1:]
            return np.concatenate([first, interior, last])

        raise TypeError(
            f"Expected interior to be Tensor or np.ndarray, got {type(interior)}."
        )

    @overload
    def unpack(self, y: Tensor) -> StateTensor: ...

    @overload
    def unpack(self, y: Array) -> State: ...

    def unpack(self, y: Array | Tensor) -> State | StateTensor:
        if isinstance(y, Tensor):
            s = cast(StateTensor, {name: y[:, sl] for name, sl in self.slices.items()})
            s["c1"] = self._reconstruct(s["c1"], self.K_c, C.c10)
            s["c2"] = self._reconstruct(s["c2"], self.K_c, C.c20)
            s["c3"] = self._reconstruct(s["c3"], self.K_c, C.c30)
            s["Tg"] = self._reconstruct(s["Tg"], self.K_Tg, C.Tinlet)
            return s

        if isinstance(y, Array):
            if y.shape[0] != self.NTOT:
                raise ValueError(
                    f"Expected y to have shape ({self.NTOT},), got {y.shape}."
                )

            s = cast(State, {name: y[sl] for name, sl in self.slices.items()})
            s["c1"] = self._reconstruct(s["c1"], self.K_c, C.c10)
            s["c2"] = self._reconstruct(s["c2"], self.K_c, C.c20)
            s["c3"] = self._reconstruct(s["c3"], self.K_c, C.c30)
            s["Tg"] = self._reconstruct(s["Tg"], self.K_Tg, C.Tinlet)
            return s

        raise TypeError(f"Expected y to be Tensor or np.ndarray, got {type(y)}.")

    @overload
    def pack(self, s: StateTensor) -> Tensor: ...

    @overload
    def pack(self, s: State) -> Array: ...

    def pack(self, s: State | StateTensor) -> Array | Tensor:
        first = next(iter(s.values()))

        if isinstance(first, Tensor):
            s = cast(StateTensor, s)
            return torch.cat([s[name] for name in self.slices], dim=1)

        if isinstance(first, np.ndarray):
            y = np.empty(self.NTOT)

            for name, sl in self.slices.items():
                y[sl] = s[name]

            return y

        raise TypeError(f"Expected State or StateTensor, got {type(s)}.")

    @overload
    def ddz(self, x: Tensor) -> Tensor: ...

    @overload
    def ddz(self, x: Array) -> Array: ...

    def ddz(self, x: Tensor | Array) -> Tensor | Array:
        """Primeira derivada (upwind)."""
        if isinstance(x, torch.Tensor):
            return (x[:, 1:-1] - x[:, :-2]) / self.dz
        return (x[1:-1] - x[:-2]) / self.dz

    @overload
    def d2dz2(self, x: Tensor) -> Tensor: ...

    @overload
    def d2dz2(self, x: Array) -> Array: ...

    def d2dz2(self, x: Tensor | Array) -> Tensor | Array:
        """Segunda derivada (diferenças centrais)."""
        if isinstance(x, torch.Tensor):
            return (x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]) / self.dz**2
        return (x[2:] - 2 * x[1:-1] + x[:-2]) / self.dz**2


mesh = Mesh(25)
