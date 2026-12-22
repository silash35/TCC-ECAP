import numpy as np

from .contants import PhysicalConstants as C
from .mesh import mesh
from .model import PSA_Model


def precompute_cp(y_full: np.ndarray, psa: PSA_Model):
    T = y_full.shape[0]
    cp1_full = np.empty((T, mesh.N))
    cp2_full = np.empty((T, mesh.N))
    cp3_full = np.empty((T, mesh.N))

    for i in range(T):
        s = mesh.unpack(y_full[i])
        cp1_full[i] = psa.solve_cp(
            s["c1"], s["q1"], s["Tp"], C.qmax1, C.b01, C.dH1, C.km1
        )
        cp2_full[i] = psa.solve_cp(
            s["c2"], s["q2"], s["Tp"], C.qmax2, C.b02, C.dH2, C.km2
        )
        cp3_full[i] = psa.solve_cp(
            s["c3"], s["q3"], s["Tp"], C.qmax3, C.b03, C.dH3, C.km3
        )

    return cp1_full, cp2_full, cp3_full


def build_ode_targets(
    y_full: np.ndarray, u_array_full: np.ndarray, psa: PSA_Model
) -> dict[str, np.ndarray]:
    """
    Pré-calcula cp1/cp2/cp3 e já alinha (junto com u) no instante-alvo,
    seguindo a MESMA indexação usada para montar Y_train = y_full[2:].

    Retorna arrays numpy prontos para virar tensores (ainda sem cast/torch).
    """
    cp1_full, cp2_full, cp3_full = precompute_cp(y_full, psa)
    return {
        "CP1": cp1_full[2:],
        "CP2": cp2_full[2:],
        "CP3": cp3_full[2:],
        "U_target": u_array_full[2:],
    }
