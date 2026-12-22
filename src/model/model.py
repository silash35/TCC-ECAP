from types import ModuleType
from typing import cast

import numpy as np
import torch

from .contants import PhysicalConstants as C
from .mesh import mesh
from .types import Array, Input, Tensor


def qm_expr(cp, T, qmax, b0, dH, lib: ModuleType = np):
    """Isoterma de Langmuir e sua derivada"""
    p = cp * C.Rgas * T * 1e-5
    b = b0 * lib.exp(-dH / C.Rgas / T)
    bp = b * p
    return qmax * bp / (1.0 + bp)


def qm_expr_and_deriv(cp, T, qmax, b0, dH, lib: ModuleType = np):
    p = cp * C.Rgas * T * 1e-5
    b = b0 * lib.exp(-dH / C.Rgas / T)
    bp = b * p
    qm = qmax * bp / (1.0 + bp)
    dqm_dcp = qmax * b / (1.0 + bp) ** 2 * C.Rgas * T * 1e-5
    return qm, dqm_dcp


class PSA_Model:
    cp_solver_tol = 1e-10
    cp_solver_n_iter = 40

    eps_T = 1.0
    eps_c = 1e-8

    def __init__(self, u: Input):
        self.K_c = mesh.dz * C.uinlet / (C.Dax * C.eps_bed)
        self.K_Tg = mesh.dz * C.uinlet * C.Cgt0 * C.Cpmix / C.lam
        self.u = u

    def solve_cp(self, c, q, Tp, qmax, b0, dH, km, lib: ModuleType = np):
        cp = lib.clip(c.copy(), 1e-12, None)  # chute inicial: cp ~ c
        for _ in range(self.cp_solver_n_iter):
            qm, dqm_dcp = qm_expr_and_deriv(cp, Tp, qmax, b0, dH, lib)
            f = C.kf_ext * (c - cp) - C.rhob * km * (qm - q)
            fp = -C.kf_ext - C.rhob * km * dqm_dcp
            step = f / fp
            cp_new = lib.clip(cp - step, 1e-12, None)
            if lib.max(lib.abs(cp_new - cp)) < self.cp_solver_tol:
                cp = cp_new
                break
            cp = cp_new
        return cp

    def get_u_array(self, t: Array):
        return cast(Array, np.array(self.u.Text(t)).reshape(1, -1))

    def rhs(self, t, y: Array):
        s = mesh.unpack(y)

        c1, c2, c3 = s["c1"], s["c2"], s["c3"]
        Tg = s["Tg"]
        q1, q2, q3 = s["q1"], s["q2"], s["q3"]
        Tp, Tw = s["Tp"], s["Tw"]

        cp1 = self.solve_cp(c1, q1, Tp, C.qmax1, C.b01, C.dH1, C.km1)
        cp2 = self.solve_cp(c2, q2, Tp, C.qmax2, C.b02, C.dH2, C.km2)
        cp3 = self.solve_cp(c3, q3, Tp, C.qmax3, C.b03, C.dH3, C.km3)

        dq1 = C.km1 * (qm_expr(cp1, Tp, C.qmax1, C.b01, C.dH1) - q1)
        dq2 = C.km2 * (qm_expr(cp2, Tp, C.qmax2, C.b02, C.dH2) - q2)
        dq3 = C.km3 * (qm_expr(cp3, Tp, C.qmax3, C.b03, C.dH3) - q3)

        # --- EDPs de concentracao (apenas nos pontos interiores 1..N-2) ---
        def dc_interior(c, cp):
            dc_z = mesh.ddz(c)
            dc_zz = mesh.d2dz2(c)
            return (
                C.Dax * dc_zz
                - C.uinlet * dc_z / C.eps_bed
                - ((1 - C.eps_bed) / C.eps_bed) * C.alfaM * C.kf * (c[1:-1] - cp[1:-1])
            )

        dc1 = dc_interior(c1, cp1)
        dc2 = dc_interior(c2, cp2)
        dc3 = dc_interior(c3, cp3)

        # --- EDP de temperatura do gas (pontos interiores) ---
        ct = c1 + c2 + c3
        dTg_z = mesh.ddz(Tg)
        dTg_zz = mesh.d2dz2(Tg)
        dct_dt = dc1 + dc2 + dc3
        num = (
            -C.uinlet * ct[1:-1] * C.Cpmix * dTg_z
            + C.lam * dTg_zz
            + C.eps_bed * C.Rgas * Tg[1:-1] * dct_dt
            - (1 - C.eps_bed) * C.alfaM * C.hf * (Tg[1:-1] - Tp[1:-1])
            - 4 * C.hw / C.Dw * (Tg[1:-1] - Tw[1:-1])
        )
        dTg = num / (C.eps_bed * ct[1:-1] * C.Cvmix)

        # --- EDOs locais de Tp e Tw (todo o dominio, sem acoplamento espacial) ---
        dTp = (
            C.rhob * ((-C.dH1) * dq1 + (-C.dH2) * dq2 + (-C.dH3) * dq3)
            + (1 - C.eps_bed) * C.alfaM * C.hf * (Tg - Tp)
        ) / (
            (1 - C.eps_bed)
            * (C.rhop * (q1 * C.Cv1 + q2 * C.Cv2 + q3 * C.Cv3) + C.rhop * C.Cps)
        )
        dTw = (C.alfaw * C.hw * (Tg - Tw) - C.alfawl * C.U * (Tw - self.u.Text(t))) / (
            C.rhow * C.Cpw
        )

        return mesh.pack(
            {
                "c1": dc1,
                "c2": dc2,
                "c3": dc3,
                "Tg": dTg,
                "q1": dq1,
                "q2": dq2,
                "q3": dq3,
                "Tp": dTp,
                "Tw": dTw,
            }
        )

    def rhs_torch(
        self,
        y: Tensor,
        u: Tensor,
        cp1: Tensor,
        cp2: Tensor,
        cp3: Tensor,
        safe_clamp: bool = True,
    ) -> Tensor:
        s = mesh.unpack(y)
        c1, c2, c3 = s["c1"], s["c2"], s["c3"]
        Tg, Tp, Tw = s["Tg"], s["Tp"], s["Tw"]
        q1, q2, q3 = s["q1"], s["q2"], s["q3"]

        if safe_clamp:
            Tg = torch.clamp(Tg, min=self.eps_T)
            Tp = torch.clamp(Tp, min=self.eps_T)
            Tw = torch.clamp(Tw, min=self.eps_T)
            c1 = torch.clamp(c1, min=self.eps_c)
            c2 = torch.clamp(c2, min=self.eps_c)
            c3 = torch.clamp(c3, min=self.eps_c)

        dq1 = C.km1 * (qm_expr(cp1, Tp, C.qmax1, C.b01, C.dH1, torch) - q1)
        dq2 = C.km2 * (qm_expr(cp2, Tp, C.qmax2, C.b02, C.dH2, torch) - q2)
        dq3 = C.km3 * (qm_expr(cp3, Tp, C.qmax3, C.b03, C.dH3, torch) - q3)

        def dc_interior(c, cp):
            dc_z = mesh.ddz(c)
            dc_zz = mesh.d2dz2(c)
            return (
                C.Dax * dc_zz
                - C.uinlet * dc_z / C.eps_bed
                - ((1 - C.eps_bed) / C.eps_bed)
                * C.alfaM
                * C.kf
                * (c[:, 1:-1] - cp[:, 1:-1])
            )

        dc1 = dc_interior(c1, cp1)
        dc2 = dc_interior(c2, cp2)
        dc3 = dc_interior(c3, cp3)

        ct = c1 + c2 + c3
        dTg_z = mesh.ddz(Tg)
        dTg_zz = mesh.d2dz2(Tg)
        dct_dt = dc1 + dc2 + dc3
        num = (
            -C.uinlet * ct[:, 1:-1] * C.Cpmix * dTg_z
            + C.lam * dTg_zz
            + C.eps_bed * C.Rgas * Tg[:, 1:-1] * dct_dt
            - (1 - C.eps_bed) * C.alfaM * C.hf * (Tg[:, 1:-1] - Tp[:, 1:-1])
            - 4 * C.hw / C.Dw * (Tg[:, 1:-1] - Tw[:, 1:-1])
        )
        denom_Tg = C.eps_bed * ct[:, 1:-1] * C.Cvmix
        if safe_clamp:
            denom_Tg = torch.clamp(denom_Tg, min=self.eps_c)
        dTg = num / denom_Tg

        dTp = (
            C.rhob * ((-C.dH1) * dq1 + (-C.dH2) * dq2 + (-C.dH3) * dq3)
            + (1 - C.eps_bed) * C.alfaM * C.hf * (Tg - Tp)
        ) / (
            (1 - C.eps_bed)
            * (C.rhop * (q1 * C.Cv1 + q2 * C.Cv2 + q3 * C.Cv3) + C.rhop * C.Cps)
        )

        u_ = (
            u if u.dim() == 2 else u.unsqueeze(-1)
        )  # (batch,1) -- broadcast contra (batch,N)
        dTw = (C.alfaw * C.hw * (Tg - Tw) - C.alfawl * C.U * (Tw - u_)) / (
            C.rhow * C.Cpw
        )

        return mesh.pack(
            {
                "c1": dc1,
                "c2": dc2,
                "c3": dc3,
                "Tg": dTg,
                "q1": dq1,
                "q2": dq2,
                "q3": dq3,
                "Tp": dTp,
                "Tw": dTw,
            }
        )
