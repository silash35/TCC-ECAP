from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhysicalConstants:
    eps_bed = 0.52
    Dax = 2.85e-5
    P0 = 2.0e5  # Pa
    Rgas = 8.314  # m3.Pa/K/mol
    Tinlet = 303.0  # K
    vazao = 9.9e-6 * 1e5 * Tinlet / P0 / 273.15  # m3/s

    qmax1, qmax2, qmax3 = 1.46, 7.25, 15.0  # mol/kg
    b01, b02, b03 = 1.23e-3, 1.96e-4, 3.72e-5  # 1/bar
    dH1, dH2, dH3 = -10620.0, -16584.0, -23004.0  # J/mol
    dc1, dc2, dc3 = 1.05e-5, 3.87e-6, 3.49e-6

    rp = 1.5e-3
    rhop = 823.0
    rhog = 2.12
    mig = 1.7e-5

    Cgt0 = P0 / (Rgas * Tinlet)
    c10 = 0.355 * Cgt0
    c20 = 0.175 * Cgt0
    c30 = 0.47 * Cgt0

    dw = 0.021
    uinlet = vazao / (np.pi * dw**2 / 4)
    L = 0.31
    alfaM = 3 / rp
    kf = 4.54e-2
    Cpmix = 34.0
    lam = 0.6
    hf = 75.0
    hw = 50.0
    Dw = 0.0211
    Cvmix = 25.0
    Cps = 1457.0
    Cv1, Cv2, Cv3 = 20.51, 27.6, 29.8
    rhob = rhop * (1 - eps_bed)
    rhow = 8238.0
    Cpw = 500.0
    alfaw = 457.0
    alfawl = 499.0
    U = 20.0
    # Text = 303.0  # K

    kf_ext = (
        (1 - eps_bed) * alfaM * kf
    )  # coef. de transferencia externa (comum as 3 especies)
    km1 = 15 * dc1 / rp**2  # coef. LDF interno de cada especie
    km2 = 15 * dc2 / rp**2
    km3 = 15 * dc3 / rp**2
