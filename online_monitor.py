# -*- coding: utf-8 -*-
"""
Created on Mon Jan 19 19:28:17 2026

@author: alexa
"""

# -*- coding: utf-8 -*-
"""
online_monitor.py

Online grounding monitoring
Author: Alexandre Giacomelli Leal

Usa modelo identificado (T, a_vec, alpha_ref)
para inferir R_tower e saúde dos cabos contrapeso
"""

import numpy as np

electrodes = ["FA", "FB", "FC", "FD", "CA", "CB", "CC", "CD"]

# =====================================================
# 1. CARREGAR MODELO IDENTIFICADO
# =====================================================

model = np.load("grounding_model.npz")
T = model["T"]
a_vec = model["a_vec"]
alpha_ref = model["alpha_ref"]

T_F = T[:, 0:4]
T_CP = T[:, 4:8]

# =====================================================
# 2. FUNÇÕES ONLINE
# =====================================================

def health_I_CP(I_CP, I_tot, alpha_ref, tol=0.05):
    alpha = I_CP / I_tot
    return 1 / (1 + np.abs(alpha - alpha_ref) / tol)

def grounding_inferidor(V_sens, I_CP):
    X = np.hstack([V_sens, I_CP])
    V_tower = float(X @ a_vec)

    r = V_sens - T_CP @ I_CP
    I_F, *_ = np.linalg.lstsq(T_F, r, rcond=None)

    I_tot = np.sum(np.abs(np.hstack([I_F, I_CP])))
    R_tower = V_tower / I_tot

    HI_CP = health_I_CP(I_CP, I_tot, alpha_ref)

    return V_tower, I_tot, R_tower, I_F, HI_CP

# =====================================================
# 3. >>> MEDIÇÃO ONLINE (USUÁRIO COLA AQUI) <<<
# =====================================================

V_sens_new = np.array([0.154, 0.192, 0.158, 0.125, 0.165])
I_CP_new   = np.array([0.000, 0.061, 0.075, 0.1453])

Vt, It, Rt, IF, HI = grounding_inferidor(V_sens_new, I_CP_new)

print("\n=== ONLINE ESTIMATION ===")
print(f"V_tower = {Vt:.4f} V")
print(f"I_tot   = {It:.4f} A")
print(f"R_tower = {Rt:.4f} ohm\n")

print("Foundation currents:")
for n, v in zip(electrodes[0:4], IF):
    print(f"{n}: {v:.4f} A")

print("\nCounterpoise health:")
for n, h in zip(electrodes[4:8], HI):
    status = "OK" if h > 0.4 else "ATTENTION"
    print(f"{n}: HI = {h:.3f} -> {status}")
