# -*- coding: utf-8 -*-
"""
online_monitor.py

Online grounding monitoring
Author: Alexandre Giacomelli Leal

Usa modelo identificado (T, a_vec, alpha_ref, Z)
para inferir:
- V_tower
- I_tot
- R_tower
- correntes nas fundações (estimadas)
- health index dos contrapesos (HI_CP)
- health index por eletrodo via matriz Z (healthZ)

ATENÇÃO:
- Esse script supõe que você já rodou o offline_identification.py
  e tem o arquivo grounding_model.npz na mesma pasta.
"""

import numpy as np


# =====================================================
# 1. CARREGAR MODELO IDENTIFICADO
# =====================================================

model = np.load("grounding_model_3.npz", allow_pickle=True)

electrodes = list(model["electrodes"])
T = model["T"]                 # (5x8)
a_vec = model["a_vec"]         # (9,)
alpha_ref = model["alpha_ref"] # (4,)
Z = model["Z"]                 # (8x8)

T_F = T[:, 0:4]                # (5x4) fundações
T_CP = T[:, 4:8]               # (5x4) contrapesos


# =====================================================
# 2. FUNÇÕES ONLINE
# =====================================================

def health_I_CP(I_CP, I_tot, alpha_ref, tol=0.05):
    """
    Health index baseado na fração de corrente em cada contrapeso:
      alpha_k = I_CP[k] / I_tot
      HI = 1 / (1 + |alpha - alpha_ref|/tol)
    """
    I_tot = max(float(I_tot), 1e-12)
    alpha = I_CP / I_tot
    return 1.0 / (1.0 + np.abs(alpha - alpha_ref) / tol)


def health_Z_residual(V_tower, I_hat, Z, tol_rel=0.05):
    """
    Health index por eletrodo baseado no resíduo do modelo multi-terminal Z:

      V_model = Z * I_hat
      rZ_i = V_model[i] - V_tower

    tol_rel = tolerância relativa (ex.: 0.05 -> 5% de |V_tower|)

      healthZ_i = 1 / (1 + |rZ_i|/Vtol)
      Vtol = tol_rel*|V_tower| + eps
    """
    Vtol = tol_rel * abs(float(V_tower)) + 1e-12
    V_model = Z @ I_hat
    rZ = V_model - float(V_tower)
    healthZ = 1.0 / (1.0 + np.abs(rZ) / Vtol)
    return V_model, rZ, healthZ


def grounding_inferidor(V_sens, I_CP, tol_alpha=0.05, tolZ_rel=0.05):
    """
    Entrada:
      V_sens (5,)  -> potenciais dos sensores V0..V4
      I_CP   (4,)  -> correntes medidas nos contrapesos CA..CD

    Saída:
      V_tower (V), I_tot (A), R_tower (ohm),
      I_F (4,), HI_CP (4,),
      V_model_electrodes (8,), rZ (8,), healthZ (8,)
    """
    V_sens = np.asarray(V_sens).reshape(-1)
    I_CP = np.asarray(I_CP).reshape(-1)

    if V_sens.size != 5:
        raise ValueError("V_sens deve ter 5 elementos (V0..V4)")
    if I_CP.size != 4:
        raise ValueError("I_CP deve ter 4 elementos (CA..CD)")

    # (i) estimar V_tower localmente (regressão)
    X = np.hstack([V_sens, I_CP])          # (9,)
    V_tower = float(X @ a_vec)

    # (ii) estimar I_F usando a matriz T (separando contrapesos)
    r = V_sens - (T_CP @ I_CP)             # (5,)
    I_F, *_ = np.linalg.lstsq(T_F, r, rcond=None)  # (4,)

    # (iii) corrente total (módulo) e resistência global
    I_hat = np.hstack([I_F, I_CP])         # (8,)
    I_tot = float(np.sum(np.abs(I_hat)))
    I_tot = max(I_tot, 1e-12)

    R_tower = V_tower / I_tot

    # (iv) saúde dos contrapesos (fração de corrente)
    HI_CP = health_I_CP(I_CP, I_tot, alpha_ref, tol=tol_alpha)

    # (v) saúde por eletrodo via Z (resíduo equipotencial)
    V_model_elec, rZ, healthZ = health_Z_residual(
        V_tower=V_tower,
        I_hat=I_hat,
        Z=Z,
        tol_rel=tolZ_rel
    )

    return V_tower, I_tot, R_tower, I_F, HI_CP, V_model_elec, rZ, healthZ


# =====================================================
# 3. >>> MEDIÇÃO ONLINE (USUÁRIO COLA AQUI) <<<
# =====================================================

V_sens_new = np.array([0.254,0.298,0.260,0.235,0.277])   # V0..V4
I_CP_new   = np.array([0.0000,0.0803,0.1190,0.0000])         # CA..CD

Vt, It, Rt, IF, HI_CP, V_model, rZ, healthZ = grounding_inferidor(
    V_sens_new,
    I_CP_new,
    tol_alpha=0.05,
    tolZ_rel=0.05
)

print("\n=== ONLINE ESTIMATION ===")
print(f"V_tower = {Vt:.6f} V")
print(f"I_tot   = {It:.6f} A")
print(f"R_tower = {Rt:.6f} ohm\n")

print("Foundation currents (estimated):")
for n, v in zip(electrodes[0:4], IF):
    print(f"  {n}: {v:.6f} A")

print("\nCounterpoise health (HI_CP):")
for n, h in zip(electrodes[4:8], HI_CP):
    status = "OK" if h > 0.4 else "ATTENTION"
    print(f"  {n}: HI_CP = {h:.3f} -> {status}")

print("\nElectrode-wise Z residual health (healthZ):")
for n, h, rz_i in zip(electrodes, healthZ, rZ):
    status = "OK" if h > 0.4 else "ATTENTION"
    print(f"  {n}: healthZ = {h:.3f} | rZ = {rz_i:+.6f} V -> {status}")
