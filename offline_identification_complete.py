# -*- coding: utf-8 -*-
"""
offline_identification.py

Grounding system identification (OFFLINE / Commissioning)
Author: Alexandre Giacomelli Leal

IMPORTANTE (ALINHAMENTO OPERACIONAL):
- As 16 configurações (FFFF..AAAA) NÃO representam estados operacionais desejados.
- Elas foram aplicadas no comissionamento como ENSAIOS CONTROLADOS de excitação
  (abertura seletiva de contrapesos) para aumentar a diversidade dos dados e
  viabilizar a identificação robusta do modelo multi-terminal.

Em operação NORMAL (ONLINE):
- Assume-se sempre cp_label_normal = "FFFF" (todos contrapesos conectados).
- Qualquer indicação de contrapeso "aberto" no online deve ser tratada como DEFEITO.

Este script identifica:
- Matriz T (corrente -> potenciais V0..V4)
- Estimador local de V_tower (a_vec)
- Matriz multi-terminal Z (8x8) por equipotencialidade + simetria
- Baseline alpha_ref (FFFF) para diagnóstico de contrapesos
- Inclui Rat_meas (Tabela 4 do artigo) e valida Rat_pred via Zloop

Salva tudo em: grounding_model.npz
"""

import numpy as np


# =====================================================
# 0) DEFINIÇÕES GERAIS
# =====================================================

electrodes = ["FA", "FB", "FC", "FD", "CA", "CB", "CC", "CD"]

# Normal ONLINE (operação): todos conectados
cp_label_normal = "FFFF"


# =====================================================
# 1) DADOS DE CAMPO (COMISSIONAMENTO – 16 ENSAIOS CONTROLADOS)
# =====================================================

# Ensaios controlados (excitação) com contrapesos em Fechado (F) ou Aberto (A)
cp_labels = [
    "FFFF","AFFF","FAFF","FFAF",
    "FFFA","AAFF","FAAF","FFAA",
    "AFAF","FAFA","AFFA","AAAF",
    "AFAA","AAFA","FAAA","AAAA"
]

# Corrente total por perna da torre (A)
Itot = np.array([
    0.631, 0.580, 0.715, 0.805,
    0.877, 0.860, 0.767, 0.744,
    0.801, 0.764, 0.748, 0.773,
    0.717, 0.696, 0.699, 0.638
])

# Resistência global medida pelo método passivo (ohm)
R_ref = np.array([
    1.150, 1.195, 1.166, 1.190,
    1.303, 1.267, 1.253, 1.385,
    1.278, 1.333, 1.371, 1.342,
    1.497, 1.454, 1.458, 1.596
])

# Potencial da torre (GPR)
V_tower = Itot * R_ref

# Potenciais de solo nos 5 sensores (V0..V4)
V_sens = np.array([
    [0.126, 0.145, 0.146, 0.116, 0.126],
    [0.154, 0.192, 0.158, 0.125, 0.165],
    [0.175, 0.208, 0.212, 0.155, 0.165],
    [0.195, 0.204, 0.233, 0.200, 0.175],
    [0.230, 0.239, 0.253, 0.238, 0.235],
    [0.265, 0.330, 0.284, 0.210, 0.267],
    [0.215, 0.236, 0.268, 0.211, 0.192],
    [0.233, 0.232, 0.273, 0.261, 0.221],
    [0.246, 0.280, 0.264, 0.225, 0.246],
    [0.230, 0.255, 0.263, 0.219, 0.214],
    [0.254, 0.298, 0.260, 0.235, 0.277],
    [0.285, 0.340, 0.322, 0.248, 0.270],
    [0.298, 0.322, 0.313, 0.289, 0.292],
    [0.280, 0.330, 0.298, 0.234, 0.279],
    [0.256, 0.265, 0.309, 0.267, 0.225],
    [0.310, 0.360, 0.350, 0.295, 0.300]
])

# Correntes nos 4 cabos contrapeso (A)
I_CP = np.array([
    [0.0946, 0.0505, 0.0686, 0.1400],
    [0.0000, 0.0610, 0.0750, 0.1453],
    [0.1020, 0.0000, 0.0770, 0.1510],
    [0.1205, 0.0653, 0.0000, 0.1943],
    [0.1520, 0.0788, 0.1310, 0.0000],
    [0.0000, 0.0000, 0.1156, 0.2365],
    [0.1380, 0.0000, 0.0000, 0.2203],
    [0.1420, 0.0890, 0.0000, 0.0000],
    [0.0000, 0.0800, 0.0000, 0.2230],
    [0.1401, 0.0000, 0.1190, 0.0000],
    [0.0000, 0.0803, 0.1190, 0.0000],
    [0.0000, 0.0000, 0.0000, 0.2204],
    [0.0000, 0.0872, 0.0000, 0.0000],
    [0.0000, 0.0000, 0.1227, 0.0000],
    [0.1423, 0.0000, 0.0000, 0.0000],
    [0.0000, 0.0000, 0.0000, 0.0000]
])

# Correntes reais nas 4 fundações (A) – usadas no OFFLINE
I_F = np.array([
    [0.0714, 0.0615, 0.0584, 0.0760],
    [0.1070, 0.0720, 0.0630, 0.1067],
    [0.0800, 0.0780, 0.0630, 0.0980],
    [0.0835, 0.0757, 0.0850, 0.1357],
    [0.1050, 0.0832, 0.0880, 0.2510],
    [0.1470, 0.1150, 0.0864, 0.1945],
    [0.0980, 0.1010, 0.0990, 0.1727],
    [0.1040, 0.0820, 0.1120, 0.2510],
    [0.1310, 0.0910, 0.0980, 0.1780],
    [0.1019, 0.1010, 0.0830, 0.2210],
    [0.1370, 0.0897, 0.0850, 0.2350],
    [0.1410, 0.1140, 0.1050, 0.1886],
    [0.1440, 0.0998, 0.1160, 0.2690],
    [0.1460, 0.1130, 0.0923, 0.2430],
    [0.1047, 0.1060, 0.1130, 0.2330],
    [0.1480, 0.1180, 0.1160, 0.2530]
])

# Matriz de correntes completa (16x8)
I_full = np.hstack([I_F, I_CP])


# =====================================================
# 1.1) CLAMP-ON (Tabela 4 do artigo): RatA–RatD por ensaio
#     Rat = inf significa loop aberto durante o ensaio controlado
# =====================================================

Rat_meas = np.array([
    [4.540, 6.540, 5.900, 4.020],         # 1  FFFF
    [np.inf, 6.630, 5.930, 4.060],        # 2  AFFF
    [4.590, np.inf, 5.930, 4.030],        # 3  FAFF
    [4.550, 6.580, np.inf, 4.110],        # 4  FFAF
    [4.600, 6.560, 6.030, np.inf],        # 5  FFFA
    [np.inf, np.inf, 5.960, 4.060],       # 6  AAFF
    [4.630, np.inf, np.inf, 4.130],       # 7  FAAF
    [4.620, 6.610, np.inf, np.inf],       # 8  FFAA
    [np.inf, 6.670, np.inf, 4.150],       # 9  AFAF
    [4.700, np.inf, 6.090, np.inf],       # 10 FAFA
    [np.inf, 6.680, 6.080, np.inf],       # 11 AFFA
    [np.inf, np.inf, np.inf, 4.170],      # 12 AAAF
    [np.inf, 6.720, np.inf, np.inf],      # 13 AFAA
    [np.inf, np.inf, 6.110, np.inf],      # 14 AAFA
    [4.670, np.inf, np.inf, np.inf],      # 15 FAAA
    [np.inf, np.inf, np.inf, np.inf]      # 16 AAAA
], dtype=float)


# =====================================================
# 2) IDENTIFICAÇÃO DA MATRIZ T
#     V_sens ≈ T * I_full
# =====================================================

T, *_ = np.linalg.lstsq(I_full, V_sens, rcond=None)  # (8x5)
T = T.T                                               # (5x8)


# =====================================================
# 3) ESTIMADOR LOCAL DE V_TOWER
#     V_tower ≈ [V_sens, I_CP] * a_vec
# =====================================================

X = np.hstack([V_sens, I_CP])                        # (16x9)
a_vec, *_ = np.linalg.lstsq(X, V_tower, rcond=None)  # (9,)


# =====================================================
# 4) BASELINE alpha_ref (sempre FFFF = operação NORMAL)
# =====================================================

idx_base = cp_labels.index(cp_label_normal)  # deve ser 0 aqui
I_tot_hat_0 = float(np.sum(np.abs(I_full[idx_base, :])))
alpha_ref = I_CP[idx_base, :] / max(I_tot_hat_0, 1e-12)

# baseline clamp-on (se quiser usar depois como referência)
Rat_ref = Rat_meas[idx_base, :].copy()


# =====================================================
# 5) IDENTIFICAÇÃO DA MATRIZ Z (8x8)
#     Equipotencialidade + simetria (36 parâmetros)
# =====================================================

def identify_Z(I_full, V_tower, cp_labels, ridge=0.0):
    """
    Identifica Z usando a condição:
      Para cada ensaio m, para cada eletrodo conectado:
        V_i = V_tower(m)
      com V_i = (Z @ I)_i e Z simétrica.

    Observação: aqui as 16 configurações são ENSAIOS CONTROLADOS
    e não representam condições operacionais esperadas.
    """
    n_tests, n_e = I_full.shape
    if n_e != 8:
        raise ValueError("I_full deve ser (N x 8)")

    # variáveis únicas (i<=j)
    idx_map = {}
    pairs = []
    k = 0
    for i in range(n_e):
        for j in range(i, n_e):
            idx_map[(i, j)] = k
            pairs.append((i, j))
            k += 1
    n_vars = k  # 36

    A_rows = []
    b = []

    for m in range(n_tests):
        lbl = cp_labels[m]
        connected = [True]*4 + [c == "F" for c in lbl]

        for i in range(n_e):
            if not connected[i]:
                continue
            row = np.zeros(n_vars)
            for j in range(n_e):
                ii, jj = (i, j) if i <= j else (j, i)
                row[idx_map[(ii, jj)]] += I_full[m, j]
            A_rows.append(row)
            b.append(V_tower[m])

    A = np.vstack(A_rows)
    b = np.array(b)

    # ridge opcional
    if ridge > 0.0:
        A_aug = np.vstack([A, np.sqrt(ridge)*np.eye(n_vars)])
        b_aug = np.hstack([b, np.zeros(n_vars)])
        z, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
    else:
        z, *_ = np.linalg.lstsq(A, b, rcond=None)

    # reconstrói Z simétrica
    Z = np.zeros((n_e, n_e))
    for (i, j), val in zip(pairs, z):
        Z[i, j] = val
        Z[j, i] = val

    # erro apenas nos eletrodos conectados
    errs = []
    for m in range(n_tests):
        lbl = cp_labels[m]
        connected = [True]*4 + [c == "F" for c in lbl]
        V_pred = Z @ I_full[m, :]
        for i in range(n_e):
            if connected[i]:
                errs.append(V_pred[i] - V_tower[m])

    errs = np.array(errs, dtype=float)
    rmse = float(np.sqrt(np.mean(errs**2)))
    max_abs = float(np.max(np.abs(errs)))

    return Z, rmse, max_abs


Z, rmseZ, maxerrZ = identify_Z(I_full, V_tower, cp_labels, ridge=0.0)


# =====================================================
# 6) CLAMP-ON: Rat_pred via Zloop (Eqs. 10–12)
# =====================================================

def loop_impedance_from_Z(Z, cp_label, cable_idx):
    """
    Retorna Zloop (ohm) para o clamp-on em CA..CD.
    cable_idx: 4..7 (CA..CD)
    Se cabo está aberto (A), retorna np.inf.
    """
    if cp_label[cable_idx - 4] != "F":
        return np.inf

    # Sk = fundações + contrapesos em F
    active = [0, 1, 2, 3]
    for k, ch in enumerate(cp_label):
        if ch == "F":
            active.append(4 + k)
    active = sorted(active)

    # Zsub
    Zsub = Z[np.ix_(active, active)]

    # remove cabo sob teste -> Zrest
    pos = active.index(cable_idx)
    Zrest = np.delete(np.delete(Zsub, pos, axis=0), pos, axis=1)

    m = Zrest.shape[0]
    ones = np.ones((m, 1))

    # resolve sistema aumentado
    M = np.block([
        [Zrest, -ones],
        [ones.T, np.zeros((1, 1))]
    ])
    rhs = np.zeros(m + 1)
    rhs[-1] = 1.0

    sol = np.linalg.solve(M, rhs)
    Veq = sol[-1]  # Zeq,rest

    Zself = Z[cable_idx, cable_idx]
    return float(Zself + Veq)


Rat_pred = np.zeros_like(Rat_meas, dtype=float)
for m, lbl in enumerate(cp_labels):
    for k in range(4):
        Rat_pred[m, k] = loop_impedance_from_Z(Z, lbl, 4 + k)


# =====================================================
# 7) VALIDAÇÃO CLAMP-ON (apenas pontos finitos)
# =====================================================

mask = np.isfinite(Rat_meas)
finite_points = int(mask.sum())

if finite_points > 0:
    mae = float(np.mean(np.abs(Rat_pred[mask] - Rat_meas[mask])))
    rmse = float(np.sqrt(np.mean((Rat_pred[mask] - Rat_meas[mask])**2)))
    mape = float(np.mean(np.abs(Rat_pred[mask] - Rat_meas[mask]) / Rat_meas[mask])) * 100.0

    print("\n=== CLAMP-ON LOOP MODEL VALIDATION (Table 4) ===")
    print(f"Finite points: {finite_points} / 64")
    print(f"MAE  = {mae:.4f} ohm")
    print(f"RMSE = {rmse:.4f} ohm")
    print(f"MAPE = {mape:.2f} %")


# =====================================================
# 8) SALVAR MODELO PARA ONLINE
# =====================================================

np.savez(
    "grounding_model_complete.npz",
    electrodes=np.array(electrodes, dtype=object),
    cp_labels=np.array(cp_labels, dtype=object),      # ensaios OFFLINE
    cp_label_normal=np.array(cp_label_normal, dtype=object),  # NORMAL ONLINE
    T=T,
    a_vec=a_vec,
    alpha_ref=alpha_ref,
    Z=Z,
    Rat_meas=Rat_meas,
    Rat_pred=Rat_pred,
    Rat_ref=Rat_ref
)

print("\n=== OFFLINE IDENTIFICATION DONE ===")
print("Arquivo salvo: grounding_model_complete.npz\n")
print(f"T shape      = {T.shape}")
print(f"a_vec shape  = {a_vec.shape}")
print(f"Z shape      = {Z.shape}")
print(f"Z fit RMSE (equipot) = {rmseZ:.4f} V | max err = {maxerrZ:.4f} V")
print(f"Normal ONLINE label = {cp_label_normal}")
