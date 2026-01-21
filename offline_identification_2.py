# -*- coding: utf-8 -*-
"""
offline_identification.py

Grounding system identification (OFFLINE)
Author: Alexandre Giacomelli Leal

Identifica (a partir do comissionamento – 16 ensaios):
- Matriz T (corrente -> potenciais nos sensores V0..V4)
- Estimador local de V_tower (a_vec)
- Vetor de referência alpha_ref (baseline FFFF para contrapesos)
- Matriz multi-terminal Z (8x8) via equipotencialidade e simetria

Salva tudo em: grounding_model.npz
"""

import numpy as np


# =====================================================
# 1. DADOS DE CAMPO (COMISSIONAMENTO – 16 ENSAIOS)
# =====================================================

# 16 combinações dos 4 contrapesos em Fechado (F) ou Aberto (A)
cp_labels = [
    "FFFF","AFFF","FAFF","FFAF",
    "FFFA","AAFF","FAAF","FFAA",
    "AFAF","FAFA","AFFA","AAAF",
    "AFAA","AAFA","FAAA","AAAA"
]

# Corrente total da torre (A)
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

# Potencial da torre (GPR) em relação ao terra remoto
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

electrodes = ["FA", "FB", "FC", "FD", "CA", "CB", "CC", "CD"]

# Matriz de correntes completa (16x8)
I_full = np.hstack([I_F, I_CP])


# =====================================================
# 2. IDENTIFICAÇÃO DA MATRIZ T (sensores)
#    V_sens ≈ T * I_full
# =====================================================

T, *_ = np.linalg.lstsq(I_full, V_sens, rcond=None)  # (8x5)
T = T.T                                              # (5x8)


# =====================================================
# 3. IDENTIFICAÇÃO DO ESTIMADOR LOCAL DE V_TOWER
#    V_tower ≈ [V_sens, I_CP] * a_vec
# =====================================================

X = np.hstack([V_sens, I_CP])                         # (16x9)
a_vec, *_ = np.linalg.lstsq(X, V_tower, rcond=None)   # (9,)


# =====================================================
# 4. REFERÊNCIA DE SAÚDE DOS CABOS (BASELINE FFFF)
# =====================================================

I_tot_hat_0 = float(np.sum(np.abs(I_full[0, :])))     # baseline no ensaio 0
alpha_ref = I_CP[0, :] / I_tot_hat_0                  # fração de corrente em cada contrapeso


# =====================================================
# 5. IDENTIFICAÇÃO DA MATRIZ MULTI-TERMINAL Z (8x8)
#    Ideia:
#    Para cada ensaio m:
#      Para cada eletrodo i conectado:
#         sum_j Z[i,j] * I_full[m,j]  =  V_tower[m]
#
#    Impomos simetria: Z[i,j] = Z[j,i]
#    Então resolvemos LS com apenas os 36 parâmetros únicos.
# =====================================================

def identify_Z(I_full, V_tower, cp_labels, ridge=0.0):
    """
    Identifica Z (8x8) usando equipotencialidade e simetria.

    - Foundations (FA..FD): sempre conectadas
    - Counterpoises (CA..CD): conectadas quando label = 'F'

    Parâmetros:
      ridge: regularização opcional (0.0 = sem regularização)

    Retorna:
      Z (8x8), rmse_equiv (V), max_abs_err (V)
    """
    n_tests, n_e = I_full.shape
    if n_e != 8:
        raise ValueError("I_full precisa ser (N x 8)")

    if len(cp_labels) != n_tests:
        raise ValueError("cp_labels deve ter o mesmo número de ensaios de I_full")

    # Variáveis únicas (i<=j): total = 8*9/2 = 36
    idx_map = {}
    pairs = []
    k = 0
    for i in range(n_e):
        for j in range(i, n_e):
            idx_map[(i, j)] = k
            pairs.append((i, j))
            k += 1
    n_vars = k

    A_rows = []
    b = []

    for m in range(n_tests):
        lbl = cp_labels[m]
        if len(lbl) != 4:
            raise ValueError("Cada label deve ter 4 caracteres (CA..CD)")

        connected = [True]*4 + [c == "F" for c in lbl]  # FA..FD sempre; CA..CD dependem da topologia

        # para cada eletrodo conectado: V_i = V_tower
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

    # Ridge opcional
    if ridge > 0.0:
        A_aug = np.vstack([A, np.sqrt(ridge)*np.eye(n_vars)])
        b_aug = np.hstack([b, np.zeros(n_vars)])
        z, *_ = np.linalg.lstsq(A_aug, b_aug, rcond=None)
    else:
        z, *_ = np.linalg.lstsq(A, b, rcond=None)

    # Montar Z simétrica
    Z = np.zeros((n_e, n_e))
    for (i, j), val in zip(pairs, z):
        Z[i, j] = val
        Z[j, i] = val

    # Avaliação: erro de equipotencialidade apenas em eletrodos conectados
    errs = []
    for m in range(n_tests):
        lbl = cp_labels[m]
        connected = [True]*4 + [c == "F" for c in lbl]
        V_pred = Z @ I_full[m, :]
        for i in range(n_e):
            if connected[i]:
                errs.append(V_pred[i] - V_tower[m])
    errs = np.array(errs)

    rmse_equiv = float(np.sqrt(np.mean(errs**2)))
    max_abs_err = float(np.max(np.abs(errs)))

    return Z, rmse_equiv, max_abs_err


Z, rmseZ, maxerrZ = identify_Z(I_full, V_tower, cp_labels, ridge=0.0)


# =====================================================
# 6. SALVAR MODELO
# =====================================================

np.savez(
    "grounding_model_3.npz",
    electrodes=np.array(electrodes, dtype=object),
    T=T,
    a_vec=a_vec,
    alpha_ref=alpha_ref,
    Z=Z
)

print("\n=== OFFLINE IDENTIFICATION DONE ===")
print("Arquivo salvo: grounding_model_3.npz\n")
print(f"T shape      = {T.shape}  (sensores x eletrodos)")
print(f"a_vec shape  = {a_vec.shape}  (V_sens + I_CP -> V_tower)")
print(f"Z shape      = {Z.shape}  (multi-terminal)")
print(f"Z fit (equipotential) RMSE = {rmseZ:.4f} V | max err = {maxerrZ:.4f} V")
