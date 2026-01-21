# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 18:53:06 2026

@author: alexa
"""
# -*- coding: utf-8 -*-
"""
batch_online_test.py

Roda os 16 ensaios do comissionamento passando pelo inferidor ONLINE
e gera uma tabela resumida com:

- R_ref (método passivo)
- R_est (estimado online)
- erro (%)
- flags de falha (contrapeso com corrente ~0)
- STATUS (NORMAL/WARNING/CRITICAL)
- salva CSV: batch_results.csv

IMPORTANTE:
- Em operação ONLINE normal, assume-se cp_label_normal vindo do NPZ (tipicamente "FFFF").
- Se qualquer contrapeso aparecer com I_CP≈0 => FALHA CRÍTICA.
"""

import numpy as np
import csv


# =====================================================
# 0) PARÂMETROS
# =====================================================

I_CP_MIN_FAULT = 1e-3    # abaixo disso => "corrente ~0" => falha
TH_OK = 0.40
TH_BAD = 0.25

USE_RAT_ONLINE = False   # coloque True se quiser incluir Rat_meas no batch
TOL_ALPHA = 0.05
TOLZ_REL = 0.05


# =====================================================
# 1) CARREGAR MODELO IDENTIFICADO OFFLINE
# =====================================================

model = np.load("grounding_model_complete.npz", allow_pickle=True)

electrodes = list(model["electrodes"])  # ["FA","FB","FC","FD","CA","CB","CC","CD"]
T = model["T"]
a_vec = model["a_vec"]
alpha_ref = model["alpha_ref"]
Z = model["Z"]

T_F  = T[:, 0:4]
T_CP = T[:, 4:8]


def _as_scalar_str(x, default="FFFF"):
    try:
        if isinstance(x, str):
            return x
        if isinstance(x, np.ndarray):
            if x.shape == ():      # 0-d
                return str(x.item())
            if x.size == 1:
                return str(x.reshape(-1)[0])
        return str(x)
    except Exception:
        return default


cp_label_online = "FFFF"
if "cp_label_normal" in model.files:
    cp_label_online = _as_scalar_str(model["cp_label_normal"], default="FFFF")


# =====================================================
# 2) DADOS DO COMISSIONAMENTO (16 ENSAIOS)
# =====================================================

cp_labels = [
    "FFFF","AFFF","FAFF","FFAF",
    "FFFA","AAFF","FAAF","FFAA",
    "AFAF","FAFA","AFFA","AAAF",
    "AFAA","AAFA","FAAA","AAAA"
]

Itot = np.array([
    0.631, 0.580, 0.715, 0.805,
    0.877, 0.860, 0.767, 0.744,
    0.801, 0.764, 0.748, 0.773,
    0.717, 0.696, 0.699, 0.638
], dtype=float)

R_ref = np.array([
    1.150, 1.195, 1.166, 1.190,
    1.303, 1.267, 1.253, 1.385,
    1.278, 1.333, 1.371, 1.342,
    1.497, 1.454, 1.458, 1.596
], dtype=float)

V_sens_all = np.array([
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
], dtype=float)

I_CP_all = np.array([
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
], dtype=float)

# Rat_meas opcional (Tabela 4) — só usado se USE_RAT_ONLINE=True
Rat_meas_all = np.array([
    [4.540, 6.540, 5.900, 4.020],
    [np.inf, 6.630, 5.930, 4.060],
    [4.590, np.inf, 5.930, 4.030],
    [4.550, 6.580, np.inf, 4.110],
    [4.600, 6.560, 6.030, np.inf],
    [np.inf, np.inf, 5.960, 4.060],
    [4.630, np.inf, np.inf, 4.130],
    [4.620, 6.610, np.inf, np.inf],
    [np.inf, 6.670, np.inf, 4.150],
    [4.700, np.inf, 6.090, np.inf],
    [np.inf, 6.680, 6.080, np.inf],
    [np.inf, np.inf, np.inf, 4.170],
    [np.inf, 6.720, np.inf, np.inf],
    [np.inf, np.inf, 6.110, np.inf],
    [4.670, np.inf, np.inf, np.inf],
    [np.inf, np.inf, np.inf, np.inf]
], dtype=float)


# =====================================================
# 3) FUNÇÕES DO INFERIDOR ONLINE (mesma lógica do online_monitor.py)
# =====================================================

def health_I_CP(I_CP, I_tot, alpha_ref, tol=0.05):
    I_tot = max(float(I_tot), 1e-12)
    alpha = np.asarray(I_CP, dtype=float) / I_tot
    return 1.0 / (1.0 + np.abs(alpha - alpha_ref) / tol)


def grounding_inferidor(V_sens, I_CP):
    V_sens = np.asarray(V_sens, dtype=float).reshape(5)
    I_CP = np.asarray(I_CP, dtype=float).reshape(4)

    X = np.hstack([V_sens, I_CP])
    V_tower = float(X @ a_vec)

    r = V_sens - (T_CP @ I_CP)
    I_F, *_ = np.linalg.lstsq(T_F, r, rcond=None)

    I_hat = np.hstack([I_F, I_CP])
    I_tot = float(np.sum(np.abs(I_hat)))
    I_tot = max(I_tot, 1e-12)

    R_tower = V_tower / I_tot
    HI_CP = health_I_CP(I_CP, I_tot, alpha_ref, tol=TOL_ALPHA)

    return V_tower, I_tot, R_tower, I_F, I_hat, HI_CP


def severity_rule(I_CP):
    """
    Se qualquer CP tiver I≈0, CRITICAL imediatamente.
    """
    I_CP = np.asarray(I_CP, dtype=float).reshape(4)
    if np.any(np.abs(I_CP) < I_CP_MIN_FAULT):
        return "CRITICAL"
    return "NORMAL"


# =====================================================
# 4) BATCH RUN
# =====================================================

results = []

for m in range(16):
    V_sens = V_sens_all[m, :]
    I_CP = I_CP_all[m, :]

    Vt, It, Rt, IF_hat, I_hat, HI_CP = grounding_inferidor(V_sens, I_CP)

    Rtrue = float(R_ref[m])
    err = Rt - Rtrue
    err_pct = 100.0 * err / max(Rtrue, 1e-12)

    open_faults = [name for name, val in zip(["CA","CB","CC","CD"], I_CP) if abs(val) < I_CP_MIN_FAULT]

    status = severity_rule(I_CP)

    results.append([
        m+1,
        cp_labels[m],
        Rtrue,
        Rt,
        err_pct,
        status,
        ",".join(open_faults) if len(open_faults) > 0 else "-"
    ])

# print tabela
print("\n=== BATCH ONLINE TEST (expected normal = cp_label_normal from NPZ) ===")
print(f"cp_label_normal (npz) = {cp_label_online}\n")

header = ["Test", "Label", "R_ref(ohm)", "R_est(ohm)", "Err(%)", "STATUS", "Fault_CP(I≈0)"]
print("{:>4s} {:>6s} {:>10s} {:>10s} {:>8s} {:>9s} {:>14s}".format(*header))
print("-"*70)

for row in results:
    t, lbl, rref, rest, ep, st, fl = row
    print(f"{t:4d} {lbl:>6s} {rref:10.3f} {rest:10.3f} {ep:8.2f} {st:>9s} {fl:>14s}")

# métricas gerais
errs = np.array([r[4] for r in results], dtype=float)
mae = float(np.mean(np.abs(errs)))
mx = float(np.max(np.abs(errs)))

print("\n=== SUMMARY ===")
print(f"Mean |Err| (%) = {mae:.2f}")
print(f"Max  |Err| (%) = {mx:.2f}")

# salvar CSV
out_csv = "batch_results.csv"
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f, delimiter=";")
    writer.writerow(header)
    for row in results:
        writer.writerow(row)

print(f"\nCSV salvo em: {out_csv}")
