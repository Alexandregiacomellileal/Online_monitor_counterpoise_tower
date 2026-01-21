# -*- coding: utf-8 -*-
"""
online_monitor.py

Online grounding monitoring
Author: Alexandre Giacomelli Leal

REGRA OPERACIONAL:
- Em operação NORMAL ONLINE, assume-se que TODOS contrapesos estão conectados (FFFF).
- O valor cp_label_normal é lido automaticamente do arquivo grounding_model.npz.
- Qualquer contrapeso com corrente ~0 (I_CP[k]≈0) ou loop clamp-on infinito (Rat_meas=inf)
  é tratado como FALHA/DEFEITO (abertura, desconexão, rompimento ou erro de medição),
  e NÃO como "topologia possível".

O script estima:
- V_tower, I_tot, R_tower
- I_F (estimado)
- HI_CP (fração de corrente nos contrapesos)
- healthZ (resíduo físico via matriz Z)
- Rat_pred (loop clamp-on previsto via Z)
- HI_Rat (se Rat_meas estiver disponível)
- HI_TOTAL híbrido por contrapeso
- Diagnóstico automático explicativo
- Q_meas + Severidade final (NORMAL / WARNING / CRITICAL)
"""

import numpy as np


# =====================================================
# 0) PARÂMETROS OPERACIONAIS (AJUSTÁVEIS)
# =====================================================

I_CP_MIN_FAULT = 1e-3        # abaixo disso => corrente ~0 => falha
TH_OK = 0.40
TH_BAD = 0.25

WEIGHTS = (0.40, 0.40, 0.20)  # (HI_CP, HI_Rat, healthZ_CP)


# =====================================================
# 1) CARREGAR MODELO IDENTIFICADO OFFLINE
# =====================================================

model = np.load("grounding_model.npz", allow_pickle=True)

electrodes = list(model["electrodes"])        # ["FA","FB","FC","FD","CA","CB","CC","CD"]
T = model["T"]                                # (5x8)
a_vec = model["a_vec"]                        # (9,)
alpha_ref = model["alpha_ref"]                # (4,)
Z = model["Z"]                                # (8x8)

T_F  = T[:, 0:4]                              # (5x4) fundações
T_CP = T[:, 4:8]                              # (5x4) contrapesos


def _as_scalar_str(x, default="FFFF"):
    """
    Extrai string escalar de:
    - np.array(['FFFF'], dtype=object)
    - np.ndarray 0-d
    - string direta
    """
    try:
        if isinstance(x, str):
            return x
        if isinstance(x, np.ndarray):
            if x.shape == ():      # 0-d array
                return str(x.item())
            if x.size == 1:
                return str(x.reshape(-1)[0])
        return str(x)
    except Exception:
        return default


# lê do npz; se não existir, assume "FFFF"
cp_label_online = "FFFF"
if "cp_label_normal" in model.files:
    cp_label_online = _as_scalar_str(model["cp_label_normal"], default="FFFF")
else:
    cp_label_online = "FFFF"


# =====================================================
# 2) FUNÇÕES ONLINE: R_tower + HI_CP + healthZ + sensores
# =====================================================

def health_I_CP(I_CP, I_tot, alpha_ref, tol=0.05):
    """
    HI_CP baseado na fração de corrente:
      alpha_k = I_CP[k]/I_tot
      HI_CP = 1/(1 + |alpha - alpha_ref|/tol)
    """
    I_tot = max(float(I_tot), 1e-12)
    alpha = np.asarray(I_CP, dtype=float) / I_tot
    return 1.0 / (1.0 + np.abs(alpha - alpha_ref) / tol)


def health_Z_residual(V_tower, I_hat, Z, tol_rel=0.05):
    """
    Resíduo por eletrodo via Z:
      V_model = Z @ I_hat
      rZ = V_model - V_tower
      healthZ = 1/(1 + |rZ|/(tol_rel*|Vt|))
    """
    Vt = float(V_tower)
    Vtol = tol_rel * abs(Vt) + 1e-12
    I_hat = np.asarray(I_hat, dtype=float).reshape(8)

    V_model = Z @ I_hat
    rZ = V_model - Vt
    healthZ = 1.0 / (1.0 + np.abs(rZ) / Vtol)
    return V_model, rZ, healthZ


def sensor_residuals(V_sens, I_hat, T, tol_rel=0.05):
    """
    Consistência dos sensores V0..V4:
      V_pred = T @ I_hat
      rS = V_sens - V_pred
      healthS = 1/(1 + |rS|/(tol_rel*scale))
    """
    V_sens = np.asarray(V_sens, dtype=float).reshape(5)
    I_hat = np.asarray(I_hat, dtype=float).reshape(8)

    V_pred = T @ I_hat
    rS = V_sens - V_pred

    scale = float(np.mean(np.abs(V_sens))) + 1e-12
    Vtol = tol_rel * scale + 1e-12

    healthS = 1.0 / (1.0 + np.abs(rS) / Vtol)
    return V_pred, rS, healthS


def grounding_inferidor(V_sens, I_CP, tol_alpha=0.05, tolZ_rel=0.05):
    """
    Entrada:
      V_sens (5,), I_CP (4,)
    Saída:
      V_tower, I_tot, R_tower,
      I_F (4,), I_hat (8,),
      HI_CP (4,),
      V_model (8,), rZ (8,), healthZ (8,)
    """
    V_sens = np.asarray(V_sens, dtype=float).reshape(-1)
    I_CP = np.asarray(I_CP, dtype=float).reshape(-1)

    if V_sens.size != 5:
        raise ValueError("V_sens deve ter 5 elementos (V0..V4)")
    if I_CP.size != 4:
        raise ValueError("I_CP deve ter 4 elementos (CA..CD)")

    # (i) V_tower local
    X = np.hstack([V_sens, I_CP])
    V_tower = float(X @ a_vec)

    # (ii) estima I_F via LS
    r = V_sens - (T_CP @ I_CP)
    I_F, *_ = np.linalg.lstsq(T_F, r, rcond=None)

    # (iii) I_hat e métricas globais
    I_hat = np.hstack([I_F, I_CP])
    I_tot = float(np.sum(np.abs(I_hat)))
    I_tot = max(I_tot, 1e-12)

    R_tower = V_tower / I_tot

    # (iv) HI_CP
    HI_CP = health_I_CP(I_CP, I_tot, alpha_ref, tol=tol_alpha)

    # (v) healthZ
    V_model, rZ, healthZ = health_Z_residual(V_tower, I_hat, Z, tol_rel=tolZ_rel)

    return V_tower, I_tot, R_tower, I_F, I_hat, HI_CP, V_model, rZ, healthZ


# =====================================================
# 3) MODELO CLAMP-ON (Rat_pred) via Zloop (ONLINE: cp_label = cp_label_online)
# =====================================================

def loop_impedance_from_Z(Z, cp_label, cable_idx):
    """
    Prediz Zloop (Rat_pred) para CA..CD.
    cable_idx: 4..7  (CA..CD)
    cp_label: string 4 (F/A) - ONLINE deve ser "FFFF"
    """
    if cp_label[cable_idx - 4] != "F":
        return np.inf

    active = [0, 1, 2, 3]
    for k, ch in enumerate(cp_label):
        if ch == "F":
            active.append(4 + k)
    active = sorted(active)

    Zsub = Z[np.ix_(active, active)]

    pos = active.index(cable_idx)
    Zrest = np.delete(np.delete(Zsub, pos, axis=0), pos, axis=1)

    m = Zrest.shape[0]
    ones = np.ones((m, 1))

    M = np.block([
        [Zrest, -ones],
        [ones.T, np.zeros((1, 1))]
    ])
    rhs = np.zeros(m + 1)
    rhs[-1] = 1.0

    sol = np.linalg.solve(M, rhs)
    Veq = sol[-1]

    Zself = Z[cable_idx, cable_idx]
    return float(Zself + Veq)


def predict_Rat_all(Z, cp_label):
    Rat = np.zeros(4, dtype=float)
    for k in range(4):
        Rat[k] = loop_impedance_from_Z(Z, cp_label, 4 + k)
    return Rat


def health_Rat(Rat_meas, Rat_pred, tol_rel=0.05):
    """
    healthRat:
      - se Rat_meas é finito: HI_Rat = 1/(1 + |err|/(tol_rel*|Rat_pred|))
      - se Rat_meas = inf (loop aberto): HI_Rat = 0.0 (falha)
      - se Rat_meas = nan (não medido): HI_Rat = nan (indisponível)
    """
    Rat_meas = np.asarray(Rat_meas, dtype=float).reshape(4)
    Rat_pred = np.asarray(Rat_pred, dtype=float).reshape(4)

    out = np.full(4, np.nan, dtype=float)
    for k in range(4):
        if np.isnan(Rat_meas[k]):
            continue
        if not np.isfinite(Rat_meas[k]):
            out[k] = 0.0
            continue
        if not np.isfinite(Rat_pred[k]):
            out[k] = 0.0
            continue

        denom = tol_rel * abs(Rat_pred[k]) + 1e-12
        out[k] = 1.0 / (1.0 + abs(Rat_meas[k] - Rat_pred[k]) / denom)

    return out


# =====================================================
# 4) HI HÍBRIDO POR CONTRAPESO (ONLINE: FFFF é esperado)
# =====================================================

def combine_health_per_cp(HI_CP, HI_Rat, healthZ_cp, I_CP, w=(0.40, 0.40, 0.20)):
    """
    HI_total = w1*HI_CP + w2*HI_Rat + w3*healthZ_cp

    Regras:
    - Se I_CP[k] ~ 0 => falha (força HI_total=0 e status FAULT_OPEN)
    - Se HI_Rat[k] = 0 (Rat=inf) => falha (vale como dado disponível)
    - Se HI_Rat[k] = nan (Rat não medido) => renormaliza pesos
    """
    HI_CP = np.asarray(HI_CP, dtype=float).reshape(4)
    healthZ_cp = np.asarray(healthZ_cp, dtype=float).reshape(4)
    I_CP = np.asarray(I_CP, dtype=float).reshape(4)

    if HI_Rat is None:
        HI_Rat = np.full(4, np.nan, dtype=float)
    else:
        HI_Rat = np.asarray(HI_Rat, dtype=float).reshape(4)

    w1, w2, w3 = map(float, w)
    HI_total = np.full(4, np.nan, dtype=float)
    status = [""] * 4

    for k in range(4):
        if abs(float(I_CP[k])) < I_CP_MIN_FAULT:
            HI_total[k] = 0.0
            status[k] = "FAULT_OPEN (I_CP≈0)"
            continue

        a1 = np.isfinite(HI_CP[k])
        a3 = np.isfinite(healthZ_cp[k])

        # HI_Rat: inclui 0.0 como disponível (loop aberto)
        a2 = np.isfinite(HI_Rat[k])

        weights = np.array([w1, w2, w3], dtype=float)
        avail = np.array([a1, a2, a3], dtype=bool)

        if not np.any(avail):
            status[k] = "NO_DATA"
            continue

        # Rat não medido => renormaliza sem punição
        if np.isnan(HI_Rat[k]):
            avail[1] = False

        weights = weights * avail.astype(float)
        weights = weights / max(np.sum(weights), 1e-12)

        vals = np.array([HI_CP[k], HI_Rat[k], healthZ_cp[k]], dtype=float)
        HI_total[k] = float(np.sum(weights * np.nan_to_num(vals, nan=0.0)))

        status[k] = "OK" if HI_total[k] > TH_OK else "ATTENTION"

    return HI_total, status


def system_health_summary(HI_total, mode="min"):
    vals = []
    for k in range(4):
        if np.isfinite(HI_total[k]):
            vals.append(HI_total[k])
    if len(vals) == 0:
        return np.nan
    vals = np.array(vals, dtype=float)
    return float(np.mean(vals)) if mode == "mean" else float(np.min(vals))


# =====================================================
# 5) QUALIDADE DE MEDIÇÃO + SCORE FINAL
# =====================================================

def measurement_quality_index(healthS, healthZ, I_CP, use_rat=False):
    """
    Q_meas (0..1):
      0.5*mean(healthS) + 0.5*mean(healthZ em eletrodos todos)
    Se houver I_CP≈0 => força Q_meas baixo (baixa confiabilidade).
    """
    healthS = np.asarray(healthS, dtype=float).reshape(5)
    healthZ = np.asarray(healthZ, dtype=float).reshape(8)
    I_CP = np.asarray(I_CP, dtype=float).reshape(4)

    qS = float(np.nanmean(healthS))
    qZ = float(np.nanmean(healthZ))
    Q = 0.5 * qS + 0.5 * qZ

    if use_rat:
        Q = min(1.0, Q + 0.05)

    if np.any(np.abs(I_CP) < I_CP_MIN_FAULT):
        Q = min(Q, 0.30)

    return float(np.clip(Q, 0.0, 1.0))


def system_severity(HI_system_min, Q_meas, I_CP,
                    th_warn=0.40, th_crit=0.25,
                    q_warn=0.55, q_crit=0.40):
    """
    CRITICAL se:
      - algum I_CP≈0 (abertura/falha)
      - HI_sys < th_crit
      - Q_meas < q_crit
    """
    I_CP = np.asarray(I_CP, dtype=float).reshape(4)

    if np.any(np.abs(I_CP) < I_CP_MIN_FAULT):
        return "CRITICAL", "contrapeso com corrente ~0 (abertura/desconexão ou falha de medição)"

    HI = float(HI_system_min) if np.isfinite(HI_system_min) else np.nan
    Q = float(Q_meas) if np.isfinite(Q_meas) else 0.0

    if (np.isfinite(HI) and HI < th_crit) or (Q < q_crit):
        return "CRITICAL", "risco alto de degradação e/ou medição pouco confiável"
    if (np.isfinite(HI) and HI < th_warn) or (Q < q_warn):
        return "WARNING", "atenção: degradação moderada ou consistência parcial das medições"
    return "NORMAL", "condição estável com consistência física adequada"


def short_action_recommendation(severity):
    if severity == "CRITICAL":
        return ("Inspeção imediata: verificar continuidade dos contrapesos e conexões, "
                "repetir clamp-on e checar sensores.")
    if severity == "WARNING":
        return ("Reinspeção programada: repetir medições e acompanhar tendência temporal.")
    return "Sem ação imediata; manter monitoramento e registrar tendência."


# =====================================================
# 6) DIAGNÓSTICO EXPLICATIVO (ABERTURA = FALHA)
# =====================================================

def diagnose_faults(
    V_tower, R_tower, I_tot,
    I_CP, HI_CP,
    Rat_pred, Rat_meas, HI_Rat,
    healthZ, rZ,
    V_sens, V_sens_pred, rS, healthS,
    HI_total
):
    report = []
    notes = []

    report.append("Resumo global:")
    report.append(f"  V_tower={V_tower:.4f} V | I_tot={I_tot:.4f} A | R_tower={R_tower:.4f} ohm")

    # Sensores
    bad_sensors = []
    for i, hs in enumerate(healthS):
        if hs < TH_BAD:
            bad_sensors.append((i, hs, rS[i]))
    if bad_sensors:
        notes.append("⚠️ Possível problema em sensor(es) de potencial:")
        for (i, hs, rr) in bad_sensors:
            notes.append(f"   - V{i}: healthS={hs:.3f} | residual={rr:+.5f} V")

    # Contrapesos
    report.append("\nDiagnóstico contrapesos (operação normal = FFFF):")
    cp_names = ["CA", "CB", "CC", "CD"]

    for k, name in enumerate(cp_names):
        if abs(float(I_CP[k])) < I_CP_MIN_FAULT:
            report.append(f"  {name}: FALHA CRÍTICA (I_CP≈0) -> possível cabo desconectado/rompido ou erro de medição")
            continue

        if Rat_meas is not None and not np.isnan(Rat_meas[k]) and (not np.isfinite(Rat_meas[k])):
            report.append(f"  {name}: FALHA CRÍTICA (Rat_meas=inf) -> loop aberto detectado pelo clamp-on")
            continue

        ht = HI_total[k]
        if np.isfinite(ht) and ht < TH_BAD:
            report.append(f"  {name}: SUSPEITA FORTE (HI_TOTAL={ht:.3f})")
        elif np.isfinite(ht) and ht < TH_OK:
            report.append(f"  {name}: ATTENTION (HI_TOTAL={ht:.3f})")
        else:
            report.append(f"  {name}: OK (HI_TOTAL={ht:.3f})")

    # Inconsistência global via Z
    if float(np.mean(healthZ < TH_BAD)) > 0.5:
        notes.append("⚠️ Inconsistência global alta via Z (muitos eletrodos com healthZ baixo).")
        notes.append("   Possíveis causas: mudança de resistividade do solo, modelo Z desatualizado, erro de medição ou V_tower impreciso.")

    report.append("\nNotas e recomendações:")
    if notes:
        report.extend(["  " + n for n in notes])
    else:
        report.append("  Sem anomalias críticas adicionais detectadas.")

    return "\n".join(report)


# =====================================================
# 7) >>> MEDIÇÃO ONLINE (COLE AQUI) <<<
# =====================================================

# Potenciais dos sensores (V0..V4)
V_sens_new = np.array([0.154, 0.192, 0.158, 0.125, 0.165])

# Correntes medidas nos contrapesos (CA..CD)
I_CP_new   = np.array([0.000, 0.061, 0.075, 0.1453])

# Clamp-on medido agora (OPCIONAL):
# - Use np.nan se NÃO mediu
# - Use np.inf se mediu e o loop está aberto (falha)
USE_RAT_ONLINE = True
Rat_meas_online = np.array([np.inf, 6.630, 5.930, 4.060], dtype=float)


# =====================================================
# 8) PROCESSAMENTO ONLINE
# =====================================================

Vt, It, Rt, IF, I_hat, HI_CP, V_model, rZ, healthZ = grounding_inferidor(
    V_sens_new, I_CP_new,
    tol_alpha=0.05,
    tolZ_rel=0.05
)

V_sens_pred, rS, healthS = sensor_residuals(V_sens_new, I_hat, T, tol_rel=0.05)

# Rat previsto (sempre usando cp_label_online vindo do npz)
Rat_pred = predict_Rat_all(Z, cp_label_online)

HI_Rat = None
Rat_used = None
if USE_RAT_ONLINE:
    Rat_used = Rat_meas_online
    HI_Rat = health_Rat(Rat_used, Rat_pred, tol_rel=0.05)

healthZ_cp = healthZ[4:8]

HI_total, status_cp = combine_health_per_cp(
    HI_CP=HI_CP,
    HI_Rat=HI_Rat,
    healthZ_cp=healthZ_cp,
    I_CP=I_CP_new,
    w=WEIGHTS
)

HI_system_min = system_health_summary(HI_total, mode="min")
HI_system_avg = system_health_summary(HI_total, mode="mean")

Q_meas = measurement_quality_index(
    healthS=healthS,
    healthZ=healthZ,
    I_CP=I_CP_new,
    use_rat=USE_RAT_ONLINE
)

severity, sev_expl = system_severity(
    HI_system_min=HI_system_min,
    Q_meas=Q_meas,
    I_CP=I_CP_new
)

action = short_action_recommendation(severity)

diagnosis_text = diagnose_faults(
    V_tower=Vt, R_tower=Rt, I_tot=It,
    I_CP=I_CP_new, HI_CP=HI_CP,
    Rat_pred=Rat_pred, Rat_meas=Rat_used, HI_Rat=HI_Rat,
    healthZ=healthZ, rZ=rZ,
    V_sens=V_sens_new, V_sens_pred=V_sens_pred, rS=rS, healthS=healthS,
    HI_total=HI_total
)


# =====================================================
# 9) PRINTS (SAÍDA)
# =====================================================

print("\n=== ONLINE ESTIMATION (NORMAL EXPECTED = cp_label_normal from NPZ) ===")
print(f"cp_label_normal (npz) = {cp_label_online}")
print(f"V_tower = {Vt:.6f} V")
print(f"I_tot   = {It:.6f} A")
print(f"R_tower = {Rt:.6f} ohm\n")

print("Foundation currents (estimated):")
for n, v in zip(electrodes[0:4], IF):
    print(f"  {n}: {v:.6f} A")

print("\nSensors consistency (V0..V4):")
for i in range(5):
    st = "OK" if healthS[i] > TH_OK else "ATTENTION"
    print(f"  V{i}: meas={V_sens_new[i]:.5f} | pred={V_sens_pred[i]:.5f} | r={rS[i]:+.5f} | healthS={healthS[i]:.3f} -> {st}")

print("\nClamp-on predicted loop resistances (Rat_pred):")
for name, rp in zip(["CA","CB","CC","CD"], Rat_pred):
    print(f"  {name}: Rat_pred = {rp:.4f} ohm")

if USE_RAT_ONLINE:
    print("\nClamp-on measured (Rat_meas):")
    for name, rm in zip(["CA","CB","CC","CD"], Rat_meas_online):
        if np.isnan(rm):
            print(f"  {name}: Rat_meas = NaN (not measured)")
        elif np.isfinite(rm):
            print(f"  {name}: Rat_meas = {rm:.4f} ohm")
        else:
            print(f"  {name}: Rat_meas = inf (open-loop FAULT)")

print("\nCounterpoise health summary (CA..CD):")
for k, name in enumerate(["CA","CB","CC","CD"]):
    hz = float(healthZ_cp[k])
    hr = np.nan
    if HI_Rat is not None:
        hr = HI_Rat[k]
    ht = HI_total[k]
    st = status_cp[k]
    print(f"  {name}: I_CP={I_CP_new[k]:.6f} A | HI_CP={HI_CP[k]:.3f} | healthZ_CP={hz:.3f} | HI_Rat={hr} | HI_TOTAL={ht} -> {st}")

print("\n=== SYSTEM HEALTH SUMMARY ===")
print(f"HI_system (min over CP)  = {HI_system_min:.3f}")
print(f"HI_system (mean over CP) = {HI_system_avg:.3f}")

print("\n=== FINAL SYSTEM SCORE ===")
print(f"Q_meas  = {Q_meas:.3f}  (0..1)")
print(f"STATUS  = {severity}  -> {sev_expl}")
print(f"ACTION  = {action}")

print("\n=== DIAGNOSTIC REPORT ===")
print(diagnosis_text)
