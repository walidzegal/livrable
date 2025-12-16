
# -*- coding: utf-8 -*-
"""
QuAnCO + NOMAD sur uc.json
--------------------------
- QuAnCO fournit x0 (coût pénalisé)
- NOMAD optimise le coût UC RÉEL (sans pénalité)
- Faisabilité assurée par repair_dispatch + pénalités bornes/demande
"""

import json
import numpy as np
import PyNomad
import time

# ============================================================
# PARAMÈTRES GLOBAUX
# ============================================================
FEAS_TOL = 1e-6
LAMBDA_DEMAND = 1e4
LAMBDA_BOUNDS = 1e6

MAX_BB_EVAL = 80

# ============================================================
# QuAnCO SIMPLE
# ============================================================
class QuAnCO:
    def __init__(self, f_grad_hess, x0, r0, rmax, M=2.0, seed=42):
        self.f_grad_hess = f_grad_hess
        self.x = np.array(x0, dtype=float)
        self.r = np.array(r0, dtype=float)
        self.rmax = np.array(rmax, dtype=float)
        self.M = float(M)
        self.seed = int(seed)

    def run(self, max_iter=20):
        np.random.seed(self.seed)
        f_old, grad, hess = self.f_grad_hess(self.x)

        for _ in range(int(max_iter)):
            # mouvement aléatoire borné par le rayon courant
            x_trial = self.x + self.r * np.random.uniform(-1.0, 1.0, len(self.x))
            f_trial, grad_t, hess_t = self.f_grad_hess(x_trial)

            if f_trial < f_old:
                self.x = x_trial
                f_old = f_trial
                self.r = np.minimum(self.r * self.M, self.rmax)
            else:
                self.r = self.r / self.M

        return self.x, f_old

# ============================================================
# OUTILS UC
# ============================================================
def repair_dispatch(X, Pmin, Pmax, demande):
    """
    Ramène X dans [Pmin, Pmax] et tente d'atteindre la demande par
    une répartition proportionnelle au slack.
    """
    T, N = X.shape
    X = np.clip(X, Pmin, Pmax)

    for t in range(T):
        target = demande[t]
        smin = float(Pmin[t].sum())
        smax = float(Pmax[t].sum())
        # Demande infaisable (en dehors de la somme des bornes): on ne touche pas
        if target < smin or target > smax:
            continue

        for _ in range(50):
            err = target - float(X[t].sum())
            if abs(err) < FEAS_TOL:
                break

            if err > 0.0:
                slack = Pmax[t] - X[t]  # capacité disponible à la hausse
            else:
                slack = X[t] - Pmin[t]  # marge disponible à la baisse

            tot = float(slack.sum())
            if tot < FEAS_TOL:
                break

            X[t] += err * slack / tot
            X[t] = np.clip(X[t], Pmin[t], Pmax[t])

    return X

def objective_uc(X):
    """
    Coût quadratique simple par unité et par pas de temps,
    avec terme constant c par groupe.
    """
    a = 1e-3
    b = 8.0
    c = 50.0
    return float(np.sum(a * X * X + b * X) + X.shape[0] * X.shape[1] * c)

def constraints_pb(X, Pmin, Pmax, demande):
    """
    Renvoie deux mesures de pénalité :
    - pb_bounds : violation max des bornes (>= 0 si violation, 0 sinon)
    - pb_demand : écart max à la demande par pas de temps
    """
    pb_bounds = max(float(np.max(Pmin - X)), float(np.max(X - Pmax)), 0.0)
    pb_demand = float(np.max(np.abs(X.sum(axis=1) - demande)))
    return pb_bounds, pb_demand

# ============================================================
# LECTURE UC.JSON
# ============================================================
with open("uc.json", "r", encoding="utf-8") as f:
    data = json.load(f)

zones = data["zones"]

# ============================================================
# BOUCLE PAR ZONE
# ============================================================
cout_total = 0.0
t0 = time.time()

for zone in zones:
    zone_id = zone["zone_id"]

    # Récupération de tous les groupes de la zone
    groupes = []
    for c in zone["centrales"].values():
        groupes.extend(c["groupes"])

    T = len(zone["demande"])
    N = len(groupes)
    demande = np.array([d["valeur"] for d in zone["demande"]], dtype=float)

    # Matrices Pmin/Pmax (constants par groupe ici)
    Pmin = np.zeros((T, N), dtype=float)
    Pmax = np.zeros((T, N), dtype=float)
    for i, g in enumerate(groupes):
        for t in range(T):
            Pmin[t, i] = float(g["pmin"])
            Pmax[t, i] = float(g["pmax"])

    # x0 faisable en moyenne puis réparé
    X0_guess = np.tile((demande / max(N, 1))[:, None], (1, N))
    X0 = repair_dispatch(X0_guess, Pmin, Pmax, demande)
    x0 = X0.ravel()

    # --------------------------------------------------------
    # QuAnCO (fonction pénalisée)
    # --------------------------------------------------------
    def f_grad_hess(x):
        X = x.reshape(T, N)

        # Coût de base
        cost = objective_uc(X)

        # Gradient du coût quadratique: d/dX (a*X^2 + b*X) = 2a*X + b
        a = 1e-3
        b = 8.0
        grad = (2.0 * a * X + b).ravel()

        # Pénalité demande: 0.5 * L * (sum_i X_ti - d_t)^2
        # -> gradient: L * (sum_i X_ti - d_t) * 1_i
        for t in range(T):
            diff = float(X[t].sum() - demande[t])
            cost += 0.5 * LAMBDA_DEMAND * diff * diff
            grad[t * N:(t + 1) * N] += LAMBDA_DEMAND * diff

        # Pénalités de bornes (quadratiques), avec gradient piècewise
        for t in range(T):
            for i in range(N):
                xi = X[t, i]
                if xi < Pmin[t, i]:
                    viol = Pmin[t, i] - xi
                    cost += 0.5 * LAMBDA_BOUNDS * viol * viol
                    grad[t * N + i] += -LAMBDA_BOUNDS * viol  # d/dx (0.5 * L * (pmin - x)^2)
                elif xi > Pmax[t, i]:
                    viol = xi - Pmax[t, i]
                    cost += 0.5 * LAMBDA_BOUNDS * viol * viol
                    grad[t * N + i] += LAMBDA_BOUNDS * viol   # d/dx (0.5 * L * (x - pmax)^2)

        # Hessien: QuAnCO ne l'utilise pas; identité faible pour compatibilité
        H = np.eye(len(x)) * 1e-3

        return float(cost), grad.astype(float), H.astype(float)

    # Rayon initial: proportion de l'amplitude (Pmax - Pmin)
    r0 = 0.1 * (Pmax - Pmin).ravel()
    rmax = (Pmax - Pmin).ravel()

    quanco = QuAnCO(f_grad_hess, x0, r0=r0, rmax=rmax)
    xq, _ = quanco.run()
    Xq = repair_dispatch(xq.reshape(T, N), Pmin, Pmax, demande)

    # --------------------------------------------------------
    # NOMAD BLACKBOX (optimisation du vrai coût sous réparations)
    # --------------------------------------------------------
    best_feas = {"cost": np.inf}

    def bb(x):
        x = np.array(x, dtype=float)
        X = repair_dispatch(x.reshape(T, N), Pmin, Pmax, demande)
        pb1, pb2 = constraints_pb(X, Pmin, Pmax, demande)
        cost = objective_uc(X)
        # Accepter seulement si réparé et (quasi-)faisable
        if pb1 < FEAS_TOL and pb2 < FEAS_TOL:
            if cost < best_feas["cost"]:
                best_feas["cost"] = float(cost)
            return float(cost)
        # Coût très grand sinon (élimine les points non faisables)
        return float(1e20)

    params = [
        f"DIMENSION {T * N}",
        "BB_OUTPUT_TYPE OBJ",
        f"MAX_BB_EVAL {MAX_BB_EVAL}",
        "DISPLAY_DEGREE 1",
    ]

    lb = Pmin.ravel().tolist()
    ub = Pmax.ravel().tolist()

    # Lancement NOMAD
    PyNomad.optimize(bb, Xq.ravel().tolist(), lb, ub, params)

    cout_zone = best_feas["cost"]
    if not np.isfinite(cout_zone):
        # Si NOMAD n'a pas trouvé de point faisable, prendre le point réparé QuAnCO
        cout_zone = objective_uc(Xq)

    cout_total += cout_zone
    print(f"Zone {zone_id} | coût UC = {cout_zone:.2f}")

# ============================================================
# RÉSUMÉ GLOBAL
# ============================================================
t1 = time.time()
print("\n==============================")
print("RÉSUMÉ GLOBAL UC + QuAnCO + NOMAD")
print("==============================")
print(f"Zones traitées : {len(zones)}")
print(f"Coût total (sans pénalité) : {cout_total:,.2f}")
print(f"Temps total : {t1 - t0:.2f} s")
