"""Tests de fuite (section 8.1, point 3) et contrôle des contraintes dures.

Chaque jointure passe par une assertion : la date maximale côté information
doit précéder la date de formation. Les contraintes du mandat sont vérifiées
par du code après construction du livre, jamais par une consigne.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


class Violation(AssertionError):
    pass


def verifier_decoupage(eom_train, eom_val, eom_test, d: dict) -> None:
    """La dernière cible vue à l'entraînement ou en validation est réalisée avant le test."""
    fin_cible_train = (pd.Series(eom_train).max() + pd.offsets.MonthEnd(1))
    fin_cible_val = (pd.Series(eom_val).max() + pd.offsets.MonthEnd(1))
    premier_test = pd.Series(eom_test).min()
    if not fin_cible_train <= pd.Timestamp(d["train_fin"]):
        raise Violation(f"cible d'entraînement après {d['train_fin']}")
    if not fin_cible_train < pd.Timestamp(d["val_debut"]):
        raise Violation("entraînement et validation se chevauchent")
    if not fin_cible_val <= premier_test:
        raise Violation(f"une cible de validation ({fin_cible_val:%Y-%m}) est réalisée après la première formation de test")


def verifier_information(date_info, date_formation, quoi: str) -> None:
    """Information datée t : utilisable au plus tôt à la clôture de t+1 (section 7)."""
    di = pd.to_datetime(pd.Series(date_info)).max()
    df = pd.Timestamp(date_formation)
    if not di < df:
        raise Violation(f"{quoi} : information datée {di:%Y-%m-%d} utilisée pour un livre formé le {df:%Y-%m-%d}")


def verifier_rendement_gagne(date_formation, premier_jour_gagne) -> None:
    """Un livre formé à la clôture de t+1 gagne d'abord le rendement de t+2."""
    if not pd.Timestamp(premier_jour_gagne) > pd.Timestamp(date_formation):
        raise Violation("le livre gagne un rendement déjà utilisé par son signal")


def expositions_livre(w: np.ndarray, ctx: dict) -> dict:
    """Net, bêta ex ante et expositions de style d'un livre, avec les données de sa formation."""
    from .attribution import STYLES
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    out = {"net": float(w.sum()), "beta": float(w @ b)}
    out.update({s: float(w @ ctx["styles"][:, k]) for k, s in enumerate(STYLES)})
    return out


def verifier_neutralite(w: np.ndarray, ctx: dict, neutralite: str, quand, tol: float = C.TOLERANCE_NEUTRALITE) -> dict:
    """La neutralité choisie tient à la formation, à `tol` près. Lève Violation sinon."""
    from .attribution import STYLES
    e = expositions_livre(w, ctx)
    cles = {"dollar": ["net"], "beta": ["beta"], "facteurs": ["beta", *STYLES]}[neutralite]
    ecarts = [f"{k} {e[k]:+.3f}" for k in cles if abs(e[k]) > tol]
    if ecarts:
        raise Violation(f"{pd.Timestamp(quand):%Y-%m-%d} : neutralité {neutralite} rompue ({', '.join(ecarts)}, tolérance {tol})")
    return e


def verifier_livre(w: np.ndarray, me_formation: np.ndarray, quand, m=C.MANDAT) -> dict:
    """Contraintes dures du mandat, à la formation. Lève Violation au premier écart."""
    tenu = w != 0
    n = int(tenu.sum())
    brut = float(np.abs(w).sum())
    net = float(w.sum())
    wmax = float(np.abs(w).max()) if n else 0.0
    shorts = w < 0
    me_min_short = float(np.nanmin(me_formation[shorts])) if shorts.any() else np.inf
    erreurs = []
    if not m.n_min <= n <= m.n_max:
        erreurs.append(f"{n} lignes (bornes {m.n_min}-{m.n_max})")
    if brut > m.brut_max + 1e-9:
        erreurs.append(f"brut {brut:.4f} > {m.brut_max}")
    if not m.net_min - 1e-9 <= net <= m.net_max + 1e-9:
        erreurs.append(f"net {net:.4f} hors [{m.net_min}, {m.net_max}]")
    if wmax > m.poids_max + 1e-9:
        erreurs.append(f"ligne de {wmax:.4f} > {m.poids_max}")
    if shorts.any() and (np.isnan(me_formation[shorts]).any() or me_min_short < m.plancher_short_me):
        erreurs.append(f"short sous le plancher de capitalisation ({me_min_short:.0f} M$)")
    if erreurs:
        raise Violation(f"{pd.Timestamp(quand):%Y-%m-%d} : " + " ; ".join(erreurs))
    return {"n": n, "brut": brut, "net": net, "wmax": wmax, "me_min_short": me_min_short}
