"""Modèle de coûts : spread, commission, impact, emprunt des titres shortés.

Hypothèses datées d'octobre 2026 et appliquées à tout l'échantillon (section 7,
« Cost and borrow assumptions ») :
- coût d'un ordre de montant Q dans un titre i, en fraction de Q :
      commission + demi_spread(groupe de taille) + coef_impact * sigma_i * sqrt(Q / ADV_i)
  sigma_i = volatilité quotidienne sur 21 jours (rvol_21d), ADV_i = volume moyen
  en dollars sur 126 jours (dolvol_126d), les deux lus dans le panel du mois
  précédant la formation ;
- emprunt : taux annuel selon le groupe de taille, couru chaque séance sur le
  notionnel short ;
- non modélisé : rappels de titres, refus de prêt (locate), écart de
  financement sur le cash des shorts, frais de rebalancement intra-séance.
Aucun paramètre de coût n'entre dans la prévision : ils ne servent qu'à la
construction et à la comptabilité.
"""
from __future__ import annotations

import numpy as np

from . import config as C

GROUPES = ["mega", "large", "small", "micro", "nano"]


def code_groupe(size_grp) -> np.ndarray:
    """size_grp texte -> code 0..4 ; inconnu -> nano (le plus cher)."""
    table = {g: i for i, g in enumerate(GROUPES)}
    return np.array([table.get(x, 4) for x in size_grp], dtype=np.int8)


def taux_par_groupe(bareme: dict) -> np.ndarray:
    return np.array([bareme[g] for g in GROUPES])


def cout_ordres(montant: np.ndarray, adv: np.ndarray, vol: np.ndarray, groupe: np.ndarray,
                pc: C.ParamsCouts) -> np.ndarray:
    """Coût en dollars de chaque ordre (montant en dollars, valeur absolue)."""
    if not pc.actif:
        return np.zeros_like(montant)
    demi = taux_par_groupe(pc.demi_spread)[groupe]
    part = np.where(adv > 0, montant / np.where(adv > 0, adv, 1.0), 1.0)
    impact = pc.coef_impact * vol * np.sqrt(part)
    return montant * (pc.commission + demi + impact)


def emprunt_quotidien(w: np.ndarray, groupe: np.ndarray, bareme: dict, actif: bool = True) -> float:
    """Frais d'emprunt d'une séance, en fraction de la valeur liquidative."""
    if not actif:
        return 0.0
    taux = taux_par_groupe(bareme)[groupe]
    return float(np.sum(np.where(w < 0, -w, 0.0) * taux) / 252.0)
