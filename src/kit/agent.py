"""Où brancher un agent dans la couche risque, et le contrefactuel règle fixe (section 5.3).

Le crochet reçoit, à chaque date de formation, le livre proposé par la règle de
base, le livre courant (poids dérivés) et le contexte point-in-time. Il renvoie
un livre ajusté et une raison. Ensuite le code vérifie les contraintes dures
(controles.verifier_livre) : l'agent propose, le code tranche.

Deux crochets ici :
- `triage_regle_fixe` : règle déterministe de tri des ordres (section 5.1,
  point 4). C'est le contrefactuel contre lequel un agent doit être mesuré ;
- `CrochetLLM` : squelette d'un agent appelé seulement sur exception, avec
  journal des entrées et cache des réponses. Il n'appelle aucun modèle : à
  compléter à la finale.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import config as C


def triage_regle_fixe(seuil: float = 0.002):
    """Garde le poids courant quand l'ordre est plus petit que `seuil` (fraction de VL)
    et que la ligne reste du même côté ; puis remet chaque jambe à sa taille cible."""

    def crochet(date, w_cible, w_actuel, ctx, info):
        dw = w_cible - w_actuel
        petit = (np.abs(dw) < seuil) & (np.sign(w_cible) == np.sign(w_actuel)) & (w_cible != 0)
        w = np.where(petit, w_actuel, w_cible)
        for cote, taille in [(w > 0, info["jambe_long"]), (w < 0, -info["jambe_short"])]:
            s = w[cote].sum()
            if s != 0:
                w[cote] *= taille / s
        w = np.clip(w, -C.MANDAT.poids_max, C.MANDAT.poids_max)
        return w, f"triage : {int(petit.sum())} ordres sous {seuil:.2%} de VL laissés de côté"

    return crochet


class CrochetLLM:
    """Squelette : déclencheur sur exception, journal, cache par empreinte des entrées.

    Règles de la section 5.3 déjà en place :
    - appel seulement si `declencheur` est vrai (contrainte proche de sa borne,
      perte inexpliquée, contexte qui change) ; sinon la règle fixe s'applique ;
    - chaque appel est journalisé avec sa date de formation ;
    - la réponse est mise en cache sous l'empreinte de ses entrées, pour que le
      backtest se rejoue à l'identique ;
    - aucune donnée postérieure à la date de formation dans `entrees`.
    """

    def __init__(self, dossier: Path = C.SORTIES / "agent", repli=None):
        self.dossier = Path(dossier)
        self.dossier.mkdir(parents=True, exist_ok=True)
        self.repli = repli or triage_regle_fixe()

    def declencheur(self, date, w_cible, w_actuel, ctx, info) -> bool:
        # Exemple : bêta ex ante du livre loin de zéro, ou jambe incomplète.
        return abs(info["beta_ex_ante_livre"]) > 0.3 or info["n_long"] < 150 or info["n_short"] < 150

    def entrees(self, date, w_cible, w_actuel, ctx, info) -> dict:
        """Ce que l'agent voit : rien qui soit daté après `date`."""
        return {"date_formation": str(date.date()), "info": info,
                "lignes_proposees": int((w_cible != 0).sum())}

    def appeler_modele(self, entrees: dict) -> dict:
        raise NotImplementedError("brancher ici l'appel au modèle (avec sa date de coupure déclarée)")

    def __call__(self, date, w_cible, w_actuel, ctx, info):
        if not self.declencheur(date, w_cible, w_actuel, ctx, info):
            return self.repli(date, w_cible, w_actuel, ctx, info)
        e = self.entrees(date, w_cible, w_actuel, ctx, info)
        cle = hashlib.sha256(json.dumps(e, sort_keys=True, default=str).encode()).hexdigest()[:16]
        f = self.dossier / f"{e['date_formation']}_{cle}.json"
        if f.exists():
            rep = json.loads(f.read_text())["reponse"]
        else:
            rep = self.appeler_modele(e)
            f.write_text(json.dumps({"entrees": e, "reponse": rep}, indent=1, default=str))
        # rep doit contenir des ajustements que le code applique puis vérifie
        return w_cible, rep.get("raison", "")
