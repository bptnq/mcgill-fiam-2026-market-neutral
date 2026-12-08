"""Téléchargement de CA0029 (POS des supérettes, PDI) pour le test Demand Surprise, par le MCP de Carbon Arc.

Insight 385 « POS Spend » (sujet « Convenience Stores - Core Panel »), dépense hebdomadaire par ticker, États-Unis,
de 2019 à la fin commune des jeux (`carbon_arc_jeux.FIN`). Tout passe par `carbon_arc_jeux.telecharger` : devis gratuit
de la plateforme avant chaque lot, plafond de 100 jetons par appel, registre écrit avant l'envoi, réponse brute gardée
avant lecture. La tâche est inscrite en mémoire dans `carbon_arc_variables.TACHES` (sans toucher au fichier) pour que le
plafond de 300 jetons par jeu s'applique ; un plafond propre au test (`PLAFOND_TEST`) s'ajoute.

    CARBONARC_TOKEN=... PYTHONPATH=src uv run python -m kit.demand_surprise_ca0029 --devis-seulement
    CARBONARC_TOKEN=... PYTHONPATH=src uv run python -m kit.demand_surprise_ca0029
"""
from __future__ import annotations

import argparse
import json
import sys

from . import carbon_arc_jeux as J
from . import carbon_arc_variables as CV

TACHE = J.Tache("ca0029_pos_depense", "CA0029", 385, "2019-01-01", agregat="sum", location="us",
                question="Convenience store POS spend by ticker")
PLAFOND_TEST = 300.0      # jetons MCP réels pour ce jeu ; la consigne arrête tout au-delà de 5 000


def main() -> int:
    from .donnees import panel
    ap = argparse.ArgumentParser()
    ap.add_argument("--devis-seulement", action="store_true")
    ap.add_argument("--max-lots", type=int, default=999)
    a = ap.parse_args()
    CV.TACHES[TACHE.nom] = TACHE          # en mémoire seulement : active le plafond par jeu de `telecharger`
    p = panel()[["permno", "eom", "ticker", "me", "gics"]]
    # Le 28/10, le premier lot (29 tickers) a coûté 94,31 pour un devis de 75,04 : le prix MCP de CA0029 dépasse le devis,
    # à l'inverse de CA0056. Les lots suivants passent donc à 15 tickers, et chaque dépassement est accepté seulement
    # s'il reste sous 1,5 fois le devis et sous 100 jetons ; sinon tout s'arrête.
    from dataclasses import replace
    tache = replace(TACHE, lot_initial=15)
    for _ in range(10):
        try:
            bilan = J.telecharger(tache, p, 1, a.devis_seulement)
            break
        except J.ErreurCarbonArc as e:
            dernier = [json.loads(l) for l in open(J.dossier(TACHE) / "consommation.jsonl")][-1]
            if "supérieur au devis" not in str(e) or dernier["prix_reel"] > min(1.5 * dernier["devis_plateforme"], 100):
                raise
            print("dépassement accepté", dernier["prix_reel"], dernier["devis_plateforme"], flush=True)
            if J.bilan(TACHE)["prix_reel"] > PLAFOND_TEST:
                print("plafond du test atteint")
                return 3
    print(json.dumps(bilan), flush=True)
    if not a.devis_seulement:
        if bilan.get("prix_reel", 0) > PLAFOND_TEST:
            print("plafond du test dépassé", bilan)
            return 3
        print(J.assembler(TACHE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
