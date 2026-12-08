"""Mesure du défaut « une tranche rouvre une ligne sur un titre déjà radié » pour f-271 (test 2021-2026).

Une tranche d'exécution décide avec le contexte de la formation : un titre radié entre la formation et la tranche peut
y garder un poids. Le moteur le détient alors un jour et le solde avec son rendement de sortie, une seconde fois.
`exclure_radies` met ce poids à zéro. La valeur par défaut du moteur ne change pas : T71 reste reproductible.

    PYTHONPATH=src uv run --with skfolio==1.8.1 python -m kit.radiees_tranches
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from . import f04 as F4
from . import moteur_rythmes as MR
from . import pipeline_modeles as PM
from . import rapport as RP
from . import skfolio_f132 as SK


def simuler(exclure: bool) -> tuple[dict, dict, list]:
    """f-271 sur le test, avec ou sans l'interdiction de rouvrir une ligne radiée."""
    pp, _ = F4.charger_parametres(C.PARAMETRES_F04_271)
    livre = SK.avec_crochet(PM.preparer("f-271", "test"), SK.BUDGET, pp, [])
    livre["exclure_radies"] = exclure
    poches, _ = SK.poches("test", livre, SK.cibler_avec_repli([]))
    lignes: list = []
    res = MR.simuler(livre, poches, pp, C.ParamsCouts(), nom=SK.BUDGET, fin=F4.PERIODES["test"][1],
                     rendement_total=True, lignes=lignes)
    return res, livre, lignes


def main() -> None:
    lignes_out = []
    for nom, exclure in (("moteur", False), ("sans_reouverture", True)):
        res, _, _ = simuler(exclure)
        j = res["jour"]
        s = RP.stats_serie(j["r_net"], j)
        lignes_out.append({"variante": nom, "IR_net": s["ir"], "valeur_finale_Md$": float(j["nav"].iloc[-1] / 1e9),
                           "brut_max_%": 100 * float(j["brut"].max()), "lignes_radiees_tenues": int(j["n_radies"].sum())})
    t = pd.DataFrame(lignes_out)
    print(t.to_string(index=False))
    t.to_csv(C.SORTIES / "radiations_f271" / "reouverture.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
