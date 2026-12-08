"""Variante plus dure des radiations de f-271 : un short radié sans rendement de sortie subit une OPA à 30 % de prime.

Complète `kit.radiations_f271`, dont la convention prudente laisse ces shorts à 0 %. Le moteur et la variante tournent
dans la même exécution : l'écart est donc indépendant du cache local, et les niveaux se lisent sur la machine qui porte
les archives T71.

    PYTHONPATH=src uv run --with skfolio==1.8.1 python -m kit.radiations_opa
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from . import radiations_f271 as RF

SCENARIOS = {"moteur": (-0.30, 0.0), "prudente_opa": (-1.0, 0.30)}


def executer(periode: str = "test") -> pd.DataFrame:
    """IR net, rendement et VL finale du moteur et de la variante, avec l'écart entre les deux."""
    from . import f04 as F4
    from . import moteur_rythmes as MR
    from . import pipeline_modeles as PM
    from . import skfolio_f132 as SK

    prep = PM.preparer("f-271", periode)
    pp = SK.parametres()
    lignes = []
    for nom, taux in SCENARIOS.items():
        livre = SK.avec_crochet({**prep, "sortie_sans_ret": taux,
                                 "exclure_radies": PM.EXCLURE_RADIES_F271}, SK.BUDGET, pp, [])
        poches, _ = SK.poches(periode, livre, SK.cibler_avec_repli([]))
        res = MR.simuler(livre, poches, pp, C.ParamsCouts(), nom=SK.BUDGET, fin=F4.PERIODES[periode][1],
                         rendement_total=True)
        lignes.append(RF.RP.stats_serie(res["jour"]["r_net"], res["jour"]) | {"hypothese": nom})
    t = pd.DataFrame(lignes)[["hypothese", "ir", "tcac", "fin"]]
    t.columns = ["hypothese", "ir_net", "rendement_annuel_net", "vl_finale_mds"]
    t["ecart_ir_vs_moteur"] = t["ir_net"] - t["ir_net"].iloc[0]
    t["ecart_vl_vs_moteur_mds"] = t["vl_finale_mds"] - t["vl_finale_mds"].iloc[0]
    return t


if __name__ == "__main__":
    sortie = C.SORTIES / "radiations_f271"
    sortie.mkdir(parents=True, exist_ok=True)
    tableau = executer()
    tableau.to_csv(sortie / "sensibilite_opa.csv", index=False, float_format="%.9f")
    print(tableau.to_string(index=False))
