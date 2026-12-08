"""Sensibilité descriptive de f-271 aux radiations sans rendement de sortie."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import f04 as F4
from . import moteur_rythmes as MR
from . import pipeline_modeles as PM
from . import rapport as RP
from . import ridge_moyenne as RM
from . import skfolio_f132 as SK

CACHE_SOURCE = C.CACHE
SCENARIOS = {"moteur": (-0.30, 0.0), "prudente": (-1.0, 0.0), "neutre": (0.0, 0.0)}
PERIODES = ("v1718", "v1920", "test")


def relever_sorties(prep: dict, lignes: list) -> pd.DataFrame:
    """Relève les titres tenus à leur première séance après la dernière cotation."""
    observations = []
    for t, titres, poids, _ in lignes:
        radies = t > prep["derniere"][titres]
        for j, w in zip(titres[radies], poids[radies]):
            observations.append({"date": prep["dates"][t], "permno": int(prep["permnos"][j]),
                                 "sens": "long" if w > 0 else "short", "poids_abs": abs(float(w)),
                                 "rendement_panel": bool(np.isfinite(prep["sortie"][j]))})
    return pd.DataFrame(observations)


def simuler_periode(periode: str) -> tuple[dict, pd.DataFrame]:
    """Rejoue les trois sorties sur le même score et le même calendrier f-271."""
    prep = PM.preparer("f-271", periode)
    pp = SK.parametres()
    resultats = {}
    sorties = None
    for nom, taux in SCENARIOS.items():
        livre = SK.avec_crochet({**prep, "sortie_sans_ret": taux,
                                 "exclure_radies": PM.EXCLURE_RADIES_F271}, SK.BUDGET, pp, [])
        poches, _ = SK.poches(periode, livre, SK.cibler_avec_repli([]))
        lignes = [] if nom == "moteur" else None
        res = MR.simuler(livre, poches, pp, C.ParamsCouts(), nom=SK.BUDGET,
                         fin=F4.PERIODES[periode][1], rendement_total=True, lignes=lignes)
        resultats[nom] = res["jour"]
        if nom == "moteur":
            archive = pd.read_csv(C.SORTIES / "rendu_f271" / f"serie_{periode}.csv")
            if not np.allclose(res["jour"]["nav"].to_numpy(), archive["nav"].to_numpy(), rtol=1e-12):
                raise AssertionError(f"f-271 {periode} : VL différente du rendu corrigé")
            sorties = relever_sorties(prep, lignes)
    return resultats, sorties


def synthese(jours: pd.DataFrame, sorties: pd.DataFrame, periode: str, scenario: str) -> dict:
    """Calcule les mesures du rapport et les effectifs de radiations."""
    stats = RP.stats_serie(jours["r_net"], jours)
    longs = sorties["sens"] == "long"
    panel = sorties["rendement_panel"]
    return {"periode": periode, "hypothese": scenario,
            "ir_net": stats["ir"], "rendement_annuel_net": stats["tcac"],
            "vl_finale_mds": stats["fin"], "radiations_long": int(longs.sum()),
            "radiations_short": int((~longs).sum()),
            "avec_rendement_panel": int(panel.sum()),
            "sans_rendement_panel": int((~panel).sum()),
            "sans_panel_long": int((longs & ~panel).sum()),
            "sans_panel_short": int((~longs & ~panel).sum()),
            "poids_moyen_abs": sorties["poids_abs"].mean(),
            "poids_moyen_sans_panel": sorties.loc[~sorties["rendement_panel"], "poids_abs"].mean()}


def executer() -> pd.DataFrame:
    """Écrit le tableau des trois conventions pour le test et 2017-2020."""
    C.CACHE = CACHE_SOURCE
    RM.CACHE = CACHE_SOURCE / "ridge_moyenne"
    SK.CACHE = CACHE_SOURCE / "skfolio_f132"
    blocs = {p: simuler_periode(p) for p in PERIODES}
    sortie = C.SORTIES / "radiations_f271"
    sortie.mkdir(parents=True, exist_ok=True)
    lignes = []
    for periode, (jours, radies) in blocs.items():
        for nom, serie in jours.items():
            lignes.append(synthese(serie, radies, periode, nom))
    radies = pd.concat([blocs[p][1] for p in ("v1718", "v1920")], ignore_index=True)
    for nom in SCENARIOS:
        jours = pd.concat([blocs[p][0][nom] for p in ("v1718", "v1920")])
        lignes.append(synthese(jours, radies, "2017-2020", nom))
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(sortie / "sensibilite.csv", index=False, float_format="%.9f")
    return tableau


if __name__ == "__main__":
    print(executer().to_string(index=False))
