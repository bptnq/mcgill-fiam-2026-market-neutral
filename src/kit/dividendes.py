"""Compare F03 avec et sans le rendement mensuel total du panel."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import donnees as D
from . import rapport as RP
from . import secteur_risque as SR


def constat_donnees() -> dict:
    """Compare le panel aux prix quotidiens sur 2015-2016, sans portefeuille."""
    dates, permnos, prix, _ = D.matrice_quotidienne()
    panel = D.panel()
    p = panel.loc[(panel["eom"] >= "2015-01-01") & (panel["eom"] <= "2016-12-31"),
                  ["permno", "eom", "ret", "div12m_me"]].copy()
    p["j"] = np.searchsorted(permnos, p["permno"].to_numpy())
    p = p[p["j"].to_numpy() < len(permnos)]
    p = p[permnos[p["j"].to_numpy()] == p["permno"].to_numpy()]
    morceaux = []
    for mois, g in p.groupby("eom"):
        ix = np.flatnonzero(dates.to_period("M") == mois.to_period("M"))
        if len(ix) == 0:
            continue
        j = g["j"].to_numpy()
        cumul = np.nanprod(1 + prix[ix[:, None], j].astype(float), axis=0) - 1
        ecart = g["ret"].to_numpy() - cumul
        bon = np.isfinite(ecart) & np.isfinite(g["div12m_me"].to_numpy()) & (g["div12m_me"].to_numpy() > .02)
        morceaux.extend(ecart[bon].tolist())
    return {"lignes_dividende_gt_2pct": len(morceaux),
            "ecart_mensuel_moyen_pct": float(100 * np.mean(morceaux))}


def rendement_par_jambe(res: dict, prep: dict) -> dict:
    """Écart panel/prix des titres portés, au poids du livre de prix."""
    somme = {"long": 0.0, "short": 0.0}
    exposition = {"long": 0.0, "short": 0.0}
    contribution = {"long": 0.0, "short": 0.0}
    for t, j, w, _ in res["lignes"]:
        delta = prep["R_total"][t, j].astype(float) - prep["R"][t, j].astype(float)
        delta = np.nan_to_num(delta)
        for cote, masque in (("long", w > 0), ("short", w < 0)):
            somme[cote] += float(np.sum(abs(w[masque]) * delta[masque]))
            exposition[cote] += float(np.sum(abs(w[masque])))
            contribution[cote] += float(np.sum(w[masque] * delta[masque]))
    return {f"ecart_panel_prix_{cote}_pct_an": 100 * 252 * somme[cote] / exposition[cote]
            for cote in somme} | {f"effet_pnl_{cote}_pct_vl_an": 100 * 252 * contribution[cote] / len(res["jour"])
                             for cote in somme}


def expliquer_ecart(ancien: dict, nouveau: dict, effets: dict) -> dict:
    """Sépare l'imputation directe du changement de trajectoire du livre."""
    n = len(ancien["jour"])
    direct = effets["effet_pnl_long_pct_vl_an"] + effets["effet_pnl_short_pct_vl_an"]
    observe = 100 * 252 * float((nouveau["jour"]["r_brut"] - ancien["jour"]["r_brut"]).sum()) / n
    return {"effet_direct_pct_vl_an": direct,
            "effet_trajectoire_pct_vl_an": observe - direct,
            "ecart_rendement_observe_pct_an": observe}


def dividendes_historiques(res: dict) -> dict:
    """Rendement du dividende sur douze mois connu à chaque formation."""
    p = D.panel()[["permno", "eom", "div12m_me"]]
    pos = res["positions"].copy()
    pos["eom"] = (pos["date"].dt.to_period("M") - 1).dt.to_timestamp("M")
    lignes = pos.merge(p, on=["permno", "eom"], how="left")
    out = {}
    for cote, masque in (("long", lignes["poids"] > 0), ("short", lignes["poids"] < 0)):
        x = lignes.loc[masque].dropna(subset=["div12m_me"])
        out[f"div12m_me_{cote}_pct_an"] = float(100 * np.average(x["div12m_me"], weights=x["poids"].abs()))
        out[f"couverture_div12m_me_{cote}_pct"] = float(100 * x["poids"].abs().sum() / lignes.loc[masque, "poids"].abs().sum())
    return out


def lancer(periode: str) -> pd.DataFrame:
    """Rejoue la seule configuration F03, sans réapprentissage ni choix."""
    if periode not in ("validation", "test"):
        raise ValueError(periode)
    pp = SR.params_retenue()
    debut, fin, fichier = (("2019-01-01", "2020-12-31", "predictions_validation.parquet")
                          if periode == "validation" else
                          (C.DEBUT_OOS, C.FIN_OOS, "predictions.parquet"))
    pred = pd.read_parquet(C.SORTIES / fichier)
    prep = B.preparer(pred, pp.signal, debut=debut)
    pc = C.ParamsCouts()
    ancien = B.simuler(prep, pp, pc, nom="F03_prix", fin=fin, rendement_total=False)
    nouveau = B.simuler(prep, pp, pc, nom="F03_total", fin=fin, rendement_total=True)
    yields = rendement_par_jambe(ancien, prep)
    yields |= expliquer_ecart(ancien, nouveau, yields) | dividendes_historiques(ancien)
    lignes = []
    for mode, res in (("prix", ancien), ("total", nouveau)):
        j = res["jour"]
        brut = RP.stats_serie(j["r_brut"], j)
        net = RP.stats_serie(j["r_net"], j)
        lignes.append({"periode": periode, "mode": mode, "ir_avant_frais": brut["ir"],
                       "ir_apres_frais": net["ir"], "rendement_avant_frais_pct_an": 100 * brut["moy_arith"],
                       "rendement_apres_frais_pct_an": 100 * net["moy_arith"],
                       "rotation_pct_an": 100 * res["rebal"].iloc[1:]["rotation"].sum() / (len(j) / 252),
                       **yields})
    out = pd.DataFrame(lignes)
    dossier = C.SORTIES / "dividendes"
    dossier.mkdir(parents=True, exist_ok=True)
    out.to_csv(dossier / f"F03_{periode}.csv", index=False, float_format="%.6f")
    return out


if __name__ == "__main__":
    print(lancer(sys.argv[1]).to_string(index=False))
