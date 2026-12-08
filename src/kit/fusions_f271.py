"""Lecture descriptive des disparitions compatibles avec une OPA dans f-271."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import donnees as D
from . import pipeline_modeles as PM
from . import rapport as RP

SOURCES = {
    "WPX": "https://investors.devonenergy.com/investors/press-releases/press-release-details/2021/Devon-Energy-and-WPX-Energy-Complete-Merger-of-Equals-Transaction/default.aspx",
    "PE": "https://www.sec.gov/Archives/edgar/data/1038357/000119312521007366/d239794dex991.htm",
    "CXO": "https://www.conocophillips.com/news-media/story/conocophillips-completes-acquisition-of-concho-resources/",
    "DISH": "https://ir.echostar.com/news-releases/news-release-details/echostar-corporation-completes-merger-dish-network-corporation",
    "CPE": "https://investor.apacorp.com/news-releases/news-release-details/apa-corporation-completes-acquisition-callon-petroleum-company/",
    "PARA": "https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2025-414",
    "DEN": "https://corporate.exxonmobil.com/news/news-releases/2023/1102_exxonmobil-completes-acquisition-of-denbury",
    "WBA": "https://investor.walgreensbootsalliance.com/static-files/ed96cda8-7bad-466f-9c37-405147bd0ec4",
    "FL": "https://www.sec.gov/Archives/edgar/data/1089063/000114036126037192/ef20082169_ex99-1.htm",
    "CDTX": "https://www.msd.com/news/msd-to-complete-acquisition-of-cidara-therapeutics/",
    "DAY": "https://www.sec.gov/Archives/edgar/data/1725057/000114036126003628/ef20064744_ex99-2.htm",
    "EXAS": "https://www.sec.gov/Archives/edgar/data/1800/000162828026050134/abt-20260630.htm",
    "APLS": "https://www.sec.gov/Archives/edgar/data/875045/000119312526222908/d109852dex991.htm",
    "MASI": "https://www.sec.gov/Archives/edgar/data/937556/000110465926072151/tm2617395d1_8k.htm",
    "CWAN": "https://cwan.com/press-releases/clearwater-analytics-completes-8-4-billion-take-private-acquisition-by-permira-and-warburg-pincus/",
    "EA": "https://www.ea.com/fr/news/ea-announces-completion-of-acquisition",
}


def identifier(ret_mensuel: float) -> bool:
    """Applique le seuil préalable au dernier mois observé."""
    return bool(np.isfinite(ret_mensuel) and ret_mensuel > 0.15)


def attribution_ir(jours: pd.DataFrame, sorties: pd.DataFrame,
                   colonne: str = "compatible_opa") -> dict:
    """Ôte les P&L de sortie, à poids et frais observés, sans rejouer le livre."""
    base = RP.stats_serie(jours["r_net"], jours)["ir"]
    out = {"ir_base": base}
    for sens in ("long", "short", "ensemble"):
        cible = sorties[colonne] & ((sorties["sens"] == sens) if sens != "ensemble" else True)
        pnl = sorties.loc[cible].groupby("date_sortie")["pnl_sortie_usd"].sum()
        r = jours["r_net"].copy()
        avant = jours["nav"].shift(1).fillna(C.MANDAT.capital_initial)
        r.loc[pnl.index] -= pnl / avant.loc[pnl.index]
        out[f"ir_sans_{sens}"] = RP.stats_serie(r, jours)["ir"]
    return out


def relever(prep: dict, res: dict, lignes: list, panel: pd.DataFrame) -> pd.DataFrame:
    """Relève chaque radiation tenue, son dernier mois et son séjour courant."""
    p = panel.set_index(["permno", "eom"])
    noms = {int(k): g.sort_values("eom") for k, g in
            panel.dropna(subset=["company_name"]).groupby("permno")}
    jours = res["jour"]
    avant = jours["nav"].shift(1).fillna(C.MANDAT.capital_initial)
    dates = prep["dates"]
    formations = np.array([int(dates.get_loc(f["date"])) for f in res["formations"]])
    journal = {t: (titres, poids, rendements) for t, titres, poids, rendements in lignes}
    tenues = {}
    observations = []
    for t, titres, poids, rendements in lignes:
        presents = set(map(int, titres))
        for j in list(tenues):
            if j not in presents:
                del tenues[j]
        for j, w, r in zip(titres, poids, rendements):
            j = int(j)
            sens = "long" if w > 0 else "short"
            if j not in tenues or tenues[j][0] != sens:
                tenues[j] = (sens, t)
            if t <= prep["derniere"][j]:
                continue
            permno = int(prep["permnos"][j])
            fin_cote = dates[prep["derniere"][j]]
            eom = fin_cote.to_period("M").to_timestamp(how="end").normalize()
            row = p.loc[(permno, eom)] if (permno, eom) in p.index else None
            rm = float(row["ret"]) if row is not None else np.nan
            nom = row["company_name"] if row is not None else np.nan
            ticker = row["ticker"] if row is not None else np.nan
            if pd.isna(nom) and permno in noms:
                ancien = noms[permno].loc[noms[permno]["eom"] <= eom]
                if not ancien.empty:
                    nom = ancien.iloc[-1]["company_name"]
                    ticker = ancien.iloc[-1]["ticker"]
            debut = tenues[j][1]
            courant = prep["R_total"][debut:t, j].astype(float)
            if not np.isfinite(courant).all():
                courant = np.nan_to_num(courant, nan=0.0)
            titre_avant_sortie = float(np.prod(1 + courant) - 1)
            titre_sejour = float((1 + titre_avant_sortie) * (1 + r) - 1)
            dernier_f = int(formations[formations < t].max())
            debut_cycle = max(debut, dernier_f + 1)
            cycle = np.nan_to_num(prep["R_total"][debut_cycle:t, j].astype(float), nan=0.0)
            titre_cycle = float(np.prod(1 + cycle) * (1 + r) - 1)
            pnl_cycle = 0.0
            for seance in range(debut_cycle, t + 1):
                indices, poids_seance, rendements_seance = journal[seance]
                place = np.searchsorted(indices, j)
                if place < len(indices) and indices[place] == j:
                    pnl_cycle += (float(poids_seance[place] * rendements_seance[place])
                                  * float(avant.loc[dates[seance]]))
            date = dates[t]
            observations.append({
                "date_sortie": date, "derniere_cotation": fin_cote,
                "date_debut_sejour": dates[debut - 1] if debut else pd.NaT,
                "permno": permno, "ticker": ticker, "nom": nom,
                "sens": sens, "poids_sortie": float(w), "ret_dernier_mois": rm,
                "compatible_opa": identifier(rm), "ret_sortie": float(r),
                "source_sortie": "panel" if np.isfinite(prep["sortie"][j]) else "forfait",
                "pnl_sortie_usd": float(w * avant.loc[date] * r),
                "date_formation_cycle": dates[dernier_f],
                "ret_titre_cycle": titre_cycle,
                "pnl_cycle_usd": pnl_cycle,
                "ret_titre_avant_sortie": titre_avant_sortie,
                "ret_titre_sejour": titre_sejour,
                "nb_jours_sejour": int(t - debut + 1),
            })
    return pd.DataFrame(observations).sort_values(["date_sortie", "permno"])


def executer() -> tuple[pd.DataFrame, dict]:
    """Rejoue f-271 et écrit toutes les sorties et les mesures sans elles."""
    lignes = []
    res, _, prep = PM.simuler("f-271", "test", lignes=lignes, plafond=None)   # livre publié du 25/10, sans plafond
    panel = D.panel()[["permno", "eom", "ret", "ticker", "company_name"]]
    sorties = relever(prep, res, lignes, panel)
    if len(sorties) != 61:
        raise AssertionError(f"61 radiations attendues après correction, {len(sorties)} trouvées")
    stats = attribution_ir(res["jour"], sorties)
    sorties["source_transaction"] = sorties["ticker"].map(SOURCES)
    sorties["rachat_documente"] = sorties["source_transaction"].notna()
    stats.update({f"documente_{k}": v for k, v in
                  attribution_ir(res["jour"], sorties, "rachat_documente").items()})
    sorties["enveloppe_large"] = ~sorties["ticker"].isin(["SI", "LSXMK"])
    stats.update({f"large_{k}": v for k, v in
                  attribution_ir(res["jour"], sorties, "enveloppe_large").items()})
    dossier = C.SORTIES / "fusions_f271"
    dossier.mkdir(parents=True, exist_ok=True)
    sorties.to_csv(dossier / "radiations.csv", index=False, float_format="%.9f")
    return sorties, stats


if __name__ == "__main__":
    sorties, stats = executer()
    print(sorties.loc[sorties["compatible_opa"]].to_string(index=False))
    print(stats)
