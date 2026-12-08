"""Audit du test Demand Surprise (REGLE.md, section 10) : délais, versions, couverture, survie, dérive du panel.

Aucun rendement futur après 2020 : la comparaison couverts contre non couverts se limite ici à 2019-2020 ; sur
2021-2026 elle fait partie de la lecture unique du test (`demand_surprise test`).
"""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd

from . import demand_surprise as DS

NOMS_SECTEURS = {10: "Énergie", 15: "Matériaux", 20: "Industrie", 25: "Conso. discrétionnaire", 30: "Conso. courante",
                 35: "Santé", 40: "Financières", 45: "Technologie", 50: "Communication", 55: "Services publics",
                 60: "Immobilier", 0: "Inconnu"}


def derive_panel() -> pd.DataFrame:
    """Par semaine et par source : tickers actifs, total brut, croissance sur 52 semaines brute et appariée."""
    longs = DS.series_longues()
    sem = DS.calendrier_semaines(longs)
    lignes = []
    for s in DS.SOURCES:
        X, _ = DS.matrice(longs[s], sem)
        S = DS.sommes(X, 13)
        a, b = S[DS.DECALAGE:], S[:-DS.DECALAGE]
        ok = ~np.isnan(a) & ~np.isnan(b)
        tot = np.nansum(X, axis=1)
        V = DS.variables_source(X)
        for t in range(len(sem)):
            l = {"semaine": sem[t], "source": s, "tickers_actifs": int((~np.isnan(X[t])).sum()), "total": tot[t],
                 "b_persistance": V["b"][t], "paires": int(V["n_paires"][t])}
            if t >= DS.DECALAGE:
                i = t - DS.DECALAGE
                tb = np.nansum(X[max(0, t - 12):t + 1])
                ta = np.nansum(X[max(0, i - 12):i + 1])
                l["croissance_brute_13s"] = float(np.log(tb / ta)) if ta > 0 and tb > 0 else np.nan
                l["croissance_appariee_13s"] = float(np.log(np.where(ok[i], a[i], 0).sum() / np.where(ok[i], b[i], 0).sum())) if ok[i].any() else np.nan
                l["tickers_apparies"] = int(ok[i].sum())
            lignes.append(l)
    return pd.DataFrame(lignes)


def couverture(ctxs: dict, var: pd.DataFrame) -> pd.DataFrame:
    """Par formation et secteur : tradables, tradables avec F3 carte, avec F3 POS, rattachés (lie_*)."""
    lignes = []
    for fo in ctxs["formations"]:
        ctx = fo["ctx"]
        cols = {c: DS.vecteur(ctxs, var, fo["eom"], c) for c in ("F1_carte", "F3_carte", "F1_pos", "F3_pos", "lie_carte", "lie_pos")}
        for sct in np.unique(ctx["secteur"]):
            m = fo["tradable"] & (ctx["secteur"] == sct)
            l = {"eom": fo["eom"], "secteur": int(sct), "tradables": int(m.sum())}
            for c, v in cols.items():
                l[c] = int((m & ~np.isnan(v)).sum())
            lignes.append(l)
    return pd.DataFrame(lignes)


def survie() -> pd.DataFrame:
    p = pd.read_parquet(DS.C.CACHE / "panel.parquet", columns=["permno", "eom", "ticker"])
    c56 = pd.read_parquet(DS.DEPOT_CA / "CA0056" / "correspondance_ticker_permno.parquet")
    c29 = pd.read_parquet(DS.DEPOT_CA / "CA0029" / "ca0029_pos_depense" / "correspondance.parquet")
    cartes = {}
    for ins in (626, 385):
        rep = json.load(gzip.open(DS.DEPOT_CA / "tri" / "cartes" / f"{ins}_ticker.json.gz", "rt"))
        cartes[ins] = {str(e.get("label", "")).upper() for e in rep} if isinstance(rep, list) else set()
    lignes = []
    for pm, nom in DS.RADIEES.items():
        g = p[p["permno"] == pm]
        tick = str(g["ticker"].dropna().iloc[-1]) if g["ticker"].notna().any() else ""
        lignes.append({"societe": nom, "permno": pm, "dernier_mois_panel": g["eom"].max().date(),
                       "ticker_dans_carte_626": tick in cartes[626], "permno_rattache_CA0056": pm in set(c56["permno"]),
                       "ticker_dans_carte_385": tick in cartes[385], "permno_rattache_CA0029": pm in set(c29["permno"])})
    return pd.DataFrame(lignes)


def main() -> None:
    out = DS.SORTIE
    d = derive_panel()
    d.to_csv(DS.CACHE / "derive_panel.csv", index=False)
    trim = d[d["semaine"].dt.month.isin([3, 6, 9, 12]) & (d["semaine"].dt.day >= 22)]
    trim = trim.groupby(["source", trim["semaine"].dt.to_period("Q").rename("trimestre")]).last().reset_index()
    trim = trim[["source", "semaine", "tickers_actifs", "tickers_apparies", "croissance_brute_13s", "croissance_appariee_13s", "b_persistance"]]
    trim.to_csv(out / "audit_derive_panel.csv", index=False, float_format="%.4f")
    s = survie()
    s.to_csv(out / "audit_survie.csv", index=False)
    resultats = {"survie": s.to_dict("records")}
    cov = []
    for per in ("v1920", "test"):
        ctxs = DS.contextes(per)
        var = DS.variables_periode(ctxs, per)
        c = couverture(ctxs, var)
        cov.append(c)
        if per == "v1920":
            eoms = [fo["eom"] for fo in ctxs["formations"] if fo["eom"] <= pd.Timestamp("2020-11-30")]
            cv = DS.couverts_contre_non(ctxs, var, DS.FIN_VALIDATION, eoms)
            cv.to_csv(out / "audit_couverts_2019_2020.csv", index=False, float_format="%.5f")
            resultats["couverts_2019_2020"] = {"mois": len(cv), "ecart_brut_moyen": float(cv["ecart_brut"].mean()),
                                               "t_brut": DS.t_nw(cv["ecart_brut"].to_numpy()),
                                               "ecart_apparie_moyen": float(cv["ecart_apparie"].mean()),
                                               "t_apparie": DS.t_nw(cv["ecart_apparie"].to_numpy())}
            sab = sabotage(ctxs)
            resultats["sabotage"] = sab
    c = pd.concat(cov, ignore_index=True)
    c["annee"] = (c["eom"] + pd.offsets.MonthBegin(1)).dt.year
    an = c.groupby(["annee", "secteur"])[["tradables", "lie_carte", "F3_carte", "lie_pos", "F3_pos"]].mean().reset_index()
    an["nom"] = an["secteur"].map(NOMS_SECTEURS)
    an["part_carte"] = an["lie_carte"] / an["tradables"]
    an["part_pos"] = an["lie_pos"] / an["tradables"]
    an.to_csv(out / "audit_couverture_secteur_annee.csv", index=False, float_format="%.3f")
    tot = c.groupby("annee")[["tradables", "lie_carte", "F3_carte", "lie_pos", "F3_pos"]].sum()
    mois = c.groupby("annee")["eom"].nunique()
    tot = tot.div(mois, axis=0).round(1)
    tot.to_csv(out / "audit_couverture_annee.csv", float_format="%.1f")
    resultats["couverture_annee"] = tot.reset_index().to_dict("records")
    (out / "audit.json").write_text(json.dumps(resultats, indent=1, default=str, ensure_ascii=False))
    print(trim.to_string())
    print(s.to_string())
    print(tot.to_string())
    print(json.dumps({k: v for k, v in resultats.items() if k != "couverture_annee"}, indent=1, default=str))


def sabotage(ctxs: dict) -> dict:
    """Variables recalculées après avoir remplacé toutes les semaines publiées après L par du bruit : écart maximal."""
    dec = pd.DataFrame([{"eom": fo["eom"], "L": fo["L"]} for fo in ctxs["formations"]
                        if fo["eom"] in (pd.Timestamp("2020-05-31"), pd.Timestamp("2020-09-30"))])
    a = DS.variables_par_decision(dec)
    b = DS.variables_par_decision(dec, saboter={e: True for e in dec["eom"]})
    x, y = a[DS.VARIABLES].to_numpy(float), b[DS.VARIABLES].to_numpy(float)
    return {"decisions": [str(e.date()) for e in dec["eom"]], "ecart_max": float(np.nanmax(np.abs(x - y))),
            "valeurs_manquantes_identiques": bool((np.isnan(x) == np.isnan(y)).all()), "valeurs": int((~np.isnan(x)).sum())}
