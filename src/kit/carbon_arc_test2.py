"""Test élargi du signal carte sur la validation 2019-2020, tous les tickers téléchargés par le MCP.

Règle de lecture écrite dans JOURNAL.md avant le calcul. Données : `donnees_externes/carbon_arc/CA0056/mcp/parquet/`
(hebdomadaire, semaine du samedi au vendredi, date = vendredi), `correspondance_ticker_permno.parquet`.
Seules les annonces de 2020 servent (celles de 2021 sont dans la période de test).

    FIAM_FINALE_DATA=... PYTHONPATH=src uv run python -m kit.carbon_arc_test2
"""
from __future__ import annotations

import glob

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import carbon_arc as ca
from . import carbon_arc_signal as sg
from . import config as C

DELAI = ca.ACTIFS["CA0056"].delai_jours
VOYAGE = {"AAL", "DAL", "UAL", "LUV", "MAR", "HLT", "H", "LVS", "WYNN", "MGM", "EXPE", "BKNG", "UBER", "LYFT", "CCL", "RCL", "NCLH", "ABNB", "TRIP"}
TRIMESTRES = {1: ("2020-01-01", "2020-03-31"), 2: ("2020-04-01", "2020-06-30"), 3: ("2020-07-01", "2020-09-30")}


def lire_hebdo(dossier=None) -> pd.DataFrame:
    """Dépenses hebdomadaires par ticker (les deux modes de paiement additionnés), avec la date de disponibilité."""
    dossier = dossier or ca.DOSSIER / "CA0056" / "mcp" / "parquet"
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(dossier / "lot_*.parquet")))], ignore_index=True)
    d = d.groupby(["ticker", "date"], as_index=False)["depense"].sum().rename(columns={"ticker": "entite", "depense": "montant"})
    d["date_dispo"] = d["date"] + pd.Timedelta(days=DELAI)
    return d


def calendrier_civil(con) -> set[int]:
    """PERMNO dont les dépôts 2.02 de 2019-2020 tombent en majorité le premier mois d'un trimestre civil (au moins 6 dépôts)."""
    h = con.execute(f"""select permno, cast(filing_date as date) f from '{C.HUITK}'
        where contains(cast(items as varchar),'2.02') and permno is not null
        and filing_date >= date '2019-01-01' and filing_date < date '2021-01-01'""").df()
    h["f"] = pd.to_datetime(h["f"])
    h["cls"] = ((h["f"].dt.month - 1) % 3 == 0)
    r = h.groupby("permno").agg(n=("f", "size"), part=("cls", "mean"))
    return set(r[(r["n"] >= 6) & (r["part"] >= 0.5)].index)


def jeu(plafond_jours: int = 60) -> pd.DataFrame:
    dep = lire_hebdo()
    total = dep.groupby("date", as_index=False)["montant"].sum()
    total["date_dispo"] = total["date"] + pd.Timedelta(days=DELAI)
    corr = pd.read_parquet(ca.DOSSIER / "correspondance_ticker_permno.parquet")
    # un seul titre par ticker : on écarte les tickers réattribués (plusieurs PERMNO depuis 2019)
    corr = corr[~corr["ticker_multi_permno"] & ~corr["permno_multi_ticker"]].drop_duplicates("T").set_index("T")
    con = duckdb.connect()
    civil = calendrier_civil(con)
    ann = con.execute(f"""select permno, cast(filing_date as date) f from '{C.HUITK}'
        where contains(cast(items as varchar),'2.02') and permno is not null
        and filing_date >= date '2020-01-01' and filing_date <= date '2020-12-31'""").df()
    ann["f"] = pd.to_datetime(ann["f"])
    r = con.execute(f"""select permno as entite, date, ret from '{C.CACHE / "dsf.parquet"}'
        where date >= date '2019-12-01' and date <= date '2020-12-31'""").df()
    r["date"] = pd.to_datetime(r["date"])
    seances = pd.DatetimeIndex(sorted(r["date"].unique()))
    secteur = pd.Series(corr["gics"].astype(str).str[:2])
    lignes = []
    for q, (a, b) in TRIMESTRES.items():
        d = pd.Timestamp(b) + pd.Timedelta(days=DELAI)
        formation, _, _ = sg.date_formation(d, seances)
        s = sg.signal_carte(dep, total, d, (a, b), min_n=20, pas_jours=7)
        s["secteur"] = s["entite"].map(secteur)
        s["signal_secteur"] = sg.rang_coupe(s.set_index("entite")["croissance_part"], 10,
                                            s.set_index("entite")["secteur"]).values
        for _, x in s.iterrows():
            if x.entite not in corr.index:
                continue
            p = int(corr.loc[x.entite, "permno"])
            suiv = ann[(ann["permno"] == p) & (ann["f"] > formation)]["f"].min()
            lignes.append({"q": q, "entite": x.entite, "permno": p, "signal": x.signal, "signal_secteur": x.signal_secteur,
                           "civil": p in civil, "grande": corr.loc[x.entite, "me_max"] >= 2000, "date_annonce": suiv, "formation": formation})
    s = pd.DataFrame(lignes).dropna(subset=["date_annonce"])
    s = s[(s["date_annonce"] - s["formation"]).dt.days <= plafond_jours]
    sur = sg.rendement_annonce(r, s[["permno", "date_annonce"]].rename(columns={"permno": "entite"}).drop_duplicates(), 2)
    return s.merge(sur.rename(columns={"entite": "permno"}), on=["permno", "date_annonce"])


def lire(m: pd.DataFrame, etiquette: str, col: str = "signal") -> dict:
    ics = []
    for q, g in m.groupby("q"):
        g = g.dropna(subset=[col, "surprise"])
        ics.append((int(q), len(g), float(spearmanr(g[col], g["surprise"])[0])))
    m2 = m.dropna(subset=[col, "surprise"])
    rho = float(spearmanr(m2[col], m2["surprise"])[0])
    n = len(m2)
    res = {"jeu": etiquette, "ic_par_trimestre": [(q, n_, round(i, 3)) for q, n_, i in ics],
           "ic_moyen": round(float(np.mean([i for *_, i in ics])), 4), "rho_groupe": round(rho, 4), "n": n,
           "t": round(float(rho * np.sqrt((n - 2) / (1 - rho ** 2))), 2)}
    print(res)
    return res


if __name__ == "__main__":
    m = jeu()
    m.to_csv(ca.DOSSIER / "test2_jeu.csv", index=False)
    lire(m[m["civil"]], "PRINCIPAL : exercice à trimestres civils")
    lire(m, "tous les titres")
    lire(m[m["grande"]], "plus de 2 Md$")
    lire(m[m["civil"] & m["grande"]], "civil et plus de 2 Md$")
    lire(m[m["civil"]], "civil, rang par secteur", "signal_secteur")
    lire(m[m["civil"] & ~m["entite"].isin(VOYAGE)], "civil, sans voyage")
