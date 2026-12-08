"""Premier test du signal carte sur la validation 2019-2020 (lancé le 24/10/2026).

Données : `donnees_externes/carbon_arc/CA0056/achat1.parquet` (34 tickers, jour par jour, 2019-2020, achetées
49,76 jetons) et `achat1_tickers.parquet` (ticker, carc_id, PERMNO). Aucun jeton n'est utilisé ici.
Règle de lecture fixée dans JOURNAL.md avant le calcul. Seules les annonces de 2020 servent : celles de 2021 sont
dans la période de test, qu'on n'ouvre pas.

    PYTHONPATH=src uv run python -m kit.carbon_arc_test1 [plafond_jours]
"""
from __future__ import annotations

import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import carbon_arc as ca
from . import carbon_arc_signal as sg
from . import config as C

VOYAGE = {"AAL", "DAL", "UAL", "LUV", "MAR", "HLT", "H", "LVS", "WYNN", "MGM", "EXPE", "BKNG", "UBER", "LYFT"}
TRIMESTRES = {1: ("2020-01-01", "2020-03-31"), 2: ("2020-04-01", "2020-06-30"), 3: ("2020-07-01", "2020-09-30")}


def jeu(plafond_jours: int = 60) -> pd.DataFrame:
    """Une ligne par (trimestre, ticker) : signal figé avant l'annonce et rendement d'annonce."""
    brut = ca.charger("CA0056", nom="achat1")
    brut["date"] = pd.to_datetime(brut["date"])
    dep = (brut.groupby(["entity_name", "date"], as_index=False)["credit_card_spend"].sum()
           .rename(columns={"entity_name": "entite", "credit_card_spend": "montant"}))
    dep["date_dispo"] = dep["date"] + pd.Timedelta(days=ca.ACTIFS["CA0056"].delai_jours)
    total = dep.groupby("date", as_index=False)["montant"].sum()
    total["date_dispo"] = total["date"] + pd.Timedelta(days=ca.ACTIFS["CA0056"].delai_jours)
    perm = pd.read_parquet(ca.DOSSIER / "achat1_tickers.parquet").set_index("ticker")["permno"].to_dict()

    con = duckdb.connect()
    ann = con.execute(f"""select permno, cast(filing_date as date) f from '{C.HUITK}'
        where contains(cast(items as varchar),'2.02') and permno is not null
        and filing_date >= date '2020-01-01' and filing_date <= date '2020-12-31'""").df()
    ann["f"] = pd.to_datetime(ann["f"])
    r = con.execute(f"""select permno as entite, date, ret from '{C.CACHE / "dsf.parquet"}'
        where date >= date '2019-12-01' and date <= date '2020-12-31'""").df()
    r["date"] = pd.to_datetime(r["date"])
    seances = pd.DatetimeIndex(sorted(r["date"].unique()))

    lignes = []
    for q, (a, b) in TRIMESTRES.items():
        d = pd.Timestamp(b) + pd.Timedelta(days=ca.ACTIFS["CA0056"].delai_jours)
        formation, _, _ = sg.date_formation(d, seances)
        for _, x in sg.signal_carte(dep, total, d, (a, b), min_n=20).iterrows():
            p = perm.get(x.entite)
            date_ann = ann[(ann["permno"] == p) & (ann["f"] > formation)]["f"].min()
            lignes.append({"q": q, "entite": x.entite, "permno": p, "signal": x.signal,
                           "date_annonce": date_ann, "formation": formation})
    s = pd.DataFrame(lignes).dropna(subset=["date_annonce"])
    s = s[(s["date_annonce"] - s["formation"]).dt.days <= plafond_jours]
    sur = sg.rendement_annonce(r, s[["permno", "date_annonce"]].rename(columns={"permno": "entite"}).drop_duplicates(), 2)
    return s.merge(sur.rename(columns={"entite": "permno"}), on=["permno", "date_annonce"])


def lire(m: pd.DataFrame, etiquette: str) -> dict:
    """IC de rang par trimestre, moyen, et corrélation de rang groupée avec sa statistique t."""
    ics = []
    for q, g in m.groupby("q"):
        g = g.dropna(subset=["signal", "surprise"])
        ics.append((int(q), len(g), float(spearmanr(g["signal"], g["surprise"])[0])))
    m2 = m.dropna(subset=["signal", "surprise"])
    rho = float(spearmanr(m2["signal"], m2["surprise"])[0])
    n = len(m2)
    res = {"jeu": etiquette, "ic_par_trimestre": ics, "ic_moyen": float(np.mean([i for *_, i in ics])),
           "rho_groupe": rho, "n": n, "t": rho * np.sqrt((n - 2) / (1 - rho ** 2))}
    print(res)
    return res


if __name__ == "__main__":
    plafond = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    m = jeu(plafond)
    lire(m, "34 tickers")
    lire(m[~m["entite"].isin(VOYAGE)], "sans voyage")
