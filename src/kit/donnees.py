"""Chargement des données, en lecture par colonnes, avec caches Parquet/NumPy.

Règles de lecture point-in-time appliquées ici :
- une ligne du panel datée `eom` = t ne sert qu'à une décision prise APRÈS la
  dernière séance du mois t (`date`) ; le livre est formé à la clôture de la
  séance suivante (convention de la section 7) ;
- `ret_exc_lead1m` est une cible, jamais une variable explicative ;
- le fichier quotidien est coupé au 2026-08-31 (il va jusqu'au 2026-09-28).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C

COLS_ID = [
    "permno", "eom", "date", "gvkey", "iid", "ticker", "company_name",
    "me", "prc", "size_grp", "gics", "ff49", "ret", "ret_exc", "ret_exc_lead1m",
    "dolvol_126d", "rvol_21d", "beta_60m",
]


def liste_caracs() -> list[str]:
    return list(pd.read_csv(C.LISTE_CARACS)["variable"].values)


def lire_parquet(chemin, colonnes, filtre=None) -> pd.DataFrame:
    """Lit un Parquet groupe de lignes par groupe de lignes, colonnes choisies.

    Les flottants 64 bits passent en 32 bits pour tenir peu de mémoire.
    `filtre` est une fonction appliquée à chaque morceau (DataFrame -> DataFrame).
    """
    pf = pq.ParquetFile(chemin)
    morceaux = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=colonnes)
        df = t.to_pandas(types_mapper=None)
        for c in df.columns:
            if df[c].dtype == np.float64:
                df[c] = df[c].astype(np.float32)
        if filtre is not None:
            df = filtre(df)
        morceaux.append(df)
    return pd.concat(morceaux, ignore_index=True)


def panel(force: bool = False) -> pd.DataFrame:
    """Panel mensuel : identifiants, variables de construction, 147 caractéristiques."""
    cache = C.CACHE / "panel.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    caracs = liste_caracs()
    cols = list(dict.fromkeys(COLS_ID + caracs))
    df = lire_parquet(C.CHARS, cols)
    # Les cibles restent en float64 pour ne rien perdre au calcul du R².
    df["eom"] = pd.to_datetime(df["eom"])
    df["date"] = pd.to_datetime(df["date"])
    df["permno"] = df["permno"].astype(np.int64)
    df = df.sort_values(["eom", "permno"]).reset_index(drop=True)
    assert not df.duplicated(["permno", "eom"]).any(), "panel non unique sur (permno, eom)"
    C.CACHE.mkdir(exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def quotidien_parquet(force: bool = False):
    """Convertit le CSV quotidien (518 Mo) en Parquet typé, une seule fois."""
    cache = C.CACHE / "dsf.parquet"
    if cache.exists() and not force:
        return cache
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=4")
    C.CACHE.mkdir(exist_ok=True)
    con.execute(f"""
        COPY (
            SELECT CAST(permno AS INTEGER) AS permno,
                   strptime(CAST(date AS VARCHAR), '%Y%m%d')::DATE AS date,
                   CAST(prc AS DOUBLE) AS prc,
                   CAST(daily_return AS DOUBLE) AS ret
            FROM read_csv('{C.DSF_CSV}', header=true,
                          columns={{'permno':'BIGINT','date':'BIGINT','prc':'DOUBLE','daily_return':'DOUBLE'}})
            ORDER BY date, permno
        ) TO '{cache}' (FORMAT PARQUET)
    """)
    con.close()
    return cache


def matrice_quotidienne(force: bool = False):
    """Matrice des rendements quotidiens (séances x permno), coupée au 2026-08-31.

    Renvoie (dates, permnos, R, derniere_date) :
    - R[t, j] = rendement de clôture à clôture de la séance t, NaN si absent ;
    - derniere_date[j] = dernière séance où le titre j a un rendement : après
      elle, le titre a disparu du fichier (radiation, fusion, retrait de cote).
    """
    f = C.CACHE / "matrice_quotidienne.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=False)
        return (pd.DatetimeIndex(z["dates"].astype("datetime64[ns]")), z["permnos"], z["R"], z["derniere"])
    src = quotidien_parquet()
    df = pd.read_parquet(src, columns=["permno", "date", "ret"])
    df = df[df["date"] <= pd.Timestamp(C.FIN_OOS).date()]
    df["date"] = pd.to_datetime(df["date"])
    dates = np.sort(df["date"].unique())
    permnos = np.sort(df["permno"].unique())
    it = np.searchsorted(dates, df["date"].values)
    ij = np.searchsorted(permnos, df["permno"].values)
    R = np.full((len(dates), len(permnos)), np.nan, dtype=np.float32)
    R[it, ij] = df["ret"].values.astype(np.float32)
    # dernière séance présente dans le fichier (même si le rendement est NaN)
    derniere = np.full(len(permnos), -1, dtype=np.int64)
    np.maximum.at(derniere, ij, it)
    np.savez(f, dates=dates.astype("datetime64[ns]"), permnos=permnos, R=R, derniere=derniere)
    return pd.DatetimeIndex(dates), permnos, R, derniere


def benchmark(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Taux sans risque, référence T-bill 3 mois + 4 % et S&P 500 (proxy SPY), au quotidien.

    Section 9.2 : b_t = TB3MS_t / 25200 + 0,04 / 252 au quotidien, avec TB3MS_t
    le taux du mois de la séance. La série officielle sera fournie à la finale :
    remplacer donnees_externes/TB3MS.csv suffit.
    """
    tb = pd.read_csv(C.TB3MS)
    tb.columns = ["mois", "tb3ms"]
    tb["mois"] = pd.to_datetime(tb["mois"]).dt.to_period("M")
    tb = tb.set_index("mois")["tb3ms"]
    out = pd.DataFrame(index=dates)
    mois = dates.to_period("M")
    out["tb3ms"] = tb.reindex(mois).values
    if out["tb3ms"].isna().any():
        manquants = sorted(set(mois[out["tb3ms"].isna()].astype(str)))
        raise ValueError(f"TB3MS manquant pour {manquants[:5]}")
    out["rf"] = out["tb3ms"] / 25200.0
    out["bench"] = out["tb3ms"] / 25200.0 + 0.04 / 252.0
    spy = pd.read_csv(C.SPY, parse_dates=["date"]).set_index("date")["spy_close_ajuste"]
    spy_ret = spy.pct_change()
    out["spx"] = spy_ret.reindex(dates).values
    return out


def benchmark_mensuel(mois: pd.PeriodIndex) -> pd.Series:
    tb = pd.read_csv(C.TB3MS)
    tb.columns = ["mois", "tb3ms"]
    tb["mois"] = pd.to_datetime(tb["mois"]).dt.to_period("M")
    tb = tb.set_index("mois")["tb3ms"]
    return tb.reindex(mois) / 1200.0 + 0.04 / 12.0


def huitk_meta() -> pd.DataFrame:
    """Métadonnées des 8-K sans le texte (permno, date de dépôt)."""
    return lire_parquet(C.HUITK, ["permno", "filing_date", "form_type"])
