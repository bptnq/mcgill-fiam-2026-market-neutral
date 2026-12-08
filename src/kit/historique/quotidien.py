"""Données quotidiennes de l'historique : fichier officiel (CRSP, dès 2014) prolongé vers 2004 par Yahoo.

Règles :
- à partir du 2014-01-02, le rendement et le prix viennent du fichier quotidien officiel (`dsf_mini_from_2014.csv`),
  qui garde les titres radiés en 2014 : pas de biais de survivance cette année-là ;
- avant, ils viennent de Yahoo, seulement pour un permno dont le symbole Yahoo est vérifié contre le fichier
  officiel sur 2014-2016 (rendements quotidiens identiques). Yahoo ne garde que les titres cotés aujourd'hui ;
- le volume, le plus haut et le plus bas viennent de Yahoo sur toute la période (le fichier officiel n'en a pas) ;
- les prix et volumes Yahoo sont ajustés des splits jusqu'à aujourd'hui : on les ramène au non ajusté avec les
  splits de la réponse, puis un facteur constant calé sur le prix de fin de mois du panel officiel de 2015-2016
  (non ajusté), qui absorbe les splits postérieurs à 2017 ;
- le fichier quotidien officiel donne un prix ajusté des splits (prix du panel / adjfct) et un rendement de prix,
  sans dividendes : les dividendes viennent de Yahoo, donc seulement pour les titres appariés.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .. import config as C
from . import yahoo as Y

DOSSIER = C.EXTERNES / "historique"
APPARIEMENT = DOSSIER / "appariement_yahoo.parquet"
DEBUT_DSF = pd.Timestamp("2014-01-02")
FIN_VALIDATION = pd.Timestamp("2016-12-31")
FACTEURS = DOSSIER / "facteurs"
SEUIL_CORR_MENSUEL = 0.95  # corrélation des rendements mensuels composés, Yahoo contre officiel, 2014-2016
SEUIL_ECART_MENSUEL = 0.005  # écart absolu médian des rendements mensuels
SEUIL_DISPERSION = 0.01    # écart relatif médian maximal du prix Yahoo, ramené au non ajusté, au prix officiel
MIN_JOURS = 60


def dsf(fin: pd.Timestamp = FIN_VALIDATION) -> pd.DataFrame:
    """Fichier quotidien officiel jusqu'à `fin` : permno, date, prc (valeur absolue), ret."""
    con = duckdb.connect()
    d = con.execute(f"select permno, date, abs(prc) as prc, ret from '{C.CACHE / 'dsf.parquet'}' "
                    f"where date <= DATE '{fin.date()}'").df()
    d["date"] = pd.to_datetime(d["date"])
    return d


def facteurs_quotidiens() -> pd.DataFrame:
    """Facteurs quotidiens en fraction : Fama-French (Mkt-RF, SMB, HML, RF) et q-factors (ME, IA, ROE)."""
    import zipfile
    with zipfile.ZipFile(FACTEURS / "F-F_Research_Data_Factors_daily_CSV.zip") as z:
        brut = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    lignes = [l.split(",") for l in brut if l[:8].strip().isdigit() and len(l.split(",")) == 5]
    ff = pd.DataFrame(lignes, columns=["date", "mktrf", "smb_ff", "hml", "rf"])
    ff["date"] = pd.to_datetime(ff["date"].str.strip(), format="%Y%m%d")
    for c in ("mktrf", "smb_ff", "hml", "rf"):
        ff[c] = ff[c].astype(float) / 100
    q = pd.read_csv(FACTEURS / "q5_factors_daily_2025.csv", parse_dates=["date"])
    q = q.rename(columns={"R_ME": "smb_hxz", "R_IA": "inv", "R_ROE": "roe"})[["date", "smb_hxz", "inv", "roe"]]
    for c in ("smb_hxz", "inv", "roe"):
        q[c] = q[c] / 100
    return ff.merge(q, on="date", how="left").sort_values("date").reset_index(drop=True)


def facteurs_mensuels() -> pd.DataFrame:
    """Facteurs mensuels Fama-French en fraction, indexés par fin de mois."""
    import zipfile
    with zipfile.ZipFile(FACTEURS / "F-F_Research_Data_Factors_CSV.zip") as z:
        brut = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    lignes = []
    for l in brut:
        p = [x.strip() for x in l.split(",")]
        if len(p) == 5 and len(p[0]) == 6 and p[0].isdigit():
            lignes.append(p)
        elif lignes and len(p[0]) == 4:      # début de la section annuelle : on s'arrête
            break
    m = pd.DataFrame(lignes, columns=["mois", "mktrf", "smb_ff", "hml", "rf"])
    m["eom"] = pd.to_datetime(m["mois"], format="%Y%m") + pd.offsets.MonthEnd(0)
    for c in ("mktrf", "smb_ff", "hml", "rf"):
        m[c] = m[c].astype(float) / 100
    return m.drop(columns="mois").set_index("eom")


def prix_panel() -> pd.DataFrame:
    """Prix non ajusté et facteur d'ajustement du panel officiel, par (permno, eom) : prc, adjfct, date."""
    import pyarrow.parquet as pq
    t = pq.read_table(C.CHARS, columns=["permno", "eom", "date", "prc", "adjfct"]).to_pandas()
    t["eom"], t["date"] = pd.to_datetime(t["eom"]), pd.to_datetime(t["date"])
    return t


def apparier(candidats: pd.DataFrame, officiel: pd.DataFrame, panel_prix: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pour chaque permno candidat, le symbole Yahoo dont les rendements 2014-2016 retombent sur l'officiel.

    Le fichier quotidien officiel donne un prix ajusté des splits et un rendement de prix, SANS les dividendes
    (vérifié le 24/10 : sur 2015-2016, le rendement mensuel du panel dépasse le cumul des rendements quotidiens de
    0,37 point par mois chez les titres qui versent plus de 2 % par an, soit leur rendement du dividende). On compare
    donc les rendements de prix (cours `close` de Yahoo), mois par mois, et on cale le facteur de prix Yahoo -> non
    ajusté sur le prix de fin de mois du panel (`prc`, non ajusté), 2015-2016.

    Rend une ligne par permno : symbole, corrélations, écarts, jours communs, facteur de prix, sa dispersion, statut
    (`apparie`, `absent`, `rendements_differents`, `trop_court`).
    """
    pp = (panel_prix if panel_prix is not None else prix_panel())
    pp = pp[pp["eom"] <= FIN_VALIDATION].set_index("permno").sort_index()
    off = officiel[officiel["date"] <= FIN_VALIDATION].set_index(["permno", "date"]).sort_index()
    lignes = []
    for _, c in candidats.iterrows():
        p = int(c["permno"])
        base = {"permno": p, "ticker": c.get("ticker"), "groupe": c.get("groupe")}
        if not isinstance(c.get("ticker"), str):
            lignes.append({**base, "statut": "sans_ticker"})
            continue
        trouve = None
        for s in Y.symbole_yahoo(c["ticker"]):
            y = Y.lire(s)
            if y is None:
                continue
            trouve = (s, y)
            break
        if trouve is None:
            lignes.append({**base, "statut": "absent"})
            continue
        s, y = trouve
        try:
            o = off.loc[p]
        except KeyError:
            lignes.append({**base, "symbole": s, "statut": "absent_officiel"})
            continue
        y = y.set_index("date")
        ry = y["close"].pct_change()
        commun = o.index.intersection(ry.index)
        a, b = o.loc[commun, "ret"], ry.loc[commun]
        ok = a.notna() & b.notna()
        a, b = a[ok], b[ok]
        if len(a) < MIN_JOURS:
            lignes.append({**base, "symbole": s, "n_jours": int(len(a)), "statut": "trop_court"})
            continue
        corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
        ecart = float(np.median(np.abs(a - b)))
        proches = float(np.mean(np.abs(a - b) < 0.002))
        per = a.index.to_period("M")
        am = (1 + a).groupby(per).prod() - 1
        bm = (1 + b).groupby(per).prod() - 1
        corr_m = float(np.corrcoef(am, bm)[0, 1]) if len(am) > 6 and am.std() > 0 and bm.std() > 0 else np.nan
        ecart_m = float(np.median(np.abs(am - bm)))
        try:
            pm = pp.loc[[p]]
        except KeyError:
            pm = pd.DataFrame(columns=["date", "prc"])
        pm = pm[pm["date"].isin(y.index)]
        px = np.asarray(pm["prc"].abs().to_numpy(dtype=float)
                        / (y.loc[pm["date"], "close"].to_numpy(dtype=float)
                           * y.loc[pm["date"], "facteur_split"].to_numpy(dtype=float)), dtype=float)
        px = px[np.isfinite(px) & (px > 0)]
        fac = float(np.median(px)) if len(px) else np.nan
        disp = float(np.median(np.abs(px / fac - 1))) if len(px) else np.nan
        statut = ("apparie" if (corr_m >= SEUIL_CORR_MENSUEL and ecart_m <= SEUIL_ECART_MENSUEL
                                and disp <= SEUIL_DISPERSION) else "rendements_differents")
        lignes.append({**base, "symbole": s, "n_jours": int(len(a)), "corr": corr, "ecart_median": ecart,
                       "part_jours_proches": proches, "corr_mensuelle": corr_m, "ecart_mensuel_median": ecart_m,
                       "facteur_prix": fac, "dispersion_facteur": disp, "premiere_date_yahoo": y.index.min(),
                       "statut": statut})
    return pd.DataFrame(lignes)


@dataclass
class Quotidien:
    """Matrices séances x permnos (float64), alignées sur les séances des facteurs Fama-French."""
    dates: pd.DatetimeIndex
    permnos: np.ndarray
    ret: np.ndarray        # rendement total quand les dividendes sont connus (Yahoo), sinon rendement de prix
    prc: np.ndarray        # prix non ajusté
    prc_adj: np.ndarray    # prix ajusté des splits (pas des dividendes), base propre à chaque titre
    ajust: np.ndarray      # facteur d'ajustement : prix non ajusté = prc_adj x ajust ; actions ajustées = actions x ajust
    vol: np.ndarray        # volume en actions, non ajusté
    high: np.ndarray       # plus haut non ajusté
    low: np.ndarray        # plus bas non ajusté
    div: np.ndarray        # dividende par action non ajustée, à la date ex (NaN : inconnu)
    source: np.ndarray     # 1 = fichier officiel, 2 = Yahoo, 0 = absent
    yahoo: np.ndarray      # permno apparié à Yahoo (booléen, par colonne)
    facteurs: pd.DataFrame


def assembler(debut: str = "2004-01-01", fin: pd.Timestamp = FIN_VALIDATION,
              appariement: pd.DataFrame | None = None) -> Quotidien:
    """Construit les matrices quotidiennes de `debut` à `fin` pour tous les permnos du fichier officiel.

    Titre apparié à Yahoo : base de prix de Yahoo (cours `close`, ajusté des splits jusqu'à aujourd'hui), prix non
    ajusté = close x splits postérieurs x facteur calé sur le panel ; rendement total = rendement de prix officiel
    (dès 2014) ou de Yahoo (avant) plus dividende / prix de la veille. Titre non apparié : base du fichier officiel,
    prix non ajusté = prix officiel x adjfct du panel (celui du premier mois du panel pour 2014, 1 hors panel),
    rendement de prix seulement, ni volume ni dividende.
    """
    fac = facteurs_quotidiens()
    fac = fac[(fac["date"] >= pd.Timestamp(debut)) & (fac["date"] <= fin)].reset_index(drop=True)
    dates = pd.DatetimeIndex(fac["date"])
    off = dsf(fin)
    off = off[off["date"].isin(dates)]
    app = appariement if appariement is not None else pd.read_parquet(APPARIEMENT)
    app = app[app["statut"] == "apparie"].set_index("permno")
    pp = prix_panel()
    adjm = pp.set_index(["permno", "eom"])["adjfct"]
    adj_premier = pp.sort_values("eom").groupby("permno")["adjfct"].first()
    permnos = np.sort(off["permno"].unique())
    T, N = len(dates), len(permnos)
    M = {k: np.full((T, N), np.nan) for k in ("ret", "prc", "prc_adj", "ajust", "vol", "high", "low", "div")}
    source = np.zeros((T, N), dtype=np.int8)
    yahoo = np.zeros(N, dtype=bool)
    it = {d: i for i, d in enumerate(dates)}
    eom_jour = (dates + pd.offsets.MonthEnd(0))
    for j, (p, o) in enumerate(off.sort_values("date").groupby("permno", sort=True)):
        assert permnos[j] == p
        io = o["date"].map(it).to_numpy()
        r_px = o["ret"].to_numpy()
        source[io, j] = 1
        y = Y.lire(app.loc[p, "symbole"]) if p in app.index else None
        if y is None:
            # base du fichier officiel ; adjfct du mois (panel), sinon celui du premier mois, sinon 1
            e = eom_jour[io]
            a = pd.Series(list(zip([p] * len(e), e))).map(adjm).to_numpy(dtype=float)
            a = np.where(np.isnan(a), float(adj_premier.get(p, 1.0)), a)
            M["prc_adj"][io, j] = o["prc"].to_numpy()
            M["ajust"][io, j] = a
            M["prc"][io, j] = o["prc"].to_numpy() * a
            M["ret"][io, j] = r_px
            continue
        yahoo[j] = True
        y = y[y["date"].isin(dates)]
        iy = y["date"].map(it).to_numpy()
        F = y["facteur_split"].to_numpy() * float(app.loc[p, "facteur_prix"])   # non ajusté = close x F
        M["prc_adj"][iy, j] = y["close"].to_numpy()
        M["ajust"][iy, j] = F
        M["prc"][iy, j] = y["close"].to_numpy() * F
        M["vol"][iy, j] = y["volume"].to_numpy() / F
        M["high"][iy, j] = y["high"].to_numpy() * F
        M["low"][iy, j] = y["low"].to_numpy() * F
        M["div"][iy, j] = y["dividende"].to_numpy() * F
        avant = y["date"].to_numpy() < np.datetime64(DEBUT_DSF)
        M["ret"][iy[avant], j] = y["adjclose"].pct_change().to_numpy()[avant]
        source[iy[avant], j] = 2
        # dès 2014 : rendement de prix officiel + dividende Yahoo / prix non ajusté de la veille
        col_p = M["prc"][:, j]
        veille = pd.Series(col_p).ffill().shift(1).to_numpy()
        dv = np.nan_to_num(M["div"][io, j])
        with np.errstate(invalid="ignore", divide="ignore"):
            M["ret"][io, j] = r_px + np.where(dv > 0, dv / veille[io], 0.0)
    return Quotidien(dates=dates, permnos=permnos, source=source, yahoo=yahoo, facteurs=fac, **M)
