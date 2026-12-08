"""Demand Surprise : dépenses carte (CA0056) et POS des supérettes (CA0029) contre le rendement du mois suivant.

Ligne de recherche à côté du book gelé, règle dans `sorties/demand_surprise/REGLE.md` (committée avant tout calcul de
rendement). Statistique pure, aucun modèle de langage. Étapes :

    PYTHONPATH=src uv run python -m kit.demand_surprise audit        # sans rendement futur hors 2019-2020
    PYTHONPATH=src uv run python -m kit.demand_surprise validation   # décisions de 2020, fenêtres coupées au 31/12/2020
    PYTHONPATH=src uv run python -m kit.demand_surprise choix        # écrit choix.json (à committer avant le test)
    PYTHONPATH=src uv run python -m kit.demand_surprise test         # lecture unique 2021-2026, refuse une seconde fois
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

SORTIE = C.SORTIES / "demand_surprise"
CACHE = C.CACHE / "demand_surprise"
DEPOT_CA = C.KIT / "donnees_carbon_arc"
SOURCES = {"carte": {"delai": 3}, "pos": {"delai": 1}}
PART_MIN = 0.8
BORNE_G = 2.0
DECALAGE = 52
PAIRES_MIN = 2000
N_MIN = 20                      # titres au moins pour un IC mensuel
NW_RETARDS = 3
HORIZONS = {"1j": 1, "5j": 5, "10j": 10, "20j": 20, "1m": None}
HORIZON_REF = "1m"
PRINCIPALE = "F3_carte"
VARIABLES = ["F1_carte", "F2_carte", "F3_carte", "F1_pos", "F2_pos", "F3_pos", "F4"]
FIN_VALIDATION = pd.Timestamp("2020-12-31")
DEBUT_VALIDATION = pd.Timestamp("2020-01-31")
FIN_TEST = pd.Timestamp(C.FIN_OOS)
N_JAMBE = 150
N_LIVRE_MIN = 200
CAPITAL = 1e9
RADIEES = {89757: "Sears Holdings (SHLD)", 51692: "Pier 1 Imports (PIR)", 12660: "GNC Holdings (GNC)",
           18403: "J.C. Penney (JCP)", 30737: "Ascena Retail (ASNA)"}


# --------------------------------------------------------------------------- données hebdomadaires

def series_longues() -> dict[str, pd.DataFrame]:
    """(date, ticker, depense) pour chaque source ; la carte additionne Online et Physical."""
    carte = pd.concat([pd.read_parquet(f) for f in sorted((DEPOT_CA / "CA0056").glob("hebdomadaire_*.parquet"))])
    carte = carte.groupby(["date", "ticker"], as_index=False)["depense"].sum(min_count=1)
    pos = pd.read_parquet(DEPOT_CA / "CA0029" / "ca0029_pos_depense" / "donnees.parquet")
    pos = pos.rename(columns={"DATE": "date", "ENTITY NAME": "ticker", "POS SPEND": "depense"})
    pos["date"] = pd.to_datetime(pos["date"])
    pos = pos.groupby(["date", "ticker"], as_index=False)["depense"].sum(min_count=1)
    return {"carte": carte[["date", "ticker", "depense"]], "pos": pos[["date", "ticker", "depense"]]}


def matrice(long: pd.DataFrame, semaines: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    """Semaines (vendredis) x tickers, NaN si absent."""
    w = long.pivot_table(index="date", columns="ticker", values="depense", aggfunc="sum")
    w = w.reindex(semaines)
    return w.to_numpy(dtype=float), list(w.columns)


def calendrier_semaines(longs: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    debut = min(l["date"].min() for l in longs.values())
    fin = max(l["date"].max() for l in longs.values())
    return pd.date_range(debut, fin, freq="W-FRI")


def sommes(X: np.ndarray, k: int) -> np.ndarray:
    """S(t, k) : somme sur k semaines finissant en t, NaN si moins de 80 % des semaines ou somme non positive."""
    pres = ~np.isnan(X)
    cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(np.nan_to_num(X), axis=0)])
    cn = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(pres, axis=0)])
    S = np.full(X.shape, np.nan)
    S[k - 1:] = cs[k:] - cs[:-k]
    n = np.full(X.shape, 0.0)
    n[k - 1:] = cn[k:] - cn[:-k]
    S[(n < math.ceil(PART_MIN * k)) | ~(S > 0)] = np.nan
    return S


def croissance(X: np.ndarray, k: int) -> np.ndarray:
    """g(t, k) : croissance sur 52 semaines de la part dans le total apparié des tickers de la source."""
    S = sommes(X, k)
    g = np.full(X.shape, np.nan)
    a, b = S[DECALAGE:], S[:-DECALAGE]
    ok = ~np.isnan(a) & ~np.isnan(b)
    Pa = np.where(ok, a, 0.0).sum(axis=1)
    Pb = np.where(ok, b, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        brut = np.log(a / b) - np.log(Pa / Pb)[:, None]
    g[DECALAGE:] = np.where(ok, brut, np.nan)
    return np.clip(g, -BORNE_G, BORNE_G)


def variables_source(X: np.ndarray) -> dict[str, np.ndarray]:
    """F1, F2, F3 pour chaque semaine t (chaque valeur n'utilise que les semaines <= t)."""
    g13, g4 = croissance(X, 13), croissance(X, 4)
    g13_4 = np.full(X.shape, np.nan)
    g13_4[4:] = g13[:-4]
    F1, F2 = g13, g4 - g13_4
    ok = ~np.isnan(g4) & ~np.isnan(g13_4)
    x, y = np.where(ok, g13_4, 0.0), np.where(ok, g4, 0.0)
    n, sx, sy = np.cumsum(ok.sum(1)), np.cumsum(x.sum(1)), np.cumsum(y.sum(1))
    sxx, sxy = np.cumsum((x * x).sum(1)), np.cumsum((x * y).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        a = (sy - b * sx) / n
    b[n < PAIRES_MIN] = np.nan
    a[n < PAIRES_MIN] = np.nan
    F3 = g4 - a[:, None] - b[:, None] * g13_4
    return {"F1": F1, "F2": F2, "F3": F3, "a": a, "b": b, "n_paires": n}


def semaine_utilisable(semaines: pd.DatetimeIndex, L: pd.Timestamp, delai: int) -> int:
    """Indice de la dernière semaine W telle que W + délai <= L (-1 si aucune)."""
    return int(np.searchsorted(semaines.values, np.datetime64(L - pd.Timedelta(days=delai), "ns"), side="right")) - 1


def correspondance_autorisee(source: str) -> set[str]:
    f = (DEPOT_CA / "CA0056" / "correspondance_ticker_permno.parquet" if source == "carte"
         else DEPOT_CA / "CA0029" / "ca0029_pos_depense" / "correspondance.parquet")
    c = pd.read_parquet(f)
    c = c[~c["ticker_multi_permno"] & ~c["permno_multi_ticker"]]
    return set(c["T"].astype(str))


def variables_par_decision(decisions: pd.DataFrame, saboter: dict | None = None) -> pd.DataFrame:
    """Une ligne (eom, permno) par titre rattaché : F1-F3 de chaque source et F4.

    `decisions` : colonnes eom, L (dernière séance avant la formation). `saboter` : {eom: True} pour remplacer toutes
    les semaines publiées après L par du bruit (contrôle « rien après la décision »)."""
    from .donnees import panel
    longs = series_longues()
    semaines = calendrier_semaines(longs)
    # Ticker du panel au mois de la décision ; s'il manque (la moitié des lignes de 2026), le dernier ticker connu du
    # même PERMNO à une date antérieure, jamais une valeur postérieure.
    p = panel()[["permno", "eom", "ticker"]].sort_values(["permno", "eom"])
    p["ticker"] = p.groupby("permno")["ticker"].ffill()
    p = p.dropna(subset=["ticker"])
    p["ticker"] = p["ticker"].astype(str).str.upper()
    sortie = []
    mats = {s: matrice(longs[s], semaines) for s in SOURCES}
    calc = {s: variables_source(mats[s][0]) for s in SOURCES}
    for _, d in decisions.iterrows():
        ligne = {}
        for s, prm in SOURCES.items():
            X, tick = mats[s]
            t = semaine_utilisable(semaines, d["L"], prm["delai"])
            if t < 0:
                continue
            V = calc[s]
            if saboter and saboter.get(d["eom"]):
                Xs = X.copy()
                rng = np.random.default_rng(0)
                Xs[t + 1:] = rng.lognormal(10, 3, Xs[t + 1:].shape)
                V = variables_source(Xs)
            actif = (~np.isnan(X[max(0, t - 51):t + 1])).any(axis=0).astype(float)
            ligne[s] = pd.DataFrame({"ticker": tick, f"F1_{s}": V["F1"][t], f"F2_{s}": V["F2"][t],
                                     f"F3_{s}": V["F3"][t], f"lie_{s}": np.where(actif > 0, 1.0, np.nan)}
                                    ).assign(**{f"semaine_{s}": semaines[t]})
        pe = p[p["eom"] == d["eom"]]
        base = pe[["permno", "ticker"]].copy()
        for s in ligne:
            ok = correspondance_autorisee(s)
            t = ligne[s][ligne[s]["ticker"].isin(ok)]
            base = base.merge(t, on="ticker", how="left")
        base["eom"] = d["eom"]
        sortie.append(base)
    out = pd.concat(sortie, ignore_index=True)
    for s in SOURCES:
        for f in ("F1", "F2", "F3", "lie"):
            if f"{f}_{s}" not in out:
                out[f"{f}_{s}"] = np.nan
    sc, sp = np.sign(out["F3_carte"]), np.sign(out["F3_pos"])
    out["F4"] = np.where(out["F3_carte"].notna() & out["F3_pos"].notna(), (sc + sp) / 2, np.nan)
    cols = ["eom", "permno", "ticker"] + VARIABLES + ["lie_carte", "lie_pos"] + [c for c in out.columns if c.startswith("semaine_")]
    return out[cols]


# --------------------------------------------------------------------------- contextes de formation (kit)

def contextes(periode: str) -> dict:
    """Formations de f-271 sur la période : univers, tradables, bêta, styles, secteurs, score f-271."""
    from . import backtest as B
    from . import f04 as F4
    from . import pipeline_modeles as PM
    from . import ridge_moyenne as RM
    from . import variantes_ridge as VR
    pred = RM.previsions(periode, "f-132_estimations")
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    pp = PM.params_f271()
    dates = prep["dates"]
    forms = []
    for eom in sorted(pred["eom"].unique()):
        eom = pd.Timestamp(eom)
        f = int(np.searchsorted(dates.values, np.datetime64(eom, "ns"), side="right"))
        if f not in prep["formations"]:
            continue
        ctx = prep["formations"][f]
        forms.append({"eom": eom, "f": f, "L": dates[f - 1], "ctx": ctx, "tradable": VR.masque_tradable(ctx, pp)})
    return {"prep": prep, "formations": forms, "permnos": prep["permnos"].astype(np.int64)}


def rang_centre(x: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    if ok.sum() > 1:
        out[ok] = (pd.Series(x[ok]).rank().to_numpy() - 1) / (ok.sum() - 1) - 0.5
    return out


def residu(s: np.ndarray, masque: np.ndarray, ctx: dict, f271: np.ndarray | None = None) -> np.ndarray:
    """Résidu en coupe sur bêta ex ante, quatre styles, secteurs (et score f-271), sur `masque`."""
    out = np.full(len(s), np.nan)
    if masque.sum() < N_MIN:
        return out
    sect = ctx["secteur"][masque].astype(int)
    codes = np.unique(sect)
    blocs = [np.nan_to_num(ctx["beta_ex_ante"][masque], nan=1.0)[:, None], np.nan_to_num(ctx["styles"][masque]),
             (sect[:, None] == codes[None, :]).astype(float)]
    if f271 is not None:
        blocs.append(np.nan_to_num(f271[masque])[:, None])
    X = np.column_stack(blocs)
    coef, *_ = np.linalg.lstsq(X, s[masque], rcond=None)
    out[masque] = s[masque] - X @ coef
    return out


def rendements_fenetre(prep: dict, f: int, e: int) -> np.ndarray:
    """Rendement composé de la clôture f à la clôture e, sortie comprise pour un titre radié dans la fenêtre."""
    R = prep["R"]
    seg = R[f + 1:e + 1].astype(np.float64)
    r = np.nanprod(1.0 + seg, axis=0) - 1.0
    der = prep["derniere"]
    sortie = prep["sortie"]
    radie = (der >= f + 1) & (der <= e) & ~np.isnan(sortie)
    r[radie] = (1 + r[radie]) * (1 + sortie[radie]) - 1
    jamais = np.all(np.isnan(seg), axis=0)
    r[jamais] = np.nan
    return r


def fins_fenetres(ctxs: dict, coupe: pd.Timestamp) -> list[dict]:
    """Pour chaque formation : indice de fin de chaque horizon, coupé à la dernière séance <= coupe."""
    dates = ctxs["prep"]["dates"]
    dern = int(np.searchsorted(dates.values, np.datetime64(coupe, "ns"), side="right")) - 1
    fs = [fo["f"] for fo in ctxs["formations"]]
    out = []
    for i, fo in enumerate(ctxs["formations"]):
        f = fo["f"]
        fins = {}
        for h, n in HORIZONS.items():
            e = (fs[i + 1] if i + 1 < len(fs) else f + 21) if n is None else f + n
            fins[h] = min(e, dern)
        out.append(fins)
    return out


def ic_mois(s: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """(IC de rang, IC de Pearson borné aux centiles 1 et 99)."""
    ok = ~np.isnan(s) & ~np.isnan(r)
    if ok.sum() < N_MIN:
        return np.nan, np.nan
    a, b = s[ok], r[ok]
    rk = float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])
    a = np.clip(a, *np.percentile(a, [1, 99]))
    b = np.clip(b, *np.percentile(b, [1, 99]))
    pe = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    return rk, pe


def ecart_extremes(s: np.ndarray, r: np.ndarray) -> float:
    ok = ~np.isnan(s) & ~np.isnan(r)
    n = ok.sum()
    if n < N_MIN:
        return np.nan
    q = 10 if n >= 100 else 3
    a, b = s[ok], r[ok]
    rang = pd.qcut(pd.Series(a).rank(method="first"), q, labels=False).to_numpy()
    return float(b[rang == q - 1].mean() - b[rang == 0].mean())


def t_nw(x, retards: int = NW_RETARDS) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, min(retards, n - 1) + 1):
        s += 2 * (1 - l / (retards + 1)) * (e[l:] @ e[:-l]) / n
    return float(x.mean() / math.sqrt(s / n)) if s > 0 else np.nan


def vecteur(ctxs: dict, var: pd.DataFrame, eom: pd.Timestamp, col: str) -> np.ndarray:
    j_de = pd.Series(np.arange(len(ctxs["permnos"])), index=ctxs["permnos"])
    g = var[(var["eom"] == eom) & var[col].notna()]
    g = g[g["permno"].isin(j_de.index)]
    v = np.full(len(ctxs["permnos"]), np.nan)
    v[j_de[g["permno"].to_numpy()].to_numpy()] = g[col].to_numpy()
    return v


def mesures(ctxs: dict, var: pd.DataFrame, coupe: pd.Timestamp, eoms: list) -> pd.DataFrame:
    """IC mensuels (brut, neutralisé, orthogonal à f-271), écart des extrêmes, pour chaque variable et horizon."""
    fins = fins_fenetres(ctxs, coupe)
    lignes = []
    for fo, fin in zip(ctxs["formations"], fins):
        if fo["eom"] not in eoms:
            continue
        ctx, f = fo["ctx"], fo["f"]
        f271 = rang_centre(np.where(ctx["univers"], ctx["signal"], np.nan))
        R = {h: rendements_fenetre(ctxs["prep"], f, e) for h, e in fin.items() if e > f}
        for col in VARIABLES + ["A_f271"]:
            s = f271.copy() if col == "A_f271" else vecteur(ctxs, var, fo["eom"], col)
            if col == "A_f271":                       # A : score f-271 sur l'univers couvert par la carte
                s[np.isnan(vecteur(ctxs, var, fo["eom"], PRINCIPALE))] = np.nan
            m = fo["tradable"] & ~np.isnan(s)
            if m.sum() < N_MIN:
                continue
            rn = residu(s, m, ctx)
            ro = residu(s, m, ctx, None if col == "A_f271" else f271)
            for h, r in R.items():
                rk_b, _ = ic_mois(np.where(m, s, np.nan), r)
                rk_n, pe_n = ic_mois(rn, r)
                rk_o, _ = ic_mois(ro, r)
                lignes.append({"eom": fo["eom"], "variable": col, "horizon": h, "n": int(m.sum()),
                               "ic_rang_brut": rk_b, "ic_rang": rk_n, "ic_pearson": pe_n, "ic_ortho": rk_o,
                               "ecart_extremes": ecart_extremes(rn, r),
                               "jours": int(fin[h] - f)})
    return pd.DataFrame(lignes)


def resume(m: pd.DataFrame) -> pd.DataFrame:
    """Moyennes et t de Newey-West par variable et horizon."""
    out = []
    for (v, h), g in m.groupby(["variable", "horizon"]):
        g = g.sort_values("eom")
        ligne = {"variable": v, "horizon": h, "mois": len(g), "n_moyen": round(g["n"].mean(), 1)}
        for c in ("ic_rang_brut", "ic_rang", "ic_pearson", "ic_ortho", "ecart_extremes"):
            ligne[c] = g[c].mean()
            ligne[f"t_{c}"] = t_nw(g[c].to_numpy())
        ligne["part_mois_positifs"] = float((g["ic_rang"] > 0).mean())
        out.append(ligne)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- portefeuille de recherche

def portefeuille(ctxs: dict, var: pd.DataFrame, coupe: pd.Timestamp, eoms: list) -> pd.DataFrame:
    """Livre neutre mensuel sur F3 carte : 150 + 150, projeté sur l'orthogonal de net, secteurs, bêta, taille."""
    from . import couts as CO
    pc = C.ParamsCouts()
    fins = fins_fenetres(ctxs, coupe)
    nJ = len(ctxs["permnos"])
    prec = np.zeros(nJ)
    adv_prec, vol_prec, grp_prec = np.full(nJ, np.nan), np.full(nJ, np.nan), np.full(nJ, 4, dtype=np.int8)
    lignes = []
    for fo, fin in zip(ctxs["formations"], fins):
        if fo["eom"] not in eoms or fin[HORIZON_REF] <= fo["f"]:
            continue
        ctx, f = fo["ctx"], fo["f"]
        # Correction du 28/10 après la lecture du test (relance technique du même lot) : une ligne sortie dont le volume
        # manque à la nouvelle formation était chiffrée avec un volume de 1 $ ; elle reprend celui de son entrée.
        # Un titre radié pendant le mois n'est plus « vendu » : son rendement de sortie est déjà compté.
        prec = np.where(ctx["cote"], prec, 0.0)
        s = vecteur(ctxs, var, fo["eom"], PRINCIPALE)
        m = fo["tradable"] & ~np.isnan(s)
        N = int(m.sum())
        w = np.zeros(len(s))
        if N >= N_LIVRE_MIN:
            rn = residu(s, m, ctx)
            n = min(N_JAMBE, N // 2)
            idx = np.where(m)[0]
            ordre = idx[np.argsort(rn[idx])]
            courts, longs = ordre[:n], ordre[-n:]
            sel = np.concatenate([longs, courts])
            w0 = np.concatenate([np.full(n, 1.0 / n), np.full(n, -1.0 / n)])
            sect = ctx["secteur"][sel].astype(int)
            codes = np.unique(sect)
            X = np.column_stack([(sect[:, None] == codes[None, :]).astype(float),
                                 np.nan_to_num(ctx["beta_ex_ante"][sel], nan=1.0),
                                 np.log(np.maximum(ctx["me_formation"][sel], 1.0))])
            ws = w0 - X @ np.linalg.lstsq(X, w0, rcond=None)[0]
            ws = ws * 2.0 / np.abs(ws).sum()
            ws = np.clip(ws, -0.05, 0.05)
            w[sel] = ws
        r = rendements_fenetre(ctxs["prep"], f, fin[HORIZON_REF])
        contrib = w * np.nan_to_num(r)
        brut = float(contrib.sum())
        dw = np.abs(w - prec)
        montant = dw * CAPITAL
        adv_ok = np.isfinite(ctx["adv"]) & (ctx["adv"] > 0)
        med = float(np.nanmedian(ctx["adv"][fo["tradable"]]))
        adv = np.where(adv_ok, ctx["adv"], np.where(np.isfinite(adv_prec), adv_prec, med))
        vol = np.where(adv_ok, ctx["vol"], np.where(np.isfinite(vol_prec), vol_prec, ctx["vol"]))
        grp = np.where(adv_ok, ctx["groupe"], grp_prec).astype(np.int8)
        cout = float(CO.cout_ordres(montant, adv, vol, grp, pc).sum()) / CAPITAL
        tenus = w != 0
        adv_prec = np.where(tenus, adv, np.nan)
        vol_prec = np.where(tenus, vol, np.nan)
        grp_prec = np.where(tenus, grp, 4).astype(np.int8)
        k = int(np.argmax(np.abs(contrib)))
        jours = fin[HORIZON_REF] - f
        emprunt = CO.emprunt_quotidien(w, ctx["groupe"], pc.emprunt) * jours
        expo = {"net": float(w.sum()), "brut": float(np.abs(w).sum()),
                "beta": float(np.nansum(w * np.nan_to_num(ctx["beta_ex_ante"], nan=1.0))),
                "secteur_max": float(max([abs(w[ctx["secteur"] == c].sum()) for c in np.unique(ctx["secteur"])] or [0]))}
        lignes.append({"eom": fo["eom"], "n_couverts": N, "positions": int((w != 0).sum()), "rotation": float(dw.sum()),
                       "brut_rend": brut, "couts": cout, "emprunt": emprunt, "net_rend": brut - cout - emprunt,
                       "jours": int(jours), "plus_grosse_ligne_permno": int(ctxs["permnos"][k]),
                       "plus_grosse_ligne_poids": float(w[k]), "plus_grosse_ligne_contrib": float(contrib[k]), **expo})
        prec = w
    return pd.DataFrame(lignes)


def stats_livre(p: pd.DataFrame) -> dict:
    if p.empty:
        return {}
    tous = p
    p = actifs = p[p["positions"] > 0]          # statistiques sur les mois où un livre existe (N >= 200)
    if p.empty:
        return {"mois": len(tous), "mois_investis": 0}
    def sh(x):
        return float(x.mean() / x.std() * math.sqrt(12)) if len(x) > 2 and x.std() > 0 else np.nan
    return {"mois": len(tous), "mois_investis": len(actifs), "rend_brut_an": float(p["brut_rend"].mean() * 12),
            "rend_net_an": float(p["net_rend"].mean() * 12), "vol_an": float(p["net_rend"].std() * math.sqrt(12)),
            "sharpe_brut": sh(p["brut_rend"]), "sharpe_net": sh(p["net_rend"]), "t_net": t_nw(p["net_rend"].to_numpy()),
            "rotation_mois": float(actifs["rotation"].mean()) if len(actifs) else np.nan,
            "couts_an": float(p["couts"].mean() * 12), "emprunt_an": float(p["emprunt"].mean() * 12),
            "positions_moy": float(actifs["positions"].mean()) if len(actifs) else 0,
            "beta_moy": float(actifs["beta"].mean()) if len(actifs) else np.nan,
            "secteur_max_moy": float(actifs["secteur_max"].mean()) if len(actifs) else np.nan}


# --------------------------------------------------------------------------- étapes

def variables_periode(ctxs: dict, nom: str) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    dec = pd.DataFrame([{"eom": fo["eom"], "L": fo["L"]} for fo in ctxs["formations"]])
    var = variables_par_decision(dec)
    var.to_parquet(CACHE / f"variables_{nom}.parquet", index=False)
    return var


def etape_validation() -> None:
    ctxs = contextes("v1920")
    var = variables_periode(ctxs, "v1920")
    eoms = [fo["eom"] for fo in ctxs["formations"] if DEBUT_VALIDATION <= fo["eom"] <= pd.Timestamp("2020-11-30")]
    m = mesures(ctxs, var, FIN_VALIDATION, eoms)
    m.to_csv(CACHE / "ic_mensuels_validation.csv", index=False)
    r = resume(m)
    r.to_csv(SORTIE / "resultats_validation.csv", index=False, float_format="%.4f")
    p = portefeuille(ctxs, var, FIN_VALIDATION, eoms)
    p.to_csv(SORTIE / "livre_validation.csv", index=False, float_format="%.5f")
    (SORTIE / "livre_validation.json").write_text(json.dumps(stats_livre(p), indent=1))
    mm = m[(m["variable"] == PRINCIPALE) & (m["horizon"] == HORIZON_REF)][["eom", "n", "ic_rang", "ic_ortho"]]
    mm.to_csv(SORTIE / "ic_mensuels_validation_principale.csv", index=False, float_format="%.4f")
    print(r[r["horizon"] == HORIZON_REF].to_string())
    print(mm.to_string())
    print(json.dumps(stats_livre(p), indent=1))


def etape_choix() -> None:
    r = pd.read_csv(SORTIE / "resultats_validation.csv")
    mm = pd.read_csv(SORTIE / "ic_mensuels_validation_principale.csv")
    ligne = r[(r["variable"] == PRINCIPALE) & (r["horizon"] == HORIZON_REF)].iloc[0]
    part = float((mm["ic_rang"] > 0).mean())
    candidat = bool(ligne["ic_rang"] > 0 and part >= 0.6)
    choix = {"ecrit": datetime.now(timezone.utc).isoformat(timespec="seconds"), "regle": "sorties/demand_surprise/REGLE.md",
             "variable_principale": PRINCIPALE, "horizon_reference": HORIZON_REF,
             "univers": "tradables f-271 couverts (masque_tradable)", "mesure": "IC de rang neutralisé (bêta, 4 styles, secteurs)",
             "validation": {"mois": int(ligne["mois"]), "ic_rang": round(float(ligne["ic_rang"]), 4),
                            "t": round(float(ligne["t_ic_rang"]), 2), "part_mois_positifs": round(part, 3),
                            "ic_ortho": round(float(ligne["ic_ortho"]), 4)},
             "statut": "candidat" if candidat else "information",
             "lecture_test": "unique, toutes les lignes ensemble, à la demande de l’équipe, quel que soit le statut",
             "critere_test": ["IC de rang neutralisé > 0 avec t >= 2", "IC orthogonal à f-271 > 0 avec t >= 2",
                              "IC de rang moyen > 0 dans au moins 4 des 6 années 2021-2026",
                              "Sharpe net du livre neutre > 0"],
             "etape_7": "calculée seulement si les quatre conditions tiennent",
             "rien_d_autre_choisi": True}
    (SORTIE / "choix.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False))
    print(json.dumps(choix, indent=1, ensure_ascii=False))


def etape_test() -> None:
    temoin = SORTIE / "temoin_test.json"
    if temoin.exists():
        raise SystemExit("le test a déjà été lu : seconde lecture refusée")
    choix = SORTIE / "choix.json"
    suivi = subprocess.run(["git", "-C", str(C.KIT), "log", "-1", "--format=%H %cI", "--", str(choix)],
                           capture_output=True, text=True).stdout.strip()
    sale = subprocess.run(["git", "-C", str(C.KIT), "status", "--porcelain", "--", str(choix)],
                          capture_output=True, text=True).stdout.strip()
    if not choix.exists() or not suivi or sale:
        raise SystemExit("choix.json absent, non committé ou modifié depuis le commit : lecture refusée")
    debut = datetime.now(timezone.utc).isoformat(timespec="seconds")
    temoin.write_text(json.dumps({"debut": debut, "commit_choix": suivi}, indent=1))
    ctxs = contextes("test")
    var = variables_periode(ctxs, "test")
    eoms = [fo["eom"] for fo in ctxs["formations"] if fo["eom"] <= pd.Timestamp("2026-07-31")]
    m = mesures(ctxs, var, FIN_TEST, eoms)
    m.to_csv(CACHE / "ic_mensuels_test.csv", index=False)
    r = resume(m)
    m["annee"] = (m["eom"] + pd.offsets.MonthBegin(1)).dt.year
    an = m.groupby(["variable", "horizon", "annee"]).agg(mois=("ic_rang", "size"), ic_rang=("ic_rang", "mean"),
                                                         ic_ortho=("ic_ortho", "mean"),
                                                         ecart_extremes=("ecart_extremes", "mean")).reset_index()
    p = portefeuille(ctxs, var, FIN_TEST, eoms)
    p.to_csv(SORTIE / "livre_test.csv", index=False, float_format="%.5f")
    p["annee"] = (p["eom"] + pd.offsets.MonthBegin(1)).dt.year
    livre_an = p.groupby("annee").agg(mois=("net_rend", "size"), net=("net_rend", "sum"), brut=("brut_rend", "sum"),
                                      rotation=("rotation", "mean")).reset_index()
    cv = couverts_contre_non(ctxs, var, FIN_TEST, eoms)
    fin = datetime.now(timezone.utc).isoformat(timespec="seconds")
    r.to_csv(SORTIE / "test.csv", index=False, float_format="%.4f")
    an.to_csv(SORTIE / "test_annuel.csv", index=False, float_format="%.4f")
    livre_an.to_csv(SORTIE / "livre_test_annuel.csv", index=False, float_format="%.5f")
    (SORTIE / "livre_test.json").write_text(json.dumps(stats_livre(p), indent=1))
    cv.to_csv(SORTIE / "couverts_test.csv", index=False, float_format="%.5f")
    temoin.write_text(json.dumps({"debut": debut, "fin": fin, "commit_choix": suivi}, indent=1))
    print(r[r["horizon"] == HORIZON_REF].to_string())
    print(an[(an["variable"] == PRINCIPALE) & (an["horizon"] == HORIZON_REF)].to_string())
    print(json.dumps(stats_livre(p), indent=1))
    print(cv.describe().to_string())


def etape_test_livre() -> None:
    """Relance technique du livre seul, sur le même lot que la lecture unique, après correction du coût (déclarée)."""
    temoin = SORTIE / "temoin_test.json"
    t = json.loads(temoin.read_text()) if temoin.exists() else {}
    if "fin" not in t or "relance_livre" in t:
        raise SystemExit("relance refusée : le test n'a pas été lu, ou la relance a déjà eu lieu")
    ctxs = contextes("test")
    var = pd.read_parquet(CACHE / "variables_test.parquet")
    eoms = [fo["eom"] for fo in ctxs["formations"] if fo["eom"] <= pd.Timestamp("2026-07-31")]
    p = portefeuille(ctxs, var, FIN_TEST, eoms)
    p.to_csv(SORTIE / "livre_test.csv", index=False, float_format="%.5f")
    st = {"tout": stats_livre(p), "sans_janvier_2021": stats_livre(p[p["eom"] != pd.Timestamp("2020-12-31")])}
    (SORTIE / "livre_test.json").write_text(json.dumps(st, indent=1))
    p["annee"] = (p["eom"] + pd.offsets.MonthBegin(1)).dt.year
    p.groupby("annee").agg(mois=("net_rend", "size"), net=("net_rend", "sum"), brut=("brut_rend", "sum"),
                           couts=("couts", "sum"), rotation=("rotation", "mean")).reset_index().to_csv(
        SORTIE / "livre_test_annuel.csv", index=False, float_format="%.5f")
    t["relance_livre"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    temoin.write_text(json.dumps(t, indent=1))
    print(json.dumps(st, indent=1))
    print(p.sort_values("plus_grosse_ligne_contrib", key=abs).tail(5)[["eom", "plus_grosse_ligne_permno", "plus_grosse_ligne_poids", "plus_grosse_ligne_contrib", "brut_rend", "couts"]])


def couverts_contre_non(ctxs: dict, var: pd.DataFrame, coupe: pd.Timestamp, eoms: list) -> pd.DataFrame:
    """Rendement à un mois des tradables couverts par la carte moins non couverts : brut et dans les cases secteur x taille."""
    fins = fins_fenetres(ctxs, coupe)
    lignes = []
    for fo, fin in zip(ctxs["formations"], fins):
        if fo["eom"] not in eoms or fin[HORIZON_REF] <= fo["f"]:
            continue
        ctx = fo["ctx"]
        lie = ~np.isnan(vecteur(ctxs, var, fo["eom"], "lie_carte")) if "lie_carte" in var else None
        if lie is None:
            continue
        r = rendements_fenetre(ctxs["prep"], fo["f"], fin[HORIZON_REF])
        m = fo["tradable"] & ~np.isnan(r)
        if (m & lie).sum() < N_MIN or (m & ~lie).sum() < N_MIN:
            continue
        brut = np.nanmean(r[m & lie]) - np.nanmean(r[m & ~lie])
        cle = ctx["secteur"].astype(int) * 10 + ctx["groupe"].astype(int)
        d = pd.DataFrame({"cle": cle[m], "r": r[m], "c": lie[m]})
        d["r_dm"] = d["r"] - d.groupby("cle")["r"].transform("mean")
        apparie = d.loc[d["c"], "r_dm"].mean() - d.loc[~d["c"], "r_dm"].mean()
        lignes.append({"eom": fo["eom"], "n_couverts": int((m & lie).sum()), "n_non": int((m & ~lie).sum()),
                       "ecart_brut": float(brut), "ecart_apparie": float(apparie)})
    return pd.DataFrame(lignes)


def main() -> int:
    etape = sys.argv[1] if len(sys.argv) > 1 else ""
    SORTIE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if etape == "validation":
        etape_validation()
    elif etape == "choix":
        etape_choix()
    elif etape == "test":
        etape_test()
    elif etape == "test-livre":
        etape_test_livre()
    elif etape == "audit":
        from . import demand_surprise_audit as AU
        AU.main()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
