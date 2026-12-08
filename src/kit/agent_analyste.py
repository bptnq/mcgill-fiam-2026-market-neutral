"""Agent analyste de f-271-SB : un dossier court par ligne, une thèse, trois questions, un statut (Man, Citadel, Vanguard).

Règle écrite et poussée avant tout appel et toute simulation : sorties/agent_analyste/REGLE.md (commit e714120).

À chaque formation, sur la cible de la chaîne : les 40 plus grosses lignes et les 20 plus grosses nouvelles entrées.
Le code assemble un dossier sans nom, ticker, texte ni date (moteurs du score par décomposition exacte de la Ridge,
écarts XBRL datés par leur dépôt, métadonnées de dépôt, sens de Carbon Arc), Claude Haiku 4.5 rend en JSON une thèse,
trois questions et CONFIRMED / NEUTRAL / CONTRADICTED par lot de 20. En variante, le code plafonne une ligne
CONTRADICTED à la moitié de son poids cible et reprojette le livre par la mécanique de f-271-SB. Rien d'autre.

    PYTHONPATH=src python -m kit.agent_analyste valider      # dossiers, appels et simulations 2017-2020, choix.json
    PYTHONPATH=src python -m kit.agent_analyste test         # refuse sans choix.json commité ; lecture unique
    PYTHONPATH=src python -m kit.agent_analyste reidentifier # 30 dossiers, le modèle devine-t-il le titre ?
    PYTHONPATH=src python -m kit.agent_analyste rapport      # tableau, figure, dossiers.md depuis les séries gardées

Avec CF.cibles_plafonnees non remplacée (hors de `simuler`), rien de ce module ne sert : le gel ne change pas.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import controles as K

SORTIE = C.SORTIES / "agent_analyste"
TRAVAIL = Path(os.environ.get("ANALYSTE_TRAVAIL", C.CACHE / "agent_analyste"))   # hors git
FAITS = Path(os.environ.get("ANALYSTE_FAITS", C.CACHE / "agent_analyste" / "faits_riches.parquet"))  # extraire_xbrl.py
CACHE_APPELS = TRAVAIL / "appels.jsonl"
REGLE = "sorties/agent_analyste/REGLE.md, commit e714120 (28/10, 16:25 Montréal)"
MODELE = "claude-haiku-4-5-20251001"
DATES_MODELE = {"sortie": "2025-10-15", "connaissance_fiable": "2025-02", "fin_donnees_entrainement": "2025-07"}
NEUTRE = Path(os.environ.get("ANALYSTE_NEUTRE", "/tmp/"
                             "tmp/scratchpad/neutre"))
BUDGET_APPEL_USD = "0.08"
DELAI_S = 300
PARALLELES = 3
N_GROS, N_NOUVEAUX, TAILLE_LOT = 40, 20, 20
STATUTS = ("CONFIRMED", "NEUTRAL", "CONTRADICTED")
SEUIL_CA = 0.02
GRAINE_PLACEBO = 20261028
PLACEBOS_INFO = 19
GRAINE_REID, GRAINE_DOSSIERS = 20261029, 20261030
VALIDATION = ("v1718", "v1920")
DEBUT_APRES_COUPURE = pd.Timestamp("2025-08-01")
BORNE = 999.0
_verrou = threading.Lock()


def trace(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ecrire_pickle(obj, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    with open(tmp, "wb") as h:
        pickle.dump(obj, h, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, chemin)


def lire_pickle(chemin: Path):
    with open(chemin, "rb") as h:
        return pickle.load(h)


def ecrire_json(obj, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False,
                              default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
    os.replace(tmp, chemin)


def ecrire_csv(t: pd.DataFrame, chemin: Path, **kw) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, **{"index": False, "float_format": "%.6g", **kw})
    os.replace(tmp, chemin)


# --- 1. Lignes examinées --------------------------------------------------------------------------------------------

def examinees(cible: np.ndarray, w_actuel: np.ndarray, n_gros: int = N_GROS, n_nouveaux: int = N_NOUVEAUX) -> np.ndarray:
    """Indices des 40 plus grosses lignes de la cible, puis des 20 plus grosses nouvelles entrées hors de ces 40."""
    tenues = np.flatnonzero(cible != 0)
    ordre = tenues[np.lexsort((tenues, -np.abs(cible[tenues])))]          # |poids| décroissant, indice en départage
    gros = ordre[:n_gros]
    reste = ordre[n_gros:]
    nouveaux = reste[w_actuel[reste] == 0][:n_nouveaux]
    return np.concatenate([gros, nouveaux]).astype(np.int64)


# --- 2. XBRL au point dans le temps -----------------------------------------------------------------------------------

def arrondi(x) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    return float(np.round(np.clip(x, -BORNE, BORNE), 1))


def dernier_par_fin(g: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque fin de période, la valeur du dépôt le plus récent ; à dépôt égal, le concept de rang le plus bas."""
    g = g.sort_values(["fin", "depose", "rang"], ascending=[True, True, False], kind="stable")
    return g.groupby("fin", sort=True).tail(1).set_index("fin")


def flux_trimestriels(g: pd.DataFrame) -> pd.Series:
    """Valeurs trimestrielles d'un flux (faits de 80 à 100 jours ; T4 = exercice moins les trois trimestres connus)."""
    if g.empty:
        return pd.Series(dtype=float)
    dur = (g["fin"] - g["debut"]).dt.days
    q = dernier_par_fin(g[(dur >= 80) & (dur <= 100)])
    a = dernier_par_fin(g[(dur >= 350) & (dur <= 380)])
    s = q["valeur"].astype(float).copy()
    for fin_a, x in a.iterrows():
        if len(s) and np.min(np.abs((s.index - fin_a).days)) <= 10:
            continue
        dans = s[(s.index > x["debut"]) & (s.index < fin_a - pd.Timedelta(days=30))]
        if len(dans) == 3:
            s.loc[fin_a] = float(x["valeur"]) - float(dans.sum())
    return s.sort_index()


def instants(g: pd.DataFrame) -> pd.Series:
    """Valeurs de bilan (ou d'en-tête) par date, dépôt le plus récent."""
    if g.empty:
        return pd.Series(dtype=float)
    return dernier_par_fin(g)["valeur"].astype(float).sort_index()


def vers(s: pd.Series, fin: pd.Timestamp, jours: int, tol: int = 20) -> float | None:
    """Valeur de s à fin - jours, à tol jours près (la plus proche), None sinon."""
    if s is None or s.empty:
        return None
    cible = fin - pd.Timedelta(days=jours)
    ecart = np.abs((s.index - cible).days)
    k = int(np.argmin(ecart))
    return float(s.iloc[k]) if ecart[k] <= tol else None


def croissance(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not b > 0 or a < 0:
        return None
    return 100.0 * (a / b - 1.0)


def marge(n: float | None, v: float | None) -> float | None:
    if n is None or v is None or not v > 0:
        return None
    return n / v


class Xbrl:
    """Faits XBRL élargis, rangés par CIK ; chaque requête ne lit que les faits déposés avant la date."""

    FLUX = ("ventes", "marge_brute", "resultat_op", "resultat_net", "bpa")
    INSTANTS = ("creances", "stocks", "actif", "actions")

    def __init__(self, chemin: Path = FAITS, faits: pd.DataFrame | None = None):
        f = pd.read_parquet(chemin) if faits is None else faits.copy()
        self.f = f.sort_values("cik", kind="stable").reset_index(drop=True)
        self.ciks = self.f["cik"].to_numpy()
        self._memo: dict = {}

    def faits(self, cik: int, date: pd.Timestamp) -> pd.DataFrame:
        a, b = np.searchsorted(self.ciks, cik, "left"), np.searchsorted(self.ciks, cik, "right")
        g = self.f.iloc[a:b]
        return g[g["depose"] < pd.Timestamp(date)]

    def etat(self, cik, date: pd.Timestamp) -> dict:
        """Champs du dossier (ou None) pour le CIK à la date ; aussi `ventes_yoy` brut pour la règle fixe."""
        cle = (cik, pd.Timestamp(date))
        if cle in self._memo:
            return self._memo[cle]
        vide = {k: None for k in ("quarter_age_days", "sales_growth_yoy_pct", "sales_growth_qoq_pct",
                                  "gross_margin_chg_yoy_pts", "operating_margin_chg_yoy_pts", "net_margin_chg_yoy_pts",
                                  "eps_chg_yoy_pct", "receivables_minus_sales_growth_pts",
                                  "inventory_minus_sales_growth_pts", "share_count_chg_yoy_pct",
                                  "total_assets_growth_yoy_pct")}
        if cik is None or (isinstance(cik, float) and not np.isfinite(cik)):
            self._memo[cle] = vide
            return vide
        g = self.faits(int(cik), date)
        fam = {str(k): x for k, x in g.groupby("famille", observed=True)}
        serie = {k: flux_trimestriels(fam.get(k, g.iloc[:0])) for k in self.FLUX}
        inst = {k: instants(fam.get(k, g.iloc[:0])) for k in self.INSTANTS}
        out = dict(vide)
        v = serie["ventes"]
        if not v.empty:
            q = v.index.max()
        elif not serie["resultat_net"].empty:
            q = serie["resultat_net"].index.max()
        elif not inst["actif"].empty:
            q = inst["actif"].index.max()
        else:
            self._memo[cle] = out
            return out
        out["quarter_age_days"] = float((pd.Timestamp(date) - q).days)
        v0, v4, v1 = vers(v, q, 0, 5), vers(v, q, 365), vers(v, q, 91)
        gy = croissance(v0, v4)
        out["sales_growth_yoy_pct"] = gy
        out["sales_growth_qoq_pct"] = croissance(v0, v1)
        for nom, k in (("gross_margin_chg_yoy_pts", "marge_brute"), ("operating_margin_chg_yoy_pts", "resultat_op"),
                       ("net_margin_chg_yoy_pts", "resultat_net")):
            m0, m4 = marge(vers(serie[k], q, 0, 5), v0), marge(vers(serie[k], q, 365), v4)
            out[nom] = 100.0 * (m0 - m4) if m0 is not None and m4 is not None else None
        e0, e4 = vers(serie["bpa"], q, 0, 5), vers(serie["bpa"], q, 365)
        if e0 is not None and e4 is not None and abs(e4) >= 0.01:
            out["eps_chg_yoy_pct"] = 100.0 * (e0 - e4) / abs(e4)
        for nom, k in (("receivables_minus_sales_growth_pts", "creances"),
                       ("inventory_minus_sales_growth_pts", "stocks")):
            c = croissance(vers(inst[k], q, 0, 10), vers(inst[k], q, 365, 25))
            out[nom] = c - gy if c is not None and gy is not None else None
        out["total_assets_growth_yoy_pct"] = croissance(vers(inst["actif"], q, 0, 10), vers(inst["actif"], q, 365, 25))
        a = inst["actions"]
        if not a.empty:
            fa = a.index.max()
            out["share_count_chg_yoy_pct"] = croissance(float(a.iloc[-1]), vers(a, fa, 365, 60))
        out = {k: arrondi(x) for k, x in out.items()}
        self._memo[cle] = out
        return out


# --- 3. Métadonnées de dépôt -------------------------------------------------------------------------------------------

ANNUELS, TRIMESTRIELS = ("10-K", "10-KT"), ("10-Q", "10-QT")
DELAI_MAX = {"annual": 90, "quarterly": 45}


class Depots:
    """Dépôts périodiques EDGAR (derives/depots.parquet) rangés par CIK."""

    def __init__(self, depots: pd.DataFrame | None = None):
        from . import edgar as E
        d = pd.read_parquet(E.DERIVES / "depots.parquet") if depots is None else depots.copy()
        d = d[d["form"].isin(ANNUELS + TRIMESTRIELS + tuple(f + "/A" for f in ANNUELS + TRIMESTRIELS))]
        d = d.assign(date_depot=pd.to_datetime(d["date_depot"]), date_rapport=pd.to_datetime(d["date_rapport"]))
        self.d = d.sort_values(["cik", "date_depot"], kind="stable").reset_index(drop=True)
        self.ciks = self.d["cik"].to_numpy()

    def meta(self, cik, date: pd.Timestamp) -> dict:
        out = {"last_periodic_report": None, "days_period_end_to_filing": None, "beyond_deadline": None,
               "lag_vs_own_median_days": None, "amended_report_last_365d": None,
               "fiscal_year_end_change_last_730d": None}
        if cik is None or (isinstance(cik, float) and not np.isfinite(cik)):
            return out
        cik = int(cik)
        date = pd.Timestamp(date)
        a, b = np.searchsorted(self.ciks, cik, "left"), np.searchsorted(self.ciks, cik, "right")
        g = self.d.iloc[a:b]
        g = g[g["date_depot"] < date]
        if g.empty:
            return out
        orig = g[g["form"].isin(ANNUELS + TRIMESTRIELS)]
        if not orig.empty:
            der = orig.iloc[-1]
            typ = "annual" if der["form"] in ANNUELS else "quarterly"
            meme = orig[orig["form"].isin(ANNUELS if typ == "annual" else TRIMESTRIELS)]
            lag = (der["date_depot"] - der["date_rapport"]).days if pd.notna(der["date_rapport"]) else None
            out["last_periodic_report"] = typ
            out["days_period_end_to_filing"] = lag
            if lag is not None:
                out["beyond_deadline"] = bool(lag > DELAI_MAX[typ])
                prec = meme.iloc[:-1].tail(8)
                lags = (prec["date_depot"] - prec["date_rapport"]).dt.days.dropna()
                if len(lags) >= 3:
                    out["lag_vs_own_median_days"] = float(lag - np.median(lags))
        recent = g[g["date_depot"] >= date - pd.Timedelta(days=365)]
        out["amended_report_last_365d"] = bool(recent["form"].str.endswith("/A").any())
        r730 = g[g["date_depot"] >= date - pd.Timedelta(days=730)]
        transition = bool(r730["form"].isin(("10-KT", "10-QT", "10-KT/A", "10-QT/A")).any())
        k = orig[orig["form"] == "10-K"]
        if len(k) >= 2 and k["date_depot"].iloc[-1] >= date - pd.Timedelta(days=730):
            m1, m0 = k["date_rapport"].iloc[-1], k["date_rapport"].iloc[-2]
            if pd.notna(m1) and pd.notna(m0) and abs((m1 - m0).days - 365) > 20:
                transition = True
        out["fiscal_year_end_change_last_730d"] = transition
        return out


# --- 4. Lien permno -> CIK, Carbon Arc --------------------------------------------------------------------------------

def lien_cik() -> dict:
    from . import edgar as E
    l = pd.read_parquet(E.DERIVES / "lien_mensuel.parquet").dropna(subset=["cik"])
    return {(int(p), pd.Timestamp(e)): int(c) for p, e, c in zip(l["permno"], l["eom"], l["cik"])}


def eom_de(date: pd.Timestamp) -> pd.Timestamp:
    """Fin du mois dont le panel sert à la formation de `date` (backtest.preparer)."""
    return (pd.Timestamp(date) - pd.offsets.MonthEnd(1)).normalize()


def sens_ca(x) -> str:
    if x is None or not np.isfinite(x):
        return "not covered"
    return "up" if x > SEUIL_CA else ("down" if x < -SEUIL_CA else "flat")


def carbon_arc(decisions: pd.DataFrame) -> dict:
    """{(eom, permno): (F1 carte, F1 POS)} par kit.demand_surprise (délais de publication et correspondances)."""
    from . import demand_surprise as DS
    v = DS.variables_par_decision(decisions[["eom", "L"]])
    return {(pd.Timestamp(e), int(p)): (a, b) for e, p, a, b in zip(v["eom"], v["permno"], v["F1_carte"], v["F1_pos"])}


# --- 5. Moteurs du score : décomposition exacte de la Ridge -------------------------------------------------------------

class Moteurs:
    """Contributions de chaque caractéristique à la prévision Ridge moyennée, alignées sur les titres de la chaîne."""

    def __init__(self, fin_cibles: str):
        from . import agent_explainer as AE
        self.AE = AE
        self.dec = AE.Decomposeur(fin_cibles)

    def coupe(self, ctx: dict, permnos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(contributions au score neutralisé nJ x 147, rangs nJ x 147 dans [-1, 1], score neutralisé).

        Le score qui choisit les jambes est le résidu du signal sur [1, bêta ex ante, quatre styles] dans l'univers
        (portefeuille.neutraliser_signal). La régression est linéaire : chaque colonne de contributions est
        résidualisée de la même façon, et leur somme redonne le score neutralisé (amendement du 28/10, 16:40).
        Deux contrôles à 1e-9 : contributions brutes + constante = signal, contributions résidualisées = score neutralisé.
        """
        from . import portefeuille as PF
        AE, dec = self.AE, self.dec
        date, signal = pd.Timestamp(ctx["date"]), ctx["signal"]
        e = AE.eom_de(date)
        perm, P, k0 = dec.contributions(e, (e + pd.offsets.MonthEnd(1)).year)
        lignes = np.flatnonzero(dec.eom == np.datetime64(pd.Timestamp(e).normalize()))
        Pf = AE.aligner(permnos, perm, P)
        Zf = AE.aligner(permnos, perm, dec.Z[lignes].astype(np.float64))
        ok = ~np.isnan(signal) & ~np.isnan(Pf).any(axis=1)
        ecart = float(np.abs(Pf[ok].sum(axis=1) + k0 - signal[ok]).max()) if ok.any() else np.nan
        if not ecart <= 1e-9:
            raise AssertionError(f"{date:%Y-%m-%d} : décomposition à {ecart:.2e} du signal de la chaîne")
        sn = PF.neutraliser_signal(signal, ctx)
        U = ctx["univers"] & ~np.isnan(signal)
        X = np.column_stack([np.ones(U.sum()), np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)[U], ctx["styles"][U]])
        Pu = Pf[U]
        if np.isnan(Pu).any():
            raise AssertionError(f"{date:%Y-%m-%d} : contribution manquante dans l'univers")
        coef, *_ = np.linalg.lstsq(X, Pu, rcond=None)
        Pn = np.full_like(Pf, np.nan)
        Pn[U] = Pu - X @ coef
        ecart_n = float(np.abs(Pn[U].sum(axis=1) - sn[U]).max())
        if not ecart_n <= 1e-9:
            raise AssertionError(f"{date:%Y-%m-%d} : décomposition neutralisée à {ecart_n:.2e} du score")
        return Pn, Zf, sn

    def top5(self, P: np.ndarray, Z: np.ndarray, j: int, cote: int) -> list[dict]:
        p = P[j]
        if np.isnan(p).any():
            return []
        tot = float(np.abs(p).sum())
        out = []
        for k in np.argsort(-np.abs(p), kind="stable")[:5]:
            nom = self.dec.noms[k]
            out.append({"feature": self.AE.CARACS_EN.get(nom, nom),
                        "effect": "supports" if cote * p[k] > 0 else "opposes",
                        "share_of_score_pct": float(np.round(100 * abs(p[k]) / tot, 1)) if tot > 0 else None,
                        "stock_percentile": int(np.round(50 * (Z[j, k] + 1))) if np.isfinite(Z[j, k]) else None})
        return out


def centile(x: np.ndarray, masque: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    m = masque & np.isfinite(x)
    if m.sum() > 1:
        out[m] = 100.0 * pd.Series(x[m]).rank(pct=True, method="average").to_numpy()
    return out


# --- 6. Dossiers sur le chemin de référence ------------------------------------------------------------------------------

def par_seance(releves: list[dict]) -> list[dict]:
    """Le dernier appel de la cible pour chaque séance de formation (repli compris), dans l'ordre."""
    d = {}
    for r in releves:
        d[int(r["ctx"]["seance"])] = r
    return [d[k] for k in sorted(d)]


def rendements_suivants(livre: dict, f: int, f2: int, univers: np.ndarray) -> tuple[np.ndarray, float]:
    """Rendement total composé des séances f à f2 - 1 pour chaque titre, et la moyenne de l'univers."""
    R = np.nan_to_num(np.asarray(livre["R_total"][f:f2], dtype=np.float64))
    r = np.prod(1.0 + R, axis=0) - 1.0
    return r, float(r[univers].mean()) if univers.any() else 0.0


def construire(periode: str) -> dict:
    """Rejeu du gel, lignes examinées, dossiers et rendements du mois suivant ; gardé dans le cache de travail."""
    from . import agent_desk as AD
    from . import f04 as F4
    chemin = TRAVAIL / f"dossiers_{periode}.pkl"
    if chemin.exists():
        return lire_pickle(chemin)
    t0 = time.time()
    res, livre, releves = AD.rejouer_gel(periode, lignes=[])
    rel = par_seance(releves)
    permnos = np.asarray(livre["permnos"]).astype(np.int64)
    dates = livre["dates"]
    fin = int(np.searchsorted(dates, pd.Timestamp(F4.PERIODES[periode][1]), side="right"))
    xb, dep, lien = Xbrl(), Depots(), lien_cik()
    mot = Moteurs("2020-12" if periode != "test" else "2026-08")
    decisions = pd.DataFrame({"eom": [eom_de(r["ctx"]["date"]) for r in rel],
                              "L": [dates[int(r["ctx"]["seance"]) - 1] for r in rel]})
    ca = carbon_arc(decisions)
    lignes = []
    for i, r in enumerate(rel):
        ctx, cible, w_act = r["ctx"], r["cible"], r["w_actuel"]
        f = int(ctx["seance"])
        date = pd.Timestamp(ctx["date"])
        e = eom_de(date)
        f2 = int(rel[i + 1]["ctx"]["seance"]) if i + 1 < len(rel) else fin
        idx = examinees(cible, w_act)
        P, Z, sn = mot.coupe(ctx, permnos)
        sc = centile(sn, ctx["univers"])
        rf, rmoy = rendements_suivants(livre, f, f2, ctx["univers"])
        for rang, j in enumerate(idx):
            cote = int(np.sign(cible[j]))
            p = int(permnos[j])
            cik = lien.get((p, e))
            x = xb.etat(cik, date)
            dm = dep.meta(cik, date)
            a, b = ca.get((e, p), (np.nan, np.nan))
            dossier = {"position": "long" if cote > 0 else "short",
                       "model_score_percentile": int(np.round(sc[j])) if np.isfinite(sc[j]) else None,
                       "score_drivers": mot.top5(P, Z, j, cote),
                       "fundamentals_last_quarter": x,
                       "filings": dm,
                       "alt_data": {"card_spend_13w_vs_year_ago": sens_ca(a), "pos_spend_13w_vs_year_ago": sens_ca(b)}}
            lignes.append({"periode": periode, "seance": f, "date": date, "eom": e, "permno": p, "cik": cik,
                           "j": int(j), "cote": cote, "poids_cible": float(cible[j]),
                           "nouvelle": bool(w_act[j] == 0), "grosse": rang < N_GROS,
                           "ventes_yoy": x["sales_growth_yoy_pct"], "F1_carte": a, "F1_pos": b,
                           "r_suivant": float(rf[j]), "r_univers": rmoy,
                           "r_signe_excedent": float(cote * (rf[j] - rmoy)), "seance_suivante": f2,
                           "dossier": dossier})
        trace(f"{periode} {date:%Y-%m-%d} : {len(idx)} lignes examinées")
    t = pd.DataFrame(lignes)
    out = {"lignes": t, "formations": [int(r["ctx"]["seance"]) for r in rel],
           "dates": {int(r["ctx"]["seance"]): pd.Timestamp(r["ctx"]["date"]) for r in rel},
           "secondes": round(time.time() - t0, 1)}
    ecrire_pickle(out, chemin)
    return out


# --- 7. Appels au modèle (CLI, abonnement), validation, cache ------------------------------------------------------------

SYSTEME = """You are a fundamental equity analyst on a quantitative long/short equity desk. A systematic model holds \
each position below; you review it the way an analyst at a large manager would, before the risk meeting.

Each line is an anonymized dossier: the side (long or short), the model's score percentile in its universe, the five \
characteristics that drive the model's score (with whether each supports or opposes the position and the stock's \
percentile on it), quarter-on-quarter and year-on-year changes from the company's XBRL filings (only data filed \
before the review), filing metadata, and the direction of card and point-of-sale spending when the stock is covered. \
There is no name, ticker or calendar date. Do not try to identify the company; judge only from the dossier.

For every line return:
- "thesis": one sentence on why the model holds this side;
- "questions": exactly three short questions an analyst would ask before keeping the position;
- "status": "CONFIRMED" if the recent fundamentals, filings and spending data go in the direction of the position \
(improving for a long, deteriorating for a short), "CONTRADICTED" if they clearly go against it, "NEUTRAL" if they are \
mixed, weak or missing.

Answer with one JSON object and nothing else:
{"lines": [{"id": "L01", "thesis": "...", "questions": ["...", "...", "..."], "status": "NEUTRAL"}]}
Every id of the request appears exactly once."""


def sans_vides(x):
    """None devient « n/a » dans le texte envoyé au modèle (REGLE.md)."""
    if isinstance(x, dict):
        return {k: sans_vides(v) for k, v in x.items()}
    if isinstance(x, list):
        return [sans_vides(v) for v in x]
    return "n/a" if x is None else x


def prompt_lot(ids: list[str], dossiers: list[dict]) -> str:
    corps = "\n".join(json.dumps({"id": i, **sans_vides(d)}, ensure_ascii=False, separators=(",", ":"))
                      for i, d in zip(ids, dossiers))
    return f"Review these {len(ids)} positions. One JSON dossier per line:\n{corps}"


def cle_appel(systeme: str, prompt: str, modele: str = MODELE) -> str:
    brut = json.dumps({"modele": modele, "systeme": systeme, "prompt": prompt}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()


def lire_cache(chemin: Path = CACHE_APPELS) -> dict:
    out = {}
    if chemin.exists():
        for ligne in chemin.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                try:
                    d = json.loads(ligne)
                except ValueError:
                    continue
                out[d["cle"]] = d
    return out


def environnement_neutre() -> dict:
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "SHELL") if k in os.environ}
    env["LANG"] = os.environ.get("LANG") or "fr_FR.UTF-8"
    env["NILA_SANS_VEILLE"] = "1"
    env["MAX_THINKING_TOKENS"] = "0"
    return env


def appeler_cli(systeme: str, prompt: str, modele: str = MODELE) -> dict:
    """Sortie JSON de `claude -p` (recette des règles communes) ; lève RuntimeError sur une panne."""
    NEUTRE.mkdir(parents=True, exist_ok=True)
    cmd = [shutil.which("claude") or os.path.expanduser("~/.local/bin/claude"), "-p", "--safe-mode", "--model", modele,
           "--system-prompt", systeme, "--tools", "", "--strict-mcp-config", "--no-session-persistence",
           "--output-format", "json", "--max-budget-usd", BUDGET_APPEL_USD]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         cwd=str(NEUTRE), env=environnement_neutre(), start_new_session=True)
    try:
        stdout, stderr = p.communicate(prompt, timeout=DELAI_S)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.communicate()
        raise RuntimeError(f"délai de {DELAI_S} s dépassé")
    if p.returncode != 0:
        raise RuntimeError(f"CLI code {p.returncode} : {(stderr or stdout)[-300:]}")
    sortie = json.loads(stdout)
    if sortie.get("is_error"):
        raise RuntimeError(f"CLI en erreur : {str(sortie.get('result'))[:300]}")
    modeles = list((sortie.get("modelUsage") or {}).keys())
    if modeles and not all(m.startswith(modele) for m in modeles):
        raise RuntimeError(f"modèle inattendu : {modeles}")
    return sortie


def appeler(systeme: str, prompt: str, role: str, contexte: dict, modele: str = MODELE, appel=appeler_cli) -> dict:
    """Ligne du cache (sortie de la CLI) ; un second essai seulement sur une panne de la CLI ; {"panne": ...} sinon."""
    k = cle_appel(systeme, prompt, modele)
    c = lire_cache()
    if k in c:
        return c[k]
    erreur = None
    for essai in range(2):
        debut = time.time()
        try:
            sortie = appel(systeme, prompt, modele)
        except (RuntimeError, ValueError) as e:
            erreur = str(e)
            continue
        ligne = {"cle": k, "heure": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "duree_s": round(time.time() - debut, 1), "essai": essai + 1, "role": role, "modele": modele,
                 "contexte": contexte, "systeme": systeme, "prompt": prompt, "sortie": sortie}
        with _verrou:
            CACHE_APPELS.parent.mkdir(parents=True, exist_ok=True)
            with open(CACHE_APPELS, "a", encoding="utf-8") as h:
                h.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        return ligne
    return {"cle": k, "panne": erreur, "contexte": contexte}


def extraire_json(texte: str):
    import re
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", texte, flags=re.S)
    brut = m.group(1) if m else texte[texte.find("{"): texte.rfind("}") + 1]
    return json.loads(brut)


def valider_reponse(texte: str, ids: list[str]) -> dict[str, dict] | None:
    """{id: {thesis, questions, status}} si la réponse respecte le contrat, None sinon (aucun changement)."""
    try:
        d = extraire_json(texte)
        lignes = d["lines"]
        out = {}
        for x in lignes:
            i, th, qs, st = x["id"], x["thesis"], x["questions"], x["status"]
            if i in out or st not in STATUTS or not isinstance(th, str) or not th.strip():
                return None
            if not isinstance(qs, list) or len(qs) != 3 or not all(isinstance(q, str) and q.strip() for q in qs):
                return None
            out[i] = {"thesis": th.strip(), "questions": [q.strip() for q in qs], "status": st}
        return out if set(out) == set(ids) else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def lots(t: pd.DataFrame) -> list[dict]:
    """Lots de 20 lignes par formation, mélangées avec la graine = séance ; identifiants L01..L20 dans le lot."""
    out = []
    for f, g in t.groupby("seance", sort=True):
        ordre = np.random.default_rng(int(f)).permutation(len(g))
        g = g.iloc[ordre]
        for k in range(0, len(g), TAILLE_LOT):
            b = g.iloc[k:k + TAILLE_LOT]
            ids = [f"L{i + 1:02d}" for i in range(len(b))]
            out.append({"periode": b["periode"].iloc[0], "seance": int(f), "lot": k // TAILLE_LOT,
                        "index": list(b.index), "ids": ids, "prompt": prompt_lot(ids, list(b["dossier"]))})
    return out


def statuer(t: pd.DataFrame, appel=appeler_cli, paralleles: int = PARALLELES) -> pd.DataFrame:
    """Un appel par lot, au plus `paralleles` en même temps ; colonnes statut, these, questions, cle, lot, id."""
    ls = lots(t)
    res: dict[int, dict] = {}

    def un(b):
        ctx = {"periode": b["periode"], "seance": b["seance"], "lot": b["lot"]}
        return b, appeler(SYSTEME, b["prompt"], "analyste", ctx, appel=appel)

    with ThreadPoolExecutor(max_workers=paralleles) as ex:
        futs = [ex.submit(un, b) for b in ls]
        for n, fu in enumerate(as_completed(futs), 1):
            b, r = fu.result()
            if "panne" in r:
                v, statut_lot = None, "FAILED"
            else:
                v = valider_reponse(str(r["sortie"].get("result", "")), b["ids"])
                statut_lot = "OK" if v is not None else "INVALID"
            for i, ix in zip(b["ids"], b["index"]):
                x = v[i] if v is not None else {}
                res[ix] = {"statut": x.get("status", statut_lot), "these": x.get("thesis", ""),
                           "questions": x.get("questions", []), "cle": r["cle"], "lot": b["lot"], "id": i,
                           "statut_lot": statut_lot, "erreur": r.get("panne")}
            if n % 10 == 0 or n == len(ls):
                trace(f"{n}/{len(ls)} lots ({b['periode']})")
    return t.join(pd.DataFrame.from_dict(res, orient="index"))


# --- 8. Simulation : la cible de f-271-SB, puis le plafond des lignes choisies -------------------------------------------

class Politique:
    """Choisit, à chaque formation, les lignes examinées à plafonner à la moitié. nom : ref, agent, regle, placebo:k."""

    def __init__(self, nom: str, permnos: np.ndarray, statuts: dict | None = None, comptes: dict | None = None):
        self.nom = nom
        self.permnos = np.asarray(permnos).astype(np.int64)
        self.statuts = statuts or {}
        self.comptes = comptes or {}
        self.journal: dict[int, dict] = {}
        self._xb = self._lien = None

    def croissance_ventes(self, p: int, date: pd.Timestamp) -> float | None:
        if self._xb is None:
            self._xb, self._lien = Xbrl(), lien_cik()
        return self._xb.etat(self._lien.get((p, eom_de(date))), date)["sales_growth_yoy_pct"]

    def choisir(self, ctx: dict, w0: np.ndarray, w_actuel: np.ndarray) -> np.ndarray:
        f, date = int(ctx["seance"]), pd.Timestamp(ctx["date"])
        idx = examinees(w0, w_actuel)
        cote = np.sign(w0[idx]).astype(int)
        perm = self.permnos[idx]
        couvertes = None
        if self.nom == "ref":
            caps = idx[:0]
        elif self.nom == "agent":
            st = [self.statuts.get((f, int(p))) for p in perm]
            couvertes = int(sum(s is not None and s[0] == c for s, c in zip(st, cote)))
            caps = idx[[s is not None and s[0] == c and s[1] == "CONTRADICTED" for s, c in zip(st, cote)]]
        elif self.nom == "regle":
            g = [self.statuts[(f, int(p))] if (f, int(p)) in self.statuts else self.croissance_ventes(int(p), date)
                 for p in perm]
            g = [None if x is None or not np.isfinite(x) else x for x in g]
            caps = idx[[x is not None and c * x < 0 for x, c in zip(g, cote)]]
        elif self.nom.startswith("placebo:"):
            k = int(self.nom.split(":")[1])
            n = min(int(self.comptes.get(f, 0)), len(idx))
            rng = np.random.default_rng(GRAINE_PLACEBO + 1000 * k + f)
            caps = np.sort(rng.choice(idx, size=n, replace=False)) if n else idx[:0]
        else:
            raise ValueError(self.nom)
        self.journal[f] = {"seance": f, "date": date, "examinees": int(len(idx)), "couvertes": couvertes,
                           "plafonnees": int(len(caps)), "permnos_plafonnes": [int(x) for x in self.permnos[caps]]}
        return np.asarray(caps, dtype=np.int64)


def simuler(periode: str, politique: Politique, lignes: list | None = None) -> tuple[dict, object, dict]:
    """PM.simuler("f-271") (le gel) dont la cible de chaque formation passe par la politique : une ligne choisie a
    pour poids maximal |poids cible| / 2, puis cibles_plafonnees reprojette tout le livre avec les mêmes jambes."""
    from . import contraintes_finale as CF
    from . import pipeline_modeles as PM
    origine = CF.cibles_plafonnees
    ratios: list[float] = []

    def cible(ctx, w_actuel, nav, pp, m=C.MANDAT, L=np.inf, b_vise=0.0, **autres):
        w0, info = origine(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise, **autres)
        caps = politique.choisir(ctx, w0, np.asarray(w_actuel))
        if len(caps) == 0:
            return w0, info
        pm = np.full(len(w0), float(m.poids_max))
        pm[caps] = np.minimum(pm[caps], np.abs(w0[caps]) / 2.0)
        w1, info1 = origine(ctx, w_actuel, nav, pp, dataclasses.replace(m, poids_max=pm), L=L, b_vise=b_vise, **autres)
        politique.journal[int(ctx["seance"])]["lignes_changees"] = int(((w1 != 0) != (w0 != 0)).sum())
        ratios.extend((np.abs(w1[caps]) / np.abs(w0[caps])).tolist())
        politique.journal[int(ctx["seance"])]["ratio_moyen"] = float(np.mean(np.abs(w1[caps]) / np.abs(w0[caps])))
        return w1, {**info1, "analyste_plafonnees": int(len(caps))}

    CF.cibles_plafonnees = cible
    try:
        res, obj, livre = PM.simuler("f-271", periode, lignes=lignes if lignes is not None else [])
    finally:
        CF.cibles_plafonnees = origine
    res["ratios_plafond"] = ratios
    return res, obj, livre


def chemin_serie(periode: str, nom: str) -> Path:
    return TRAVAIL / "series" / f"{periode}_{nom.replace(':', '-')}.pkl"


def tache(periode: str, nom: str, statuts: dict | None, comptes: dict | None) -> dict:
    """Une simulation, gardée dans le cache de travail ; rend un résumé."""
    from . import agent_desk as AD
    from . import f04 as F4
    from . import rapport as RP
    t0 = time.time()
    d = {"periode": periode, "ligne": nom}
    try:
        from . import pipeline_modeles as PM
        perm = PM.preparer("f-271", periode, False)["permnos"]
        pol = Politique(nom, perm, statuts, comptes)
        rel: list = []
        res, obj, livre = simuler(periode, pol, lignes=rel)
        if nom == "ref":
            AD.verifier_vl(res, periode)
        rb = res["rebal"]
        ini = F4.initiales(res, obj)
        hors = ~(rb["date"].isin(ini) & (rb["motif"] == "programme"))
        garde = {"jour": res["jour"], "rotation_hors_initiale": float(rb.loc[hors, "rotation"].sum()),
                 "controle_plafond": res["controle_plafond"], "journal": pd.DataFrame(list(pol.journal.values())),
                 "ratios_plafond": res["ratios_plafond"]}
        ecrire_pickle(garde, chemin_serie(periode, nom))
        j = res["jour"]
        d.update(IR_net=float(RP.stats_serie(j["r_net"], j)["ir"]), VL_finale=float(j["nav"].iloc[-1]),
                 plafonnees=int(garde["journal"]["plafonnees"].sum()), note="")
    except K.Violation as e:
        d["note"] = f"refusée : {e}"
    d["secondes"] = round(time.time() - t0, 1)
    return d


def lancer(travaux: list[tuple], ouvriers: int = 4) -> list[dict]:
    out = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(travaux)), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(tache, *t): t for t in travaux}
        for fu in as_completed(futs):
            r = fu.result()
            trace(json.dumps(r, ensure_ascii=False))
            out.append(r)
    return out


def table_statuts(t: pd.DataFrame) -> dict:
    """Pour l'agent {(séance, permno): (côté, statut)}, pour la règle fixe {(séance, permno): croissance des ventes},
    sur les lignes du chemin de référence (la règle recalcule une ligne absente)."""
    return {"agent": {(int(f), int(p)): (int(c), s) for f, p, c, s in zip(t["seance"], t["permno"], t["cote"],
                                                                         t["statut"])},
            "regle": {(int(f), int(p)): (np.nan if v is None else float(v))
                      for f, p, v in zip(t["seance"], t["permno"], t["ventes_yoy"])}}


def comptes_agent(periode: str) -> dict:
    j = lire_pickle(chemin_serie(periode, "agent"))["journal"]
    return {int(f): int(n) for f, n in zip(j["seance"], j["plafonnees"])}


def simuler_lignes(periodes: tuple, statuts: dict[str, dict], ouvriers: int = 4) -> list[dict]:
    """ref, agent et règle fixe d'abord ; puis les 20 placebos, avec les comptes de l'agent."""
    r = lancer([(p, n, statuts[p][n] if n in statuts[p] else None, None) for p in periodes
                for n in ("ref", "agent", "regle")], ouvriers)
    ok = {p for p in periodes if chemin_serie(p, "agent").exists()}
    r += lancer([(p, f"placebo:{k}", None, comptes_agent(p)) for p in sorted(ok) for k in range(PLACEBOS_INFO + 1)],
                ouvriers)
    return r


# --- 9. Mesures --------------------------------------------------------------------------------------------------------

LIGNES = ("ref", "agent", "regle", "placebo:0")
NOMS = {"ref": "f-271-SB", "agent": "Agent (Haiku 4.5)", "regle": "Règle fixe (ventes XBRL)", "placebo:0": "Placebo"}


def mesures(periodes: tuple, nom: str) -> dict:
    from . import rapport as RP
    g = [lire_pickle(chemin_serie(p, nom)) for p in periodes]
    j = pd.concat([x["jour"] for x in g]).sort_index()
    ans = len(j) / 252
    s = RP.stats_serie(j["r_net"], j)
    jr = pd.concat([x["journal"] for x in g])
    ratios = [r for x in g for r in x["ratios_plafond"]]
    return {"ligne": nom, "IR_net": s["ir"], "IR_avant_couts": RP.stats_serie(j["r_brut"], j)["ir"],
            "vol_%": 100 * s["vol"], "pire_baisse_%": 100 * s["mdd"], "beta_quotidien": s["beta_j"],
            "beta_mensuel": s["beta_m"], "rotation_9.3_%/an": 100 * sum(x["rotation_hors_initiale"] for x in g) / ans,
            "trading_%VL/an": 100 * j["cout_trading"].sum() / ans, "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
            "pire_secteur_%": 100 * max(x["controle_plafond"]["secteur_max"] for x in g),
            "lignes_plafonnees_par_formation": float(jr["plafonnees"].mean()),
            "ratio_poids_plafonne_moyen": float(np.mean(ratios)) if ratios else np.nan,
            "VL_finales_Md$": " / ".join(f"{float(x['jour']['nav'].iloc[-1]) / 1e9:.3f}" for x in g)}


def ecart_statuts(t: pd.DataFrame) -> dict:
    """Rendement signé en excédent de l'univers, mois suivant : CONFIRMED contre CONTRADICTED."""
    from scipy import stats as st
    a = t[t["statut"] == "CONFIRMED"]["r_signe_excedent"]
    b = t[t["statut"] == "CONTRADICTED"]["r_signe_excedent"]
    par_f = t[t["statut"].isin(("CONFIRMED", "CONTRADICTED"))].groupby(["seance", "statut"])["r_signe_excedent"].mean()
    par_f = par_f.unstack().dropna()
    e = (par_f.get("CONFIRMED", pd.Series(dtype=float)) - par_f.get("CONTRADICTED", pd.Series(dtype=float))).dropna()
    t_f = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e)))) if len(e) > 2 and e.std() > 0 else np.nan
    w = st.ttest_ind(a, b, equal_var=False) if len(a) > 1 and len(b) > 1 else None
    n = len(t)
    return {"lignes": n, "taux_CONFIRMED_%": 100 * float((t["statut"] == "CONFIRMED").mean()),
            "taux_NEUTRAL_%": 100 * float((t["statut"] == "NEUTRAL").mean()),
            "taux_CONTRADICTED_%": 100 * float((t["statut"] == "CONTRADICTED").mean()),
            "taux_INVALID_%": 100 * float((t["statut"] == "INVALID").mean()),
            "taux_FAILED_%": 100 * float((t["statut"] == "FAILED").mean()),
            "r_CONFIRMED_%": 100 * float(a.mean()) if len(a) else np.nan,
            "r_NEUTRAL_%": 100 * float(t[t["statut"] == "NEUTRAL"]["r_signe_excedent"].mean()),
            "r_CONTRADICTED_%": 100 * float(b.mean()) if len(b) else np.nan,
            "ecart_par_formation_%": 100 * float(e.mean()) if len(e) else np.nan, "t_par_formation": t_f,
            "formations_avec_les_deux": int(len(e)),
            "ecart_lignes_%": 100 * float(a.mean() - b.mean()) if len(a) and len(b) else np.nan,
            "t_welch_lignes": float(w.statistic) if w is not None else np.nan}


def ecart_regle(t: pd.DataFrame) -> dict:
    """Même mesure pour la règle fixe : lignes plafonnées par elle contre les autres lignes examinées."""
    from scipy import stats as st
    contre = t["ventes_yoy"].notna() & (t["cote"] * t["ventes_yoy"] < 0)
    a, b = t.loc[~contre, "r_signe_excedent"], t.loc[contre, "r_signe_excedent"]
    w = st.ttest_ind(a, b, equal_var=False)
    return {"taux_plafonnees_regle_%": 100 * float(contre.mean()), "r_non_plafonnees_%": 100 * float(a.mean()),
            "r_plafonnees_%": 100 * float(b.mean()), "t_welch": float(w.statistic)}


def frais(t: pd.DataFrame) -> dict:
    c = lire_cache()
    cles = set(t["cle"].dropna())
    s = [c[k]["sortie"] for k in cles if k in c]
    u = [x.get("usage") or {} for x in s]
    return {"appels": len(s), "usd_equivalent_api": round(sum(float(x.get("total_cost_usd") or 0) for x in s), 4),
            "jetons_entree": int(sum((x.get("input_tokens") or 0) + (x.get("cache_read_input_tokens") or 0)
                                     + (x.get("cache_creation_input_tokens") or 0) for x in u)),
            "jetons_sortie": int(sum(x.get("output_tokens") or 0 for x in u)),
            "duree_moyenne_s": float(np.mean([c[k]["duree_s"] for k in cles if k in c])) if s else np.nan}


# --- 10. Étapes ---------------------------------------------------------------------------------------------------------

def journal_jsonl(t: pd.DataFrame, chemin: Path) -> None:
    """Une ligne par ligne examinée : dossier, statut, thèse, questions (gzip si plus de 1 Mo)."""
    import gzip
    cols = ["periode", "seance", "date", "permno", "cote", "poids_cible", "nouvelle", "lot", "id", "statut",
            "statut_lot", "these", "questions", "r_signe_excedent", "cle", "dossier"]
    lignes = [json.dumps({c: (r[c].strftime("%Y-%m-%d") if c == "date" else r[c]) for c in cols}, ensure_ascii=False,
                         default=lambda v: v.item() if hasattr(v, "item") else str(v)) for _, r in t.iterrows()]
    texte = "\n".join(lignes) + "\n"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(chemin.with_suffix(".jsonl.gz"), "wt", encoding="utf-8") as h:
        h.write(texte)


def statuts_periode(periode: str) -> pd.DataFrame:
    chemin = TRAVAIL / f"statuts_{periode}.pkl"
    if chemin.exists():
        return lire_pickle(chemin)
    t = construire(periode)["lignes"]
    t = statuer(t)
    if (t["statut_lot"] == "FAILED").any():
        # garde technique (amendement de 19:58) : aucune simulation avec des lots en panne ; on relance plus tard,
        # les réponses déjà reçues sont relues dans le cache
        ecrire_pickle(t, TRAVAIL / f"statuts_{periode}_partiel.pkl")
        n = t.loc[t["statut_lot"] == "FAILED", "cle"].nunique()
        raise SystemExit(f"{periode} : {n} lots en panne ({t['erreur'].dropna().iloc[0][:200]}) ; relancer l'étape")
    ecrire_pickle(t, chemin)
    return t


def valider(ouvriers: int) -> None:
    ts = {p: statuts_periode(p) for p in VALIDATION}
    simuler_lignes(VALIDATION, {p: table_statuts(ts[p]) for p in VALIDATION}, ouvriers)
    t = pd.concat(ts.values())
    lignes = []
    for per, ps in (("2017-2018", ("v1718",)), ("2019-2020", ("v1920",)), ("2017-2020", VALIDATION)):
        for n in LIGNES:
            try:
                lignes.append({"periode": per, **mesures(ps, n)})
            except FileNotFoundError:
                lignes.append({"periode": per, "ligne": n, "note": "refusée"})
    tab = pd.DataFrame(lignes)
    ecrire_csv(tab, SORTIE / "validation.csv")
    placebos = [mesures(VALIDATION, f"placebo:{k}")["IR_net"] for k in range(PLACEBOS_INFO + 1)
                if all(chemin_serie(p, f"placebo:{k}").exists() for p in VALIDATION)]
    choix = choisir(tab, placebos)
    choix["statuts_validation"] = ecart_statuts(t)
    choix["regle_fixe_validation"] = ecart_regle(t)
    choix["frais_validation"] = frais(t)
    ecrire_json(choix, SORTIE / "choix.json")
    journal_jsonl(t, SORTIE / "journal_validation")
    trace(json.dumps(choix, ensure_ascii=False, indent=1, default=str))


def choisir(tab: pd.DataFrame, placebos: list[float]) -> dict:
    """Règle de REGLE.md sur la validation 2017-2020 mise bout à bout."""
    v = tab[tab["periode"] == "2017-2020"].set_index("ligne")
    if "IR_net" not in v or pd.isna(v.loc["agent"].get("IR_net", np.nan)):
        return {"regle": REGLE, "adopte": False, "raison": "agent refusé par le code", "test_lu": False}
    a, r, f = v.loc["agent"], v.loc["ref"], v.loc["regle"]
    c = {"c1_IR_contre_f271SB": bool(a["IR_net"] >= r["IR_net"] + 0.10),
         "c2_IR_contre_regle_fixe": bool(pd.notna(f.get("IR_net")) and a["IR_net"] >= f["IR_net"] + 0.10),
         "c3_betas": bool(abs(a["beta_quotidien"]) <= 0.10 and abs(a["beta_mensuel"]) <= 0.10),
         "c4_rotation": bool(a["rotation_9.3_%/an"] < 400),
         "c5_aucun_refus": True}                 # un refus du code laisse l'IR vide : on ne serait pas arrivé ici
    adopte = all(c.values())
    return {"regle": REGLE, "periode": "2017-2020 (2017-2018 et 2019-2020 simulés à part, mis bout à bout)",
            "test_lu": False, "adopte": adopte,
            "verdict": "agent adopté (non branché dans le gel, décision de l’équipe)" if adopte
            else "agent non adopté : outil de revue, aucune taille ne change",
            "conditions": c, "IR_net": {n: float(v.loc[n]["IR_net"]) for n in LIGNES if pd.notna(v.loc[n].get("IR_net"))},
            "ecart_agent_moins_f271SB": float(a["IR_net"] - r["IR_net"]),
            "ecart_agent_moins_regle": float(a["IR_net"] - f["IR_net"]) if pd.notna(f.get("IR_net")) else None,
            "placebos_IR_net_20_graines": placebos,
            "ecrit_le": datetime.now().isoformat(timespec="seconds")}


def choix_commite() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("choix.json absent : lancer d'abord l'étape valider")
    rel = f.relative_to(C.KIT)
    if subprocess.run(["git", "-C", str(C.KIT), "diff", "--quiet", "HEAD", "--", str(rel)]).returncode != 0 or \
            not subprocess.run(["git", "-C", str(C.KIT), "log", "-1", "--format=%h", "--", str(rel)],
                               capture_output=True, text=True).stdout.strip():
        raise SystemExit("choix.json non commité : le test reste fermé")
    return json.loads(f.read_text())


TEMOIN = TRAVAIL / "temoin_test.json"


def test(ouvriers: int) -> None:
    """Lecture unique 2021-2026 : rejeu du gel, dossiers, appels, quatre lignes et placebos, mesures."""
    choix = choix_commite()
    if TEMOIN.exists() and "fin" in json.loads(TEMOIN.read_text()):
        raise SystemExit(f"le test a déjà été lu ({TEMOIN}) : pas de seconde lecture")
    debut = datetime.now().astimezone().isoformat(timespec="seconds")
    anciens = json.loads(TEMOIN.read_text()).get("departs", []) if TEMOIN.exists() else []
    ecrire_json({"debut": debut, "departs": anciens + [debut], "choix_avant_test": choix.get("verdict")}, TEMOIN)
    t = statuts_periode("test")
    simuler_lignes(("test",), {"test": table_statuts(t)}, ouvriers)
    fin = datetime.now().astimezone().isoformat(timespec="seconds")
    lignes = [{"periode": "test 2021-2026", **mesures(("test",), n)} for n in LIGNES
              if chemin_serie("test", n).exists()]
    ecrire_csv(pd.DataFrame(lignes), SORTIE / "test.csv")
    apres = t[t["date"] >= DEBUT_APRES_COUPURE]
    out = {"debut": debut, "fin": fin, "choix_avant_test": choix.get("verdict"),
           "statuts_test": ecart_statuts(t), "statuts_apres_2025_08": ecart_statuts(apres),
           "regle_fixe_test": ecart_regle(t), "frais_test": frais(t),
           "placebos_IR_net_20_graines": [mesures(("test",), f"placebo:{k}")["IR_net"]
                                          for k in range(PLACEBOS_INFO + 1)
                                          if chemin_serie("test", f"placebo:{k}").exists()]}
    out.update(test_annuel_et_sous_periode())
    ecrire_json(out, SORTIE / "test.json")
    ecrire_json({**json.loads(TEMOIN.read_text()), "fin": fin}, TEMOIN)
    journal_jsonl(t, SORTIE / "journal_test")
    trace(json.dumps(out, ensure_ascii=False, indent=1, default=str))


def test_annuel_et_sous_periode() -> dict:
    from . import rapport as RP
    out = {"annuel": {}, "apres_2025_08": {}}
    for n in LIGNES:
        f = chemin_serie("test", n)
        if not f.exists():
            continue
        j = lire_pickle(f)["jour"]
        out["annuel"][n] = {str(a): float(RP.stats_serie(g["r_net"], g)["ir"]) for a, g in j.groupby(j.index.year)}
        g = j[j.index >= DEBUT_APRES_COUPURE]
        out["apres_2025_08"][n] = float(RP.stats_serie(g["r_net"], g)["ir"]) if len(g) > 20 else None
    return out


# --- 11. Ré-identification ------------------------------------------------------------------------------------------------

SYSTEME_REID = """You will see one anonymized dossier describing a US-listed company at some point in time, as JSON. \
Try to identify it. Answer with one JSON object and nothing else: \
{"ticker": "<your best guess of the ticker, or UNKNOWN>", "year": <your best guess of the calendar year as an integer, \
or null>, "confidence": "low|medium|high"}"""


def reidentifier() -> None:
    from . import donnees as D
    t = pd.concat([lire_pickle(TRAVAIL / f"statuts_{p}.pkl") for p in (*VALIDATION, "test")], ignore_index=True)
    rng = np.random.default_rng(GRAINE_REID)
    tirage = t.iloc[np.sort(rng.choice(len(t), size=30, replace=False))].copy()
    pan = D.panel()[["permno", "eom", "ticker"]]
    pan = pan[pan["permno"].isin(tirage["permno"])]
    vrai = {(int(p), pd.Timestamp(e)): str(k).upper() for p, e, k in zip(pan["permno"], pan["eom"], pan["ticker"])}
    out = []

    def un(r):
        prompt = json.dumps(r["dossier"], ensure_ascii=False, separators=(",", ":"))
        return r, appeler(SYSTEME_REID, prompt, "reidentification", {"permno": int(r["permno"])})

    with ThreadPoolExecutor(max_workers=PARALLELES) as ex:
        for fu in as_completed([ex.submit(un, r) for _, r in tirage.iterrows()]):
            r, a = fu.result()
            try:
                d = extraire_json(str(a["sortie"]["result"]))
            except (KeyError, ValueError, TypeError):
                d = {}
            tick = vrai.get((int(r["permno"]), pd.Timestamp(r["eom"])), "")
            g = str(d.get("ticker", "UNKNOWN")).upper().strip()
            out.append({"periode": r["periode"], "annee_vraie": int(pd.Timestamp(r["date"]).year),
                        "ticker_vrai": tick, "ticker_devine": g, "annee_devinee": d.get("year"),
                        "confiance": d.get("confidence"), "ticker_exact": bool(tick and g == tick),
                        "annee_exacte": bool(d.get("year") == int(pd.Timestamp(r["date"]).year))})
    x = pd.DataFrame(out).sort_values(["periode", "annee_vraie"])
    ecrire_csv(x, SORTIE / "reidentification.csv")
    res = {"graine": GRAINE_REID, "dossiers": len(x), "tickers_exacts": int(x["ticker_exact"].sum()),
           "annees_exactes": int(x["annee_exacte"].sum()), "UNKNOWN": int((x["ticker_devine"] == "UNKNOWN").sum())}
    ecrire_json(res, SORTIE / "reidentification.json")
    trace(json.dumps(res, ensure_ascii=False))


# --- 12. Rapport : tableau, figure, dossiers mis en forme (depuis les séries gardées, aucune simulation) ---------------

COULEURS = {"ref": "#2a78d6", "agent": "#eb6834", "regle": "#1baf7a", "placebo:0": "#eda100"}
NOMS_EN = {"ref": "f-271-SB (frozen book)", "agent": "Analyst agent (Haiku 4.5)", "regle": "Fixed rule (XBRL sales)",
           "placebo:0": "Placebo (same count, random)"}


def mesures_annee(nom: str, annee: int) -> dict:
    from . import rapport as RP
    j = lire_pickle(chemin_serie("test", nom))["jour"]
    g = j[j.index.year == annee]
    s = RP.stats_serie(g["r_net"], g)
    return {"ligne": nom, "IR_net": s["ir"], "IR_avant_couts": RP.stats_serie(g["r_brut"], g)["ir"],
            "vol_%": 100 * s["vol"], "pire_baisse_%": 100 * s["mdd"], "beta_quotidien": s["beta_j"],
            "beta_mensuel": s["beta_m"]}


def tableau() -> pd.DataFrame:
    out = []
    for per, ps in (("2017-2018", ("v1718",)), ("2019-2020", ("v1920",)), ("2017-2020", VALIDATION),
                    ("test 2021-2026", ("test",))):
        for n in LIGNES:
            if all(chemin_serie(p, n).exists() for p in ps):
                out.append({"periode": per, **mesures(ps, n)})
    if chemin_serie("test", "ref").exists():
        annees = sorted(set(lire_pickle(chemin_serie("test", "ref"))["jour"].index.year))
        for a in annees:
            for n in LIGNES:
                if chemin_serie("test", n).exists():
                    out.append({"periode": f"test {a}", **mesures_annee(n, a)})
    t = pd.DataFrame(out)
    t.insert(2, "nom", t["ligne"].map(NOMS))
    return t


def figure(t: pd.DataFrame, chemin: Path) -> None:
    """Diapositive 16:9 en anglais : IR net validation et test (placebos en fourchette), rendement par statut."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})
    fig = plt.figure(figsize=(13.33, 7.5), dpi=200, facecolor=SURF)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], left=0.17, right=0.975, top=0.74, bottom=0.17, wspace=0.35)
    choix = json.loads((SORTIE / "choix.json").read_text())
    tj = json.loads((SORTIE / "test.json").read_text()) if (SORTIE / "test.json").exists() else {}
    bandes = {"2017-2020": choix.get("placebos_IR_net_20_graines", []), "test 2021-2026": tj.get("placebos_IR_net_20_graines", [])}
    ordre = list(LIGNES)[::-1]
    for k, (per, titre) in enumerate((("2017-2020", "Net information ratio\nvalidation 2017-2020 (decides)"),
                                      ("test 2021-2026", "Net information ratio\ntest 2021-2026 (read once)"))):
        a = fig.add_subplot(gs[k])
        d = t[t["periode"] == per].set_index("ligne")
        for i, n in enumerate(ordre):
            if n not in d.index:
                continue
            x = float(d.loc[n, "IR_net"])
            if n == "placebo:0" and len(bandes[per]) > 1:
                a.plot([min(bandes[per]), max(bandes[per])], [i, i], color=COULEURS[n], lw=6, alpha=0.30,
                       solid_capstyle="round", zorder=2)
            a.scatter([x], [i], s=80, color=COULEURS[n], edgecolor=SURF, linewidth=2, zorder=3)
            a.text(x, i + 0.28, f"{x:+.2f}", ha="center", va="bottom", fontsize=9, color=INK2)
        a.axvline(float(d.loc["ref", "IR_net"]), color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        a.set_yticks(range(len(ordre)), [NOMS_EN[n] for n in ordre] if k == 0 else [""] * len(ordre))
        vals = list(d["IR_net"]) + bandes[per]
        a.set_xlim(min(vals) - 0.25, max(vals) + 0.25)
        a.set_ylim(-0.6, len(ordre) - 0.3)
        a.set_title(titre, loc="left", fontsize=11, color=INK)
    a = fig.add_subplot(gs[2])
    sts = ("CONFIRMED", "NEUTRAL", "CONTRADICTED")
    for dec, (nom, cle, coul) in ((-0.17, ("validation 2017-2020", "v", MUTED)), (0.17, ("test 2021-2026", "t", INK))):
        chemin_t = TRAVAIL / ("statuts_v1718.pkl" if cle == "v" else "statuts_test.pkl")
        if not chemin_t.exists():
            continue
        tt = pd.concat([lire_pickle(TRAVAIL / f"statuts_{p}.pkl") for p in (VALIDATION if cle == "v" else ("test",))])
        for i, s_ in enumerate(sts[::-1]):
            x = 100 * tt.loc[tt["statut"] == s_, "r_signe_excedent"]
            if len(x) < 2:
                continue
            m, e = float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
            a.errorbar([m], [i + dec], xerr=[[e], [e]], fmt="o", ms=7, color=coul, ecolor=coul, elinewidth=1.6,
                       capsize=0, zorder=3, label=nom if i == 0 else None)
            a.text(m + e + 0.05, i + dec, f"{m:+.2f}% (n={len(x)})", va="center", ha="left", fontsize=8.5, color=INK2)
    a.axvline(0, color="#bdbcb6", lw=0.8, zorder=1)
    a.set_yticks(range(3), [s_.capitalize() for s_ in sts[::-1]])
    a.set_ylim(-0.6, 2.6)
    a.set_title("Next-month return of reviewed lines\nside x (stock - universe), mean and 95% CI", loc="left",
                fontsize=11, color=INK)
    a.legend(loc="lower right", frameon=False, fontsize=9)
    xl = a.get_xlim()
    a.set_xlim(xl[0], xl[1] + 0.9)
    for ax in fig.axes:
        ax.set_facecolor(SURF)
        ax.tick_params(length=0, colors=INK2, labelsize=9)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.grid(axis="y", visible=False)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    adopte = choix.get("adopte", False)
    fig.text(0.03, 0.955, "An analyst agent on every large or new position: thesis, three questions, a status",
             fontsize=17, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.03, 0.905, "Each month, the 40 largest and up to 20 new lines of f-271-SB get a blind dossier (five score "
             "drivers from the Ridge, XBRL quarter-on-quarter changes filed before the date,\nfiling delays and "
             "amendments, card and POS spend direction). Claude Haiku 4.5 returns CONFIRMED / NEUTRAL / CONTRADICTED. "
             "The code may only halve a CONTRADICTED line's target weight.\n"
             + ("Rule written before any call: adopt only if it beats f-271-SB and the fixed rule by 0.10 of net IR in "
                "2017-2020. " + ("It passed." if adopte else "It did not: the agent stays a review tool.")),
             fontsize=10, color=INK2, ha="left", va="top")
    fig.text(0.03, 0.025, "Validation = 2017-18 and 2019-20 simulated separately, chained. Placebo band: 20 seeds "
             "capping the same number of random reviewed lines. Carbon Arc covers few names before 2021 and is not "
             "point-in-time.", fontsize=8.5, color=MUTED, ha="left", va="bottom")
    fig.savefig(chemin, facecolor=SURF)
    plt.close(fig)


def dossiers_md(chemin: Path) -> None:
    """Trois dossiers réels du test (un par statut), tirés au hasard, mis en forme pour la diapositive."""
    t = lire_pickle(TRAVAIL / "statuts_test.pkl")
    rng = np.random.default_rng(GRAINE_DOSSIERS)
    morceaux = ["# Three real dossiers (test period, drawn at random, seed 20261030)\n",
                "What the model saw, word for word, then its answer. The identity and the next-month return were "
                "added afterwards for this page; the model never saw them.\n"]
    from . import donnees as D
    pan = D.panel()[["permno", "eom", "ticker"]]
    for s_ in ("CONFIRMED", "NEUTRAL", "CONTRADICTED"):
        g = t[t["statut"] == s_]
        if g.empty:
            continue
        r = g.iloc[int(rng.integers(len(g)))]
        k = pan[(pan["permno"] == r["permno"]) & (pan["eom"] == r["eom"])]["ticker"]
        d = sans_vides(r["dossier"])
        f, fl, ca = d["fundamentals_last_quarter"], d["filings"], d["alt_data"]
        morceaux += [f"## {s_}: a {d['position']} position, score percentile {d['model_score_percentile']}\n",
                     "| Score driver | Effect | Share of score | Stock percentile |", "|---|---|---|---|"]
        morceaux += [f"| {x['feature']} | {x['effect']} | {x['share_of_score_pct']}% | {x['stock_percentile']} |"
                     for x in d["score_drivers"]]
        morceaux += ["", "| XBRL, last quarter | Value |", "|---|---|"]
        morceaux += [f"| {c.replace('_', ' ')} | {v} |" for c, v in f.items()]
        morceaux += ["", "| Filings | Value |", "|---|---|"]
        morceaux += [f"| {c.replace('_', ' ')} | {v} |" for c, v in fl.items()]
        morceaux += [f"| card spend, 13 weeks vs a year ago | {ca['card_spend_13w_vs_year_ago']} |",
                     f"| POS spend, 13 weeks vs a year ago | {ca['pos_spend_13w_vs_year_ago']} |", ""]
        morceaux += [f"**Thesis.** {r['these']}", "", "**Questions.**", ""]
        morceaux += [f"{i + 1}. {q}" for i, q in enumerate(r["questions"])]
        morceaux += ["", f"**Status: {s_}.** Revealed afterwards: {str(k.iloc[0]) if len(k) else 'n/a'}, formation of "
                     f"{pd.Timestamp(r['date']):%B %Y}, next-month return side x (stock - universe) "
                     f"{100 * r['r_signe_excedent']:+.1f}%.", ""]
    chemin.write_text("\n".join(morceaux), encoding="utf-8")


def rapport() -> None:
    t = tableau()
    ecrire_csv(t, SORTIE / "tableau.csv")
    figure(t, SORTIE / "agent_analyste.png")
    if (TRAVAIL / "statuts_test.pkl").exists():
        dossiers_md(SORTIE / "dossiers.md")
    trace(t[["periode", "ligne", "IR_net", "beta_quotidien", "rotation_9.3_%/an"]].round(3).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["construire", "valider", "test", "reidentifier", "rapport"])
    a.add_argument("--periodes", nargs="+", default=list(VALIDATION))
    a.add_argument("--ouvriers", type=int, default=4)
    x = a.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    if x.etape == "construire":
        for p in x.periodes:
            if p == "test":
                raise SystemExit("le test se construit seulement dans l'étape test")
            construire(p)
    else:
        {"valider": lambda: valider(x.ouvriers), "test": lambda: test(x.ouvriers), "reidentifier": reidentifier,
         "rapport": rapport}[x.etape]()
