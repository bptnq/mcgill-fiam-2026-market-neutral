"""Saisonnalité des rendements (Heston et Sadka 2008 ; Keloharju, Linnainmaa et Nyberg 2016) sur F04 à 271 lignes.
Règle du 25/10 dans JOURNAL.md (commit e434050, 00:03:26), écrite avant tout calcul de rendement.

    PYTHONPATH=src uv run python -m kit.saisonnalite signal      # rendements mensuels, S et sa décomposition
    PYTHONPATH=src uv run python -m kit.saisonnalite controles   # (b) point dans le temps, (c) seas_1_1an, (d) poids nul
    PYTHONPATH=src uv run python -m kit.saisonnalite predire     # Ridge à 148 variables, 2017-2020, contrôle (a)
    PYTHONPATH=src uv run python -m kit.saisonnalite ic          # IC 2017-2020
    PYTHONPATH=src uv run python -m kit.saisonnalite valider     # 2017-2018, 2019-2020, regroupement, part propre, choix
    PYTHONPATH=src uv run python -m kit.saisonnalite test        # refuse sans choix.json committé ; une seule lecture

S du mois t (prévision du mois t + 1) : moyenne par année des rendements du même mois civil que t + 1, années 1 à 10.
Année 1 : `seas_1_1an` du panel ; années 2 à 5 : `seas_2_5an` (compté pour quatre années), sinon les rendements de la
table ; années 6 à 10 : rendements de la table. Table : `ret` du panel depuis 2015-01, et pour 2014-02 à 2014-12 le
`seas_1_1an` de la ligne m + 11, qui ne sert qu'à une formation t >= m + 11. Au moins deux années.
Les étapes `signal` à `valider` ne lisent aucune cible ni aucun rendement de portefeuille postérieur à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import f04 as F4
from . import lot_construction as LC
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import reaction_resultats as RR
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "saisonnalite"
CACHE = C.CACHE / "saisonnalite"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, saisonnalité des rendements, règle committée le 25/10 à 00:03:26 (e434050)"
REFERENCE = "F04"
CONTEXTE = "F03"
LIGNE_RIDGE = "f-120_saison_ridge"
LIGNE_RANG = "f-121_saison_rang25"
LIGNE_SECTEUR = "f-122_saison_secteur_rang25"
LIGNES = {REFERENCE: "kit", CONTEXTE: "kit", LIGNE_RIDGE: "ridge148", LIGNE_RANG: "rang25", LIGNE_SECTEUR: "secteur25"}
CANDIDATS = [LIGNE_RIDGE, LIGNE_RANG, LIGNE_SECTEUR]
POIDS = 0.25
ANNEES_MAX = 10
ANNEES_MIN = 2
ECRETAGE = (0.01, 0.99)
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
TOL_REPRISE = 0.005
PARAMS_271 = F4.SORTIE / "parametres_271.json"
REPRISE_F04 = F4.SORTIE
FACTEURS = ["Market", "Beta Factor", "Size", "Quality", "Momentum", "Dividend Yield", "Earnings Yield",
            "Excess Beta", "Growth", "Leverage", "Liquidity", "Mid Cap", "Value", "Volatility"]
NW_RETARDS = 5
MOIS_CONTROLE = ("2017-06-30", "2019-11-30", "2023-03-31")
COLONNES_SIGNAL = ["S", "n_annees", "a1", "a25", "a610", "n610", "secteur", "S_sect", "S_intra", "rho_sect"]
# signaux d'information des IC : nom -> colonne de la table des signaux
SIGNAUX_IC = {"S": "S", "S_sect": "S_sect", "S_intra": "S_intra", "rho_sect": "rho_sect", "annees_6_10": "a610",
              "seas_1_1an": "a1", "seas_2_5an": "a25"}

trace, ecrire_json, ecrire_pickle, ecrire_parquet = VR.trace, VR.ecrire_json, VR.ecrire_pickle, VR.ecrire_parquet


def ecrire_csv(t: pd.DataFrame, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, chemin)


# --- 1. Rendements mensuels et signal ---------------------------------------------------------------------------------

def mois_entier(eom) -> np.ndarray:
    """Mois en entier (année x 12 + mois - 1)."""
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(eom)))
    return (d.year * 12 + d.month - 1).to_numpy(np.int64)


def ecreter(x: np.ndarray, groupes: np.ndarray, bornes: tuple[float, float] = ECRETAGE) -> np.ndarray:
    """x écrêté aux centiles `bornes` de son groupe, parmi les valeurs finies ; NaN reste NaN."""
    x = np.asarray(x, dtype=np.float64)
    if bornes == (0.0, 1.0):
        return x.copy()
    s, g = pd.Series(x), pd.Series(np.asarray(groupes))
    lo = s.groupby(g).transform(lambda v: v.quantile(bornes[0])).to_numpy()
    hi = s.groupby(g).transform(lambda v: v.quantile(bornes[1])).to_numpy()
    out = np.where(np.isfinite(lo) & (x < lo), lo, x)
    return np.where(np.isfinite(hi) & (out > hi), hi, out)


def table_rendements(p: pd.DataFrame, bornes: tuple[float, float] = ECRETAGE) -> pd.DataFrame:
    """Rendement du mois par titre : `ret` des lignes du panel ; avant le premier mois du panel, `seas_1_1an` de la
    ligne m + 11. Colonnes permno, mois, r (écrêté dans son mois), connu (mois de la ligne qui le porte)."""
    m = mois_entier(p["eom"])
    premier = int(m.min())
    a = pd.DataFrame({"permno": p["permno"].to_numpy(np.int64), "mois": m, "r": p["ret"].to_numpy(np.float64),
                      "connu": m})
    b = pd.DataFrame({"permno": p["permno"].to_numpy(np.int64), "mois": m - 11,
                      "r": p["seas_1_1an"].to_numpy(np.float64), "connu": m})
    b = b[b["mois"] < premier]
    t = pd.concat([a, b], ignore_index=True)
    t = t[np.isfinite(t["r"])].reset_index(drop=True)
    if t.duplicated(["permno", "mois"]).any():
        raise ValueError("table des rendements non unique sur (permno, mois)")
    t["r"] = ecreter(t["r"].to_numpy(), t["mois"].to_numpy(), bornes)
    return t


def rang_centre_groupes(x: np.ndarray, groupes: np.ndarray) -> np.ndarray:
    """Rang moyen centré dans [-1, 1] dans chaque groupe parmi les valeurs finies ; NaN reste NaN."""
    out = np.full(len(x), np.nan)
    for idx in pd.Series(np.arange(len(x))).groupby(np.asarray(groupes)).indices.values():
        out[idx] = RR.rang_centre(np.asarray(x, dtype=np.float64)[idx])
    return out


def signal_saison(p: pd.DataFrame, rend: pd.DataFrame, bornes: tuple[float, float] = ECRETAGE) -> pd.DataFrame:
    """S et sa décomposition pour chaque ligne de `p` (permno, eom, seas_1_1an, seas_2_5an, gics).

    Lit seulement, pour la ligne du mois t, `seas_1_1an` et `seas_2_5an` de cette ligne et les rendements de la table
    aux mois t + 1 - 12k (k = 2 à 10) portés par une ligne de mois au plus t.
    """
    t = mois_entier(p["eom"])
    permno = p["permno"].to_numpy(np.int64)
    a1 = ecreter(p["seas_1_1an"].to_numpy(np.float64), t, bornes)
    a25 = ecreter(p["seas_2_5an"].to_numpy(np.float64), t, bornes)
    cle = rend["permno"].to_numpy(np.int64) * 100_000 + rend["mois"].to_numpy(np.int64)
    s_r = pd.Series(rend["r"].to_numpy(np.float64), index=cle)
    s_c = pd.Series(rend["connu"].to_numpy(np.int64), index=cle)
    R = np.full((len(p), ANNEES_MAX + 1), np.nan)
    ecartes = 0
    for k in range(2, ANNEES_MAX + 1):
        q = permno * 100_000 + (t + 1 - 12 * k)
        r = s_r.reindex(q).to_numpy()
        c = s_c.reindex(q).to_numpy()
        futur = np.isfinite(r) & (c > t)
        ecartes += int(futur.sum())
        R[:, k] = np.where(futur, np.nan, r)
    ok1 = np.isfinite(a1)
    somme = np.where(ok1, a1, 0.0)
    n = ok1.astype(np.float64)
    ok25 = np.isfinite(a25)
    r25 = R[:, 2:6]
    somme += np.where(ok25, 4.0 * a25, np.nansum(r25, axis=1))
    n += np.where(ok25, 4.0, np.isfinite(r25).sum(axis=1))
    r610 = R[:, 6:]
    n610 = np.isfinite(r610).sum(axis=1).astype(np.float64)
    somme += np.nansum(r610, axis=1)
    n += n610
    S = np.where(n >= ANNEES_MIN, somme / np.maximum(n, 1.0), np.nan)
    with np.errstate(invalid="ignore"):
        a610 = np.where(n610 > 0, np.nansum(r610, axis=1) / np.maximum(n610, 1.0), np.nan)
    sect = PF.code_secteur(p["gics"].to_numpy()).astype(np.int64)
    groupe = t * 100 + sect
    s_ser = pd.Series(S)
    S_sect = s_ser.groupby(groupe).transform("mean").to_numpy()
    S_sect = np.where(np.isfinite(S), S_sect, np.nan)
    rho = np.nan_to_num(rang_centre_groupes(S, groupe), nan=0.0)
    out = pd.DataFrame({"permno": permno, "eom": pd.to_datetime(p["eom"]).to_numpy(), "S": S,
                        "n_annees": np.where(n >= ANNEES_MIN, n, np.nan), "a1": a1, "a25": a25, "a610": a610,
                        "n610": n610, "secteur": sect, "S_sect": S_sect, "S_intra": S - S_sect, "rho_sect": rho})
    out.attrs["rendements_futurs_ecartes"] = ecartes
    return out


def lire_panel() -> pd.DataFrame:
    """Colonnes du panel utiles au signal, dans l'ordre de cache/rangs_cles.parquet."""
    cles, _, _ = M.rangs_mensuels()
    p = VR.colonnes_panel(["ret", "seas_1_1an", "seas_2_5an", "gics"])
    p.insert(0, "eom", pd.to_datetime(cles["eom"]).to_numpy())
    p.insert(0, "permno", cles["permno"].to_numpy(np.int64))
    return p


def signaux(force: bool = False) -> pd.DataFrame:
    """Table des signaux de toutes les lignes du panel (cache/saisonnalite/signaux.parquet), ordre de rangs_cles."""
    f = CACHE / "signaux.parquet"
    if f.exists() and not force:
        s = pd.read_parquet(f)
        s["eom"] = pd.to_datetime(s["eom"])
        return s
    t0 = time.time()
    p = lire_panel()
    rend = table_rendements(p)
    ecrire_parquet(rend, CACHE / "rendements.parquet")
    s = signal_saison(p, rend)
    if s.attrs["rendements_futurs_ecartes"]:
        raise K.Violation(f"{s.attrs['rendements_futurs_ecartes']} rendements portés par une ligne postérieure")
    ecrire_parquet(s, f)
    trace(f"signaux : {len(s):,} lignes, S connu sur {s['S'].notna().mean():.1%} ({time.time() - t0:.0f} s)")
    return s


def decrire(s: pd.DataFrame) -> pd.DataFrame:
    """Couverture par année, sans rendement futur : part des lignes avec S, années moyennes, part avec années 6 à 10,
    corrélations de rang moyennes de S avec seas_1_1an et seas_2_5an."""
    lignes = []
    for an, g in s.groupby(s["eom"].dt.year):
        c1 = g.groupby("eom")[["S", "a1"]].apply(lambda x: x["S"].rank().corr(x["a1"].rank())).mean()
        c25 = g.groupby("eom")[["S", "a25"]].apply(lambda x: x["S"].rank().corr(x["a25"].rank())).mean()
        lignes.append({"annee": an, "lignes": len(g), "part_S": float(g["S"].notna().mean()),
                       "annees_moyennes": float(g["n_annees"].mean()), "part_seas_2_5an": float(g["a25"].notna().mean()),
                       "part_annees_6_10": float((g["n610"] > 0).mean()), "annees_6_10_moyennes": float(
                           g.loc[g["n610"] > 0, "n610"].mean()) if (g["n610"] > 0).any() else 0.0,
                       "corr_rang_S_seas_1_1an": float(c1), "corr_rang_S_seas_2_5an": float(c25)})
    return pd.DataFrame(lignes)


# --- 2. Ridge à 148 variables (f-120) ---------------------------------------------------------------------------------

def rang_s(cles: pd.DataFrame, s: pd.DataFrame) -> np.ndarray:
    """148e colonne : rang mensuel dense de S dans [-1, 1], transformation de modele.rangs_mensuels."""
    if not ((s["permno"].to_numpy() == cles["permno"].to_numpy()).all()
            and (pd.to_datetime(s["eom"]).to_numpy() == pd.to_datetime(cles["eom"]).to_numpy()).all()):
        raise ValueError("signaux et rangs_cles ne sont pas dans le même ordre")
    x = s["S"].to_numpy(np.float64)
    out = np.empty(len(x), dtype=np.float32)
    for idx in pd.Series(np.arange(len(x))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(x[idx][:, None])[:, 0].astype(np.float32)
    return out


class ContexteRidge(RR.ContexteRidge):
    """Comme reaction_resultats.ContexteRidge, avec le rang de S comme seule entrée ajoutée aux 147 du kit."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        self.y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        self.Z = np.hstack([X, rang_s(cles, signaux())[:, None]])
        t0 = time.time()
        self.S = VR.Sommes(self.Z, self.y, np.ones(len(self.y)), self.mois_cible)
        trace(f"sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")


def chemin_pred(periode: str, ligne: str) -> Path:
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit(periode: str) -> pd.DataFrame:
    """Prévisions que F04 trade (f04.predictions), avec la cible du mois suivant tirée de rangs_cles."""
    p = F4.predictions(periode)[["permno", "eom", "ridge"]].copy()
    p["eom"] = pd.to_datetime(p["eom"])
    cles, _, _ = M.rangs_mensuels()
    c = cles[["permno", "eom", "ret_exc_lead1m"]].copy()
    c["eom"] = pd.to_datetime(c["eom"])
    return p.merge(c, on=["permno", "eom"], how="left", validate="one_to_one")


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-120 ; contrôle (a) : la référence par les sommes retombe sur les prévisions de F04."""
    periodes = VALIDATION if etape == "validation" else ("test",)
    f_j = SORTIE / ("modele.json" if etape == "validation" else "modele_test.json")
    if f_j.exists() and all(chemin_pred(p, LIGNE_RIDGE).exists() for p in periodes):
        return json.loads(f_j.read_text(encoding="utf-8"))
    ctx = ContexteRidge()
    ref, j_ref = ctx.predire(False, etape)
    controle = {p: VR.controle_reference(ref[p], kit(p), p) for p in periodes}
    alphas = VR.alphas_reference()
    if etape == "validation":
        if abs(j_ref["modele_2021"]["alpha"] / alphas[2021] - 1) > 1e-6:
            raise SystemExit("contrôle (a) : pénalité de 2021 non retrouvée")
    else:
        ecarts = {a: (j_ref[str(a)]["alpha"], alphas[a]) for a in C.ANNEES_TEST
                  if abs(j_ref[str(a)]["alpha"] / alphas[a] - 1) > 1e-6}
        if ecarts:
            raise SystemExit(f"contrôle (a) : pénalités du kit non retrouvées {ecarts}")
    trace(f"contrôle (a) {etape} : {controle}")
    preds, j120 = ctx.predire(True, etape)
    correl = {}
    for p, t in preds.items():
        ecrire_parquet(t, chemin_pred(p, LIGNE_RIDGE))
        a = t[["permno", "eom", "ridge"]].merge(kit(p)[["permno", "eom", "ridge"]], on=["permno", "eom"],
                                                suffixes=("", "_kit"))
        correl[p] = float(a.groupby("eom")[["ridge", "ridge_kit"]].apply(
            lambda g: g["ridge"].rank().corr(g["ridge_kit"].rank())).mean())
    trace(f"corrélation de rang moyenne de f-120 avec la prévision de F04 : {correl}")
    journal = {"reference": {**j_ref, "controle_a": controle}, LIGNE_RIDGE: j120,
               "corr_rang_moyenne_avec_F04": correl}
    SORTIE.mkdir(parents=True, exist_ok=True)
    ecrire_json(f_j, journal)
    return journal


# --- 3. Scores des lignes ---------------------------------------------------------------------------------------------

def melanger(pred: pd.DataFrame, x: pd.DataFrame, col: str, poids: float = POIDS, deja_rang: bool = False
             ) -> pd.DataFrame:
    """Ordre de c = (1 - poids) rho(prévision) + poids rho(x), rho(x) = 0 si x manque ; les valeurs de la prévision
    du mois, triées, sont redistribuées dans cet ordre (égalités départagées par la prévision).

    deja_rang : x est déjà un rang centré (rho_sect) et sert tel quel.
    """
    t = pred[["permno", "eom", "ridge"]].merge(x[["permno", "eom", col]], on=["permno", "eom"], how="left",
                                               validate="one_to_one")
    out = t["ridge"].to_numpy(np.float64).copy()
    for idx in t.groupby("eom").indices.values():
        p = t["ridge"].to_numpy(np.float64)[idx]
        ok = np.isfinite(p)
        i = idx[ok]
        p = p[ok]
        v = t[col].to_numpy(np.float64)[i]
        rx = np.nan_to_num(v if deja_rang else RR.rang_centre(v), nan=0.0)
        c = (1.0 - poids) * RR.rang_centre(p) + poids * rx
        ordre = np.lexsort((p, c))
        out[i[ordre]] = np.sort(p)
    t["ridge"] = out
    return t[["permno", "eom", "ridge"]]


def score(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions passées au moteur pour une ligne (permno, eom, ridge)."""
    mode = LIGNES[ligne]
    if mode == "ridge148":
        t = pd.read_parquet(chemin_pred(periode, LIGNE_RIDGE))[["permno", "eom", "ridge"]]
        t["eom"] = pd.to_datetime(t["eom"])
        return t
    k = kit(periode)
    if mode == "rang25":
        return melanger(k, signaux(), "S")
    if mode == "secteur25":
        return melanger(k, signaux(), "rho_sect", deja_rang=True)
    return k[["permno", "eom", "ridge"]]


# --- 4. IC ------------------------------------------------------------------------------------------------------------

def residu_rang(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Résidu du rang centré de x sur une constante et le rang centré de k."""
    rx, rk = RR.rang_centre(x), RR.rang_centre(k)
    A = np.column_stack([np.ones(len(rk)), rk])
    coef, *_ = np.linalg.lstsq(A, rx, rcond=None)
    return rx - A @ coef


def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels : univers du panel, vendables, neutralisés contre bêta et styles, nets de la prévision du kit."""
    ref = kit(periode)
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = F4.params()
    s = signaux()
    tables = {REFERENCE: ref[["permno", "eom", "ridge"]], LIGNE_RIDGE: score(periode, LIGNE_RIDGE),
              LIGNE_RANG: score(periode, LIGNE_RANG), LIGNE_SECTEUR: score(periode, LIGNE_SECTEUR)}
    for nom, col in SIGNAUX_IC.items():
        tables[nom] = s[["permno", "eom", col]].rename(columns={col: "ridge"})
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    cible = ref[["permno", "eom", "ret_exc_lead1m", "ridge"]].rename(columns={"ridge": "kit"})
    par_eom = {n: dict(tuple(t.groupby("eom"))) for n, t in tables.items()}
    lignes = []
    for eom, g in cible.groupby("eom"):
        f = int(np.searchsorted(dates.values, np.datetime64(eom, "ns"), side="right"))
        if f not in prep["formations"]:
            continue
        c = prep["formations"][f]
        g = g[g["permno"].isin(j_de)]
        jj = g["permno"].map(j_de).to_numpy()
        r = np.full(nJ, np.nan)
        r[jj] = g["ret_exc_lead1m"].to_numpy()
        kv = np.full(nJ, np.nan)
        kv[jj] = g["kit"].to_numpy()
        mt = VR.masque_tradable(c, pp)
        mc = pd.Timestamp(eom) + pd.offsets.MonthEnd(1)
        for nom, d in par_eom.items():
            t = d.get(pd.Timestamp(eom))
            if t is None:
                continue
            u = t.merge(cible[cible["eom"] == eom], on=["permno", "eom"]).dropna(subset=["ridge", "ret_exc_lead1m"])
            t = t[t["permno"].isin(j_de)]
            x = np.full(nJ, np.nan)
            x[t["permno"].map(j_de).to_numpy()] = t["ridge"].to_numpy(dtype=np.float64)
            m = mt & np.isfinite(r) & np.isfinite(x)
            xn = PF.neutraliser_signal(np.where(m, x, np.nan), c, styles=True) if m.sum() > 10 else x
            mk = m & np.isfinite(kv)
            # la prévision du kit nette d'elle-même n'a pas de sens (résidu numérique nul) : pas de colonne pour F04
            net = residu_rang(x[mk], kv[mk]) if mk.sum() > 10 and nom != REFERENCE else np.array([])
            lignes.append({"periode": periode, "quoi": nom, "mois_cible": mc,
                           "univers": RR.correlation_rang(u["ridge"].to_numpy(), u["ret_exc_lead1m"].to_numpy()),
                           "tradables": RR.correlation_rang(x[m], r[m]),
                           "neutralise": RR.correlation_rang(xn[m], r[m]),
                           "net_prevision": RR.correlation_rang(net, r[mk]) if len(net) else np.nan,
                           "n_univers": int(len(u)), "n_tradables": int(m.sum())})
    return pd.DataFrame(lignes)


def resumer_ic(t: pd.DataFrame, groupes: dict) -> pd.DataFrame:
    out = []
    for nom, pers in groupes.items():
        for quoi in t["quoi"].unique():
            g = t[(t["quoi"] == quoi) & t["periode"].isin(pers)]
            d = {"periode": nom, "quoi": quoi, "mois": int(len(g)), "univers_moyen": float(g["n_univers"].mean()),
                 "tradables_moyens": float(g["n_tradables"].mean())}
            for col in ("univers", "tradables", "neutralise", "net_prevision"):
                x = g[col].dropna()
                d[f"ic_{col}"] = float(x.mean()) if len(x) else np.nan
                d[f"t_{col}"] = float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan
            out.append(d)
    return pd.DataFrame(out)


def ic(etape: str = "validation") -> pd.DataFrame:
    periodes = VALIDATION if etape == "validation" else ("test",)
    t = pd.concat([ic_periode(p) for p in periodes], ignore_index=True)
    groupes = ({"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)} if etape == "validation"
               else {"test": ["test"]})
    res = resumer_ic(t, groupes)
    nom = "ic_validation" if etape == "validation" else "ic_test"
    ecrire_csv(t, SORTIE / f"{nom}_mensuel.csv")
    ecrire_csv(res, SORTIE / f"{nom}.csv")
    final = "2017-2020" if etape == "validation" else "test"
    trace("\n" + res[res["periode"] == final].round(3).to_string(index=False))
    return res


# --- 5. Simulations, part propre, regroupement, choix -----------------------------------------------------------------

def params_271():
    """Paramètres de F04 à 271 lignes (parametres_271.json), identiques à f04.params()."""
    pp, opts = F4.charger_parametres(PARAMS_271)
    assert pp == F4.params() and opts["famille"] == "equilibre" and opts["rendement_total"], (pp, opts)
    return pp


def chemin_series(periode: str, ligne: str) -> Path:
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


def mesurer(res: dict, obj) -> dict:
    out = F4.mesurer(res, obj)
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    out["lignes_max"] = int(res["jour"]["n"].max())
    return out


def annuel(res: dict) -> pd.DataFrame:
    a = O.annuel(res)
    j = res["jour"]
    frais = j.groupby(j.index.year).apply(lambda x: 100 * (x["cout_trading"].sum() + x["emprunt"].sum()))
    return a.assign(**{"frais_%": a["annee"].map(frais).to_numpy()})


def statut(ligne: str) -> str:
    return {REFERENCE: "référence", CONTEXTE: "contexte"}.get(ligne, "candidat")


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : score, préparation, simulation, mesures, séries gardées."""
    t0 = time.time()
    prep = B.preparer(score(periode, ligne), "ridge", debut=PERIODES[periode][0])
    out = {"periode": periode, "ligne": ligne, "statut": statut(ligne)}
    famille = "f03" if ligne == CONTEXTE else "equilibre"
    try:
        res, obj = F4.simuler(famille, True, periode, prep, pp=params_271(), nom=ligne)
        ini = F4.initiales(res, obj)
        out.update(mesurer(res, obj), note="")
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                       "initiales": ini, "annuel": annuel(res).assign(ligne=ligne, periode=periode)},
                      chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 5) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/saisonnalite/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "2"
    if a_faire:
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = [ex.submit(executer_ligne, p, n) for p, n in a_faire]
            for fu in futurs:
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                ecrire_csv(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


def regrouper(ligne: str) -> dict:
    """2017-2020 : périodes bout à bout, rotation sans leurs constructions initiales (comme f04.regrouper)."""
    a, b = (lire_series(p, ligne) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """Différence mensuelle de rendement net avec F04 (même référence, donc différence de rendement actif)."""
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for k, x in RR.t_difference(jours[n], jours[REFERENCE]).items():
                t.loc[i, k] = x
    return t


def chemin_arcana() -> Path:
    """Facteurs Arcana-US (hors git) : ceux du worktree s'ils existent, sinon ceux du dépôt principal."""
    nom = Path("arcana") / "facteurs_quotidiens_arcana_us.csv"
    for racine in (C.EXTERNES, C.CACHE.resolve().parent / "donnees_externes"):
        if (racine / nom).exists():
            return racine / nom
    raise FileNotFoundError("facteurs Arcana-US introuvables")


def facteurs_arcana() -> pd.DataFrame:
    f = pd.read_csv(chemin_arcana(), parse_dates=["date"]).set_index("date")
    return f[FACTEURS].astype(np.float64)


def part_propre(jour: pd.DataFrame, F: pd.DataFrame) -> dict:
    """MCO de r_brut - rf sur une constante et les 14 facteurs Arcana-US ; t classique et de Newey-West (5 retards)."""
    y = (jour["r_brut"] - jour["rf"]).astype(np.float64)
    X = F.reindex(y.index)
    ok = X.notna().all(axis=1) & y.notna()
    y, X = y[ok], X[ok]
    A = np.column_stack([np.ones(len(y)), X.to_numpy()])
    b, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
    e = y.to_numpy() - A @ b
    n, k = A.shape
    inv = np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(inv) * (e @ e / (n - k)))
    u = A * e[:, None]
    S = u.T @ u
    for L in range(1, NW_RETARDS + 1):
        G = u[L:].T @ u[:-L]
        S += (1 - L / (NW_RETARDS + 1)) * (G + G.T)
    V = inv @ S @ inv * n / (n - k)
    return {"jours_regression": int(n), "jours_sans_facteur": int((~ok).sum()),
            "part_propre_%/an": 100 * 252 * b[0], "t_part_propre": float(b[0] / se[0]),
            "t_part_propre_nw": float(b[0] / np.sqrt(V[0, 0])),
            "part_factorielle_%/an": 100 * 252 * float(X.mean().to_numpy() @ b[1:]),
            "R2_arcana": 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum()),
            "vol_residuelle_%/an": 100 * float(np.std(e, ddof=k) * np.sqrt(252))}


def regrouper_tout(tables: dict) -> tuple[pd.DataFrame, dict]:
    """Lignes 2017-2020 regroupées, part propre comprise ; jours par ligne (None si refusée)."""
    F = facteurs_arcana()
    lignes, jours = [], {}
    for n in LIGNES:
        notes = [x for x in (tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION)
                 if isinstance(x, str) and x]
        d = {"periode": "2017-2020", "ligne": n, "statut": statut(n)}
        if notes:
            d["note"] = " ; ".join(notes)
            jours[n] = None
        else:
            res = regrouper(n)
            d.update(LC.mesurer(res, res["initiales"]), note="")
            d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
            d.update(part_propre(res["jour"], F))
            jours[n] = res["jour"]
        lignes.append(d)
    return ajouter_t(pd.DataFrame(lignes), jours), jours


def verifier_reprise(tables: dict) -> dict:
    """Contrôle (e) : F04 = f-110_etale3_equilibre et F03 = R de sorties/f04/, IR net à 0,005 près."""
    ecarts = {}
    for p, t in tables.items():
        ref = pd.read_csv(REPRISE_F04 / f"{p}.csv").set_index("ligne")["IR_net"]
        mien = t.set_index("ligne")["IR_net"]
        ecarts[p] = {REFERENCE: float(mien[REFERENCE] - ref["f-110_etale3_equilibre"]),
                     CONTEXTE: float(mien[CONTEXTE] - ref["R"])}
    if max(abs(x) for d in ecarts.values() for x in d.values()) > TOL_REPRISE:
        raise SystemExit(f"contrôle (e) échoué : {ecarts}")
    return ecarts


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de e434050 : t >= 1,5 contre F04, bêtas dans ±0,10, rotation < 400 %, aucun refus, +0,10 d'IR net."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        note = r.get("note")
        refus = isinstance(note, str) and bool(note)
        dc = {k: float(r.get(col, np.nan)) for k, col in
              (("IR_net", "IR_net"), ("beta_quotidien", "beta_quotidien"), ("beta_mensuel", "beta_mensuel"),
               ("rotation", "rotation_9.3_%/an"), ("t_diff", "t_diff"), ("diff_mensuelle_%", "diff_mensuelle_%"))}
        dc["refus"] = bool(refus)
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation_ok"] = bool(dc["rotation"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["eligible"] = (not refus) and np.isfinite(dc["IR_net"]) and dc["betas"] and dc["rotation_ok"] \
            and dc["marge"] and dc["t_suffisant"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    return choix


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, part propre, différence avec F04, choix sur 2017-2020."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    controle = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    trace(f"contrôles avant simulation : {list(controle)}")
    predire("validation")
    F4.predictions("v1718")
    lancer([(p, n) for p in VALIDATION for n in LIGNES])
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    ecarts = verifier_reprise(tables)
    trace(f"contrôle (e) : écarts d'IR net {ecarts}")
    reg, _ = regrouper_tout(tables)
    for p in VALIDATION:
        jp = {n: lire_series(p, n)["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        ecrire_csv(ajouter_t(tables[p], jp), SORTIE / f"{p}.csv")
    ecrire_csv(reg, SORTIE / "regroupe.csv")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    ecrire_csv(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)", base="F04 à 271 lignes (sorties/f04/parametres_271.json)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), controle_e_ecarts_IR_net=ecarts,
                 test_2021_2026="ni prévu ni simulé avant le commit de ce fichier", test_lu=False,
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    ecrire_json(SORTIE / "choix.json", choix)
    trace("\n" + reg[["ligne", "IR_net", "t_diff", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                      "part_propre_%/an", "t_part_propre"]].round(3).to_string(index=False))
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; F04 à 271 lignes."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    pp = params_271()
    assert abs(pp.brut_cible - 1.90) < 1e-12 and (pp.n_long, pp.n_short) == (136, 135), (pp.n_long, pp.n_short)
    return ch


def choix_committe() -> dict:
    """choix.json existe et son contenu est committé (git), sinon le test est refusé."""
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test(numero: str) -> pd.DataFrame:
    """Une seule lecture du test pour les cinq lignes : prévisions, IC, simulations, t, année par année, part propre."""
    ch = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"debut_lecture": datetime.now().isoformat(timespec="seconds"), "lecture": numero, "lignes": list(LIGNES)}
    ecrire_json(f_h, h)
    predire("test")
    ic("test")
    lancer([("test", n) for n in LIGNES], ouvriers=len(LIGNES))
    F = facteurs_arcana()
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    for i, n in t["ligne"].items():
        if jours.get(n) is not None:
            for k, x in part_propre(jours[n], F).items():
                t.loc[i, k] = x
    ecrire_csv(t, SORTIE / "test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    ecrire_csv(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    ch.update(test_lu=True, test_lu_le=h["debut_lecture"], lecture=numero)
    ecrire_json(SORTIE / "choix_apres_test.json", ch)
    trace("\n" + t[["ligne", "IR_net", "IR_cash_net", "t_diff", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                    "part_propre_%/an", "t_part_propre"]].round(3).to_string(index=False))
    return t


# --- 6. Contrôles avant toute simulation ------------------------------------------------------------------------------

def perturber_apres(p: pd.DataFrame, fin: pd.Timestamp) -> pd.DataFrame:
    """Copie du panel où ret, seas_1_1an et seas_2_5an des lignes postérieures à `fin` sont changés."""
    y = p.copy()
    apres = pd.to_datetime(y["eom"]) > fin
    for c in ("ret", "seas_1_1an", "seas_2_5an"):
        y.loc[apres, c] = -3 * y.loc[apres, c] + 1.0
    return y


def controle_point_dans_le_temps(eom: str, p: pd.DataFrame, s: pd.DataFrame) -> dict:
    """Contrôle (b) : S, S_sect et rho_sect d'un mois identiques avec le panel coupé à la fin du mois, puis avec les
    lignes des mois suivants perturbées."""
    fin = pd.Timestamp(eom)
    cols = ["S", "n_annees", "S_sect", "rho_sect", "a610"]
    a = s[s["eom"] == fin].sort_values("permno").reset_index(drop=True)
    p1 = p[pd.to_datetime(p["eom"]) <= fin]
    p2 = perturber_apres(p, fin)
    for q in (p1, p2):
        x = signal_saison(q[pd.to_datetime(q["eom"]) == fin], table_rendements(q))
        assert x.attrs["rendements_futurs_ecartes"] == 0, eom
        x = x.sort_values("permno").reset_index(drop=True)
        assert (x["permno"].to_numpy() == a["permno"].to_numpy()).all(), eom
        A, X = a[cols].to_numpy(np.float64), x[cols].to_numpy(np.float64)
        assert (np.isnan(A) == np.isnan(X)).all() and np.nanmax(np.abs(A - X), initial=0.0) < 1e-12, eom
    return {"mois": eom, "lignes": int(len(a)), "part_S": float(a["S"].notna().mean()),
            "annees_moyennes": float(a["n_annees"].mean()), "part_annees_6_10": float((a["n610"] > 0).mean())}


def controle_seas(p: pd.DataFrame) -> dict:
    """Contrôle (c) : seas_1_1an de la ligne t égale le ret de la ligne t - 11 partout où les deux existent."""
    m = mois_entier(p["eom"])
    a = pd.DataFrame({"permno": p["permno"].to_numpy(np.int64), "m": m, "seas": p["seas_1_1an"].to_numpy(np.float64)})
    b = pd.DataFrame({"permno": p["permno"].to_numpy(np.int64), "m": m + 11, "ret": p["ret"].to_numpy(np.float64)})
    x = a.merge(b, on=["permno", "m"]).dropna()
    e = np.abs(x["seas"] - x["ret"])
    out = {"paires": int(len(x)), "ecart_max": float(e.max()), "part_ecart_sous_1e-6": float((e < 1e-6).mean())}
    assert out["part_ecart_sous_1e-6"] > 0.999 and out["ecart_max"] < 1e-4, out
    return out


def controle_poids_nul() -> dict:
    """Contrôle (d) : à poids nul, les scores de f-121 et f-122 sont identiques à la prévision de F04."""
    s = signaux()
    out = {}
    for p in VALIDATION:
        k = kit(p)
        for col, rang in (("S", False), ("rho_sect", True)):
            m = melanger(k, s, col, poids=0.0, deja_rang=rang)
            assert np.array_equal(m["ridge"].to_numpy(), k["ridge"].to_numpy(), equal_nan=True), (p, col)
        out[p] = "identiques"
    return out


def controles() -> dict:
    """(b), (c), (d) et description de la couverture ; écrits dans controles.json, avant toute simulation."""
    s = signaux()
    p = lire_panel()
    pit = [controle_point_dans_le_temps(m, p, s) for m in MOIS_CONTROLE]
    trace(f"(b) point dans le temps : {pit}")
    cs = controle_seas(p)
    trace(f"(c) seas_1_1an = ret de t - 11 : {cs}")
    pn = controle_poids_nul()
    trace(f"(d) poids nul : {pn}")
    params_271()
    desc = decrire(s)
    ecrire_csv(desc, SORTIE / "couverture.csv")
    trace("\n" + desc.round(3).to_string(index=False))
    out = {"point_dans_le_temps": pit, "seas_1_1an": cs, "poids_nul": pn,
           "params_271": "identiques à f04.params()", "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    SORTIE.mkdir(parents=True, exist_ok=True)
    ecrire_json(SORTIE / "controles.json", out)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["signal", "controles", "predire", "ic", "valider", "test"])
    a.add_argument("--lecture", default="", help="numéro de lecture du test (T..), vérifié libre juste avant")
    arg = a.parse_args()
    if arg.etape == "signal":
        signaux(force=True)
    elif arg.etape == "controles":
        controles()
    elif arg.etape == "predire":
        predire("validation")
    elif arg.etape == "ic":
        ic("validation")
    elif arg.etape == "valider":
        valider()
    else:
        if not arg.lecture:
            raise SystemExit("--lecture T.. obligatoire")
        test(arg.lecture)
