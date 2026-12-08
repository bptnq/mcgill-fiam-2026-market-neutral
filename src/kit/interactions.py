"""Momentum du mois x rotation, neutralisés par secteur et taille (f-150, f-151), et prévision conjointe à un et trois
mois (f-152), dans la construction F03. Règle du 24/10 dans JOURNAL.md (commit 537f0a2, 23:31:31), écrite avant tout
calcul de rendement.

    PYTHONPATH=src uv run python -m kit.interactions variables   # rotation, r_c, tau_c, STMn du mois (aucun rendement futur)
    PYTHONPATH=src uv run python -m kit.interactions controles   # point dans le temps, fenêtres, référence, moteur
    PYTHONPATH=src uv run python -m kit.interactions predire     # Ridge à 148 variables et Ridge à trois mois, 2017-2020
    PYTHONPATH=src uv run python -m kit.interactions ic          # IC 2017-2020 : univers, vendables, neutralisés, groupe G
    PYTHONPATH=src uv run python -m kit.interactions valider     # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.interactions test        # refuse sans choix.json committé ; une seule lecture

r : rendement du mois t ; tau : rotation du mois t (actions échangées / actions en circulation, par séance, formule de
jambe_short.rotation). Cellule : secteur GICS à 2 chiffres x quintile de capitalisation du mois. r_c, tau_c : rangs
centrés dans [-1, 1] dans la cellule ; STMn = r_c x tau_c. Tout est connu à la fin du mois t, donc à la formation.
Les étapes `variables` à `valider` ne lisent aucune cible ni aucun rendement postérieur à 2020-12.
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

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import jambe_short as JS
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import reaction_resultats as RR
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "interactions"
CACHE = C.CACHE / "interactions"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = VR.PERIODES
VALIDATION = VR.VALIDATION
QUINTILES = 5
GROUPE = 2                                   # groupe G : les 2 x n_short plus faibles signaux vendables hors longs
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE  # 400 %/an
DEBUT_TROIS_MOIS = np.datetime64("2015-04", "M")   # dernier mois cible d'une étiquette dont le premier est 2015-02
REGLE = "JOURNAL.md, interactions et horizons, règle committée le 24/10 à 23:31:31 (537f0a2) ; ajout F04 à 23:39:24 (2bb08d3)"
LIGNES = {REFERENCE: "kit", "f-150_stm_ridge": "ridge148", "f-151_perdants_calmes": "departage",
          "f-152_horizons_1_3": "horizons"}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]
LIGNE_RIDGE = "f-150_stm_ridge"
LIGNE_HORIZONS = "f-152_horizons_1_3"
VARIABLES = ("r", "tau", "r_c", "tau_c", "stmn", "perdant_calme")
# Lignes d'information sur F04 (ajout 2bb08d3, aucun choix) : nom -> ligne dont elles prennent le score ou le départage
F04_REF = "F04"
LIGNES_F04 = {F04_REF: REFERENCE, "f-150_stm_ridge_F04": "f-150_stm_ridge",
              "f-151_perdants_calmes_F04": "f-151_perdants_calmes", "f-152_horizons_1_3_F04": "f-152_horizons_1_3"}
TOL_F04 = 0.005
# La règle (537f0a2) juge F03 et ses candidats au rendement de prix, le moteur de main quand elle a été écrite ;
# config.RENDEMENT_TOTAL est passé à True avec la fusion de F04 (e499280) : les lignes F03 le fixent donc à False.
RENDEMENT_TOTAL_F03 = False
REPRISE_F04 = C.SORTIES / "f04"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def ecrire_parquet(t: pd.DataFrame, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_parquet(tmp, index=False)
    os.replace(tmp, chemin)


def ecrire_csv(t: pd.DataFrame, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, chemin)


# --- 1. Variables du mois --------------------------------------------------------------------------------------------

def prix_du_mois(d: pd.DataFrame) -> pd.DataFrame:
    """Prix moyen, dernier prix et nombre de séances de chaque titre dans chaque mois (fichier quotidien)."""
    d = d[["permno", "date", "prc"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["prc"] = d["prc"].abs().where(lambda x: x > 0)
    d["eom"] = d["date"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    d = d.sort_values(["permno", "date"])
    g = d.groupby(["permno", "eom"]).agg(prix_moyen=("prc", "mean"), dernier_prix=("prc", "last"),
                                         seances=("date", "size")).reset_index()
    g["permno"] = g["permno"].astype(np.int64)
    return g


def quintiles_mois(me: np.ndarray, eom: np.ndarray) -> np.ndarray:
    """Quintile de capitalisation (0 à 4) dans chaque mois, bornes prises sur toutes les lignes du mois ; une
    capitalisation manquante prend la médiane du mois."""
    out = np.zeros(len(me), dtype=np.int64)
    for idx in pd.Series(np.arange(len(me))).groupby(np.asarray(eom)).indices.values():
        b = np.asarray(me[idx], dtype=np.float64)
        med = np.nanmedian(b) if np.isfinite(b).any() else 0.0
        b = np.where(np.isfinite(b), b, med)
        bornes = np.quantile(b, np.linspace(0, 1, QUINTILES + 1)[1:-1])
        out[idx] = np.searchsorted(bornes, b, side="right")
    return out


def rangs_cellule(x: np.ndarray, cellule: np.ndarray) -> np.ndarray:
    """Rang moyen centré dans [-1, 1] parmi les valeurs finies de chaque cellule ; 0 ailleurs et dans une cellule de
    moins de deux valeurs finies."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros(len(x))
    for idx in pd.Series(np.arange(len(x))).groupby(np.asarray(cellule)).indices.values():
        ok = idx[np.isfinite(x[idx])]
        n = len(ok)
        if n >= 2:
            out[ok] = (rankdata(x[ok]) - 1.0) / (n - 1.0) * 2.0 - 1.0
    return out


def calculer_variables(chars: pd.DataFrame, prix: pd.DataFrame) -> pd.DataFrame:
    """r, tau, r_c, tau_c, STMn et l'indicatrice « perdant peu échangé » de chaque ligne (permno, eom).

    `chars` : permno, eom, me, dolvol, ret_1_0, gics ; `prix` : sortie de prix_du_mois. Chaque mois ne lit que ses
    propres lignes et les séances du même mois.
    """
    t = chars[["permno", "eom", "me", "dolvol", "ret_1_0", "gics"]].copy()
    t["eom"] = pd.to_datetime(t["eom"])
    t["permno"] = t["permno"].astype(np.int64)
    t = t.merge(prix, on=["permno", "eom"], how="left", validate="one_to_one")
    t["tau"] = JS.rotation(t["dolvol"], t["me"], t["dernier_prix"], t["prix_moyen"], t["seances"])
    t["r"] = t["ret_1_0"].astype(np.float64)
    eom = t["eom"].to_numpy()
    q = quintiles_mois(t["me"].to_numpy(dtype=np.float64), eom)
    sect = PF.code_secteur(t["gics"].to_numpy()).astype(np.int64)
    mois = pd.factorize(eom)[0].astype(np.int64)
    cellule = (mois * 1000 + sect) * QUINTILES + q
    t["r_c"] = rangs_cellule(t["r"].to_numpy(), cellule)
    t["tau_c"] = rangs_cellule(t["tau"].to_numpy(), cellule)
    t["stmn"] = t["r_c"] * t["tau_c"]
    t["perdant_calme"] = ((t["r_c"] < 0) & (t["tau_c"] < 0)).astype(np.float64)
    t["cellule_quintile"], t["secteur"] = q, sect
    return t[["permno", "eom", *VARIABLES, "cellule_quintile", "secteur"]]


def lire_chars() -> pd.DataFrame:
    p = D.lire_parquet(C.CHARS, ["permno", "eom", "me", "dolvol", "ret_1_0", "gics"])
    p["eom"] = pd.to_datetime(p["eom"])
    p["permno"] = p["permno"].astype(np.int64)
    return p


def lire_quotidien() -> pd.DataFrame:
    return pd.read_parquet(D.quotidien_parquet(), columns=["permno", "date", "prc"])


def variables(force: bool = False) -> pd.DataFrame:
    """Variables de toutes les lignes du panel (cache/interactions/variables.parquet)."""
    f = CACHE / "variables.parquet"
    if f.exists() and not force:
        v = pd.read_parquet(f)
        v["eom"] = pd.to_datetime(v["eom"])
        return v
    t0 = time.time()
    v = calculer_variables(lire_chars(), prix_du_mois(lire_quotidien()))
    ecrire_parquet(v, f)
    trace(f"variables : {len(v):,} lignes, rotation connue sur {v['tau'].notna().mean():.1%} ({time.time() - t0:.0f} s)")
    return v


def decrire(v: pd.DataFrame) -> pd.DataFrame:
    """Description sans rendement futur : couverture, part des perdants peu échangés, corrélations de rang du mois."""
    cles, X, caracs = M.rangs_mensuels()
    a = cles[["permno", "eom"]].merge(v, on=["permno", "eom"], how="left", validate="one_to_one")
    a["rang_ret"] = X[:, caracs.index("ret_1_0")]
    a["rang_me"] = X[:, caracs.index("market_equity")]
    lignes = []
    for eom, g in a.groupby("eom"):
        lignes.append({"eom": eom, "lignes": len(g), "rotation_connue": float(g["tau"].notna().mean()),
                       "part_perdants_calmes": float(g["perdant_calme"].mean()),
                       "corr_stmn_ret": float(g["stmn"].rank().corr(g["rang_ret"].rank())),
                       "corr_stmn_taille": float(g["stmn"].rank().corr(g["rang_me"].rank())),
                       "corr_rc_ret": float(g["r_c"].rank().corr(g["rang_ret"].rank()))})
    return pd.DataFrame(lignes)


# --- 2. Ridge à 148 variables (f-150) et Ridge à trois mois (f-152) ---------------------------------------------------

def rang_stmn(cles: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
    """148e colonne : rang mensuel dense de STMn dans [-1, 1], transformation de modele.rangs_mensuels."""
    a = cles[["permno", "eom"]].merge(v[["permno", "eom", "stmn"]], on=["permno", "eom"], how="left",
                                      validate="one_to_one")
    s = a["stmn"].to_numpy(dtype=np.float64)
    out = np.empty(len(s), dtype=np.float32)
    for idx in pd.Series(np.arange(len(s))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(s[idx][:, None])[:, 0].astype(np.float32)
    return out


class ContexteRidge(RR.ContexteRidge):
    """Comme reaction_resultats.ContexteRidge, avec le rang de STMn comme seule entrée ajoutée aux 147 du kit."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        self.y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        self.Z = np.hstack([X, rang_stmn(cles, variables())[:, None]])
        t0 = time.time()
        self.S = VR.Sommes(self.Z, self.y, np.ones(len(self.y)), self.mois_cible)
        trace(f"sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")


def bornes_trois_mois(annee: int) -> dict:
    """Fenêtres de l'année de test `annee` pour le Ridge à trois mois, en dernier mois cible de l'étiquette :
    entraînement de 2015-04 à (Y-3)-12 ; validation du premier mois cible (Y-2)-01 (dernier (Y-2)-03) à (Y-1)-12."""
    return {"train": (DEBUT_TROIS_MOIS, VR.m(f"{annee - 3}-12")),
            "val": (VR.m(f"{annee - 2}-03"), VR.m(f"{annee - 1}-12"))}


class ContexteTroisMois:
    """Ridge du kit (147 rangs) sur la somme des rendements excédentaires des mois t+1 à t+3."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")          # premier mois cible
        self.dernier = self.eom + np.timedelta64(3, "M")             # dernier mois cible de l'étiquette
        self.y3 = JS.cible_trois_mois(cles)
        t0 = time.time()
        self.S = VR.Sommes(X, self.y3, np.ones(len(self.y3)), self.dernier)
        trace(f"trois mois : sommes de {len(self.S.mois)} mois ({time.time() - t0:.0f} s)")

    def lignes_de(self, debut: str, fin: str, borne_eom: str | None = None) -> np.ndarray:
        k = (self.mois_cible >= VR.m(debut[:7])) & (self.mois_cible <= VR.m(fin[:7]))
        if borne_eom is not None:
            k &= self.eom <= VR.m(borne_eom[:7])
        return np.flatnonzero(k)

    def verifier(self, fin_train: np.datetime64, lignes: np.ndarray, quoi: str) -> None:
        """Contrôle (c) : la dernière étiquette d'entraînement est réalisée au plus tard à la première prévision."""
        connu = ~np.isnan(self.y3)
        der = self.dernier[connu & (self.dernier <= fin_train)]
        if len(der) and der.max() > self.eom[lignes].min():
            raise K.Violation(f"trois mois {quoi} : étiquette jusqu'à {der.max()}, prévision dès {self.eom[lignes].min()}")

    def modele(self, annee: int, alpha: float | None = None) -> dict:
        b = bornes_trois_mois(annee)
        return VR.ajuster(self.S.total(*b["train"]), self.S.total(*b["val"]), alpha)

    def sortie(self, lignes: np.ndarray, s: np.ndarray) -> pd.DataFrame:
        out = self.cles.loc[lignes, ["permno", "eom", "date", "ret_exc_lead1m"]].copy()
        out["mois_cible"] = (self.cles.loc[lignes, "eom"] + pd.offsets.MonthEnd(1)).values
        out["prev3"] = s
        return out.reset_index(drop=True)

    def predire(self, etape: str) -> tuple[dict, dict]:
        journal, preds = {}, {}
        if etape == "validation":
            m21 = self.modele(2021)
            journal["modele_2021"] = {k: m21[k] for k in ("alpha", "mse_val", "n_train", "mois_train")}
            li = self.lignes_de(*PERIODES["v1920"])
            self.verifier(VR.m("2018-12"), li, "v1920")
            preds["v1920"] = self.sortie(li, VR.prevoir(self.X, li, m21))
            morceaux = []
            for annee in (2017, 2018):
                fin = VR.m(f"{annee - 1}-12")
                mod = VR.ajuster(self.S.total(DEBUT_TROIS_MOIS, fin), alpha=m21["alpha"])
                li = self.lignes_de(f"{annee}-01-01", f"{annee}-12-31")
                self.verifier(fin, li, str(annee))
                morceaux.append(self.sortie(li, VR.prevoir(self.X, li, mod)))
                journal[f"modele_{annee}"] = {"alpha": mod["alpha"], "n_train": mod["n_train"]}
            preds["v1718"] = pd.concat(morceaux, ignore_index=True)
            return preds, journal
        borne = str((pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1)).date())
        morceaux = []
        for annee in C.ANNEES_TEST:
            mod = self.modele(annee)
            li = self.lignes_de(f"{annee}-01-01", f"{annee}-12-31", borne_eom=borne)
            self.verifier(VR.m(f"{annee - 3}-12"), li, str(annee))
            morceaux.append(self.sortie(li, VR.prevoir(self.X, li, mod)))
            journal[str(annee)] = {k: mod[k] for k in ("alpha", "mse_val", "n_train", "mois_train")}
        preds["test"] = pd.concat(morceaux, ignore_index=True)
        return preds, journal


def controle_fenetres_trois_mois() -> dict:
    """Contrôle (c) sur les vraies étiquettes : dans chaque fenêtre, les trois mois de chaque étiquette tombent dedans."""
    cles, _, _ = M.rangs_mensuels()
    y3 = JS.cible_trois_mois(cles)
    eom = VR.mois(cles["eom"])
    connu = ~np.isnan(y3)
    out = {}
    for annee in (2017, 2018, *C.ANNEES_TEST):
        b = bornes_trois_mois(annee) if annee >= 2021 else {"train": (DEBUT_TROIS_MOIS, VR.m(f"{annee - 1}-12"))}
        for nom, (deb, fin) in b.items():
            k = connu & (eom + np.timedelta64(3, "M") >= deb) & (eom + np.timedelta64(3, "M") <= fin)
            premier, dernier = eom[k] + np.timedelta64(1, "M"), eom[k] + np.timedelta64(3, "M")
            assert dernier.max() <= fin and premier.min() >= deb - np.timedelta64(2, "M"), (annee, nom)
            out[f"{annee}_{nom}"] = [str(premier.min()), str(dernier.max()), int(k.sum())]
    # une étiquette à trois mois n'additionne que des mois consécutifs du même titre
    t = cles[["permno", "eom", "ret_exc_lead1m"]].assign(y3=y3).sort_values(["permno", "eom"])
    s = t.groupby("permno")["ret_exc_lead1m"].transform(lambda x: x + x.shift(-1) + x.shift(-2))
    suite = (t.groupby("permno")["eom"].shift(-2) == t["eom"] + pd.offsets.MonthEnd(2))
    ok = suite & s.notna()
    # s somme des float32 du panel, y3 des float64 : écart d'arrondi de 1e-6 au plus
    assert np.allclose(t.loc[ok, "y3"], s[ok], atol=1e-5) and t.loc[~suite, "y3"].isna().all()
    out["etiquettes_verifiees"] = int(ok.sum())
    return out


def chemin_pred(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit(periode: str) -> pd.DataFrame:
    """Prévisions du kit pour une période (cache) : celles que F03 trade."""
    f = chemin_pred(periode, REFERENCE)
    if not f.exists():
        ecrire_parquet(VR.kit_reference(periode), f)
    t = pd.read_parquet(f)
    t["eom"] = pd.to_datetime(t["eom"])
    return t


def zscore_mensuel(x: np.ndarray, eom: np.ndarray) -> np.ndarray:
    """Centré et réduit dans chaque mois parmi les valeurs finies."""
    out = np.full(len(x), np.nan)
    for idx in pd.Series(np.arange(len(x))).groupby(np.asarray(eom)).indices.values():
        b = np.asarray(x[idx], dtype=np.float64)
        ok = np.isfinite(b)
        if ok.sum() >= 2:
            sd = b[ok].std()
            out[idx[ok]] = (b[ok] - b[ok].mean()) / (sd if sd > 0 else 1.0)
    return out


def score_horizons(p1: pd.DataFrame, p3: pd.DataFrame) -> pd.DataFrame:
    """f-152 : 1/2 z1 + 1/2 z3 ; z centrés et réduits dans le mois sur toutes les lignes prévues."""
    a = p1[["permno", "eom", "date", "ret_exc_lead1m", "mois_cible", "ridge"]].merge(
        p3[["permno", "eom", "prev3"]], on=["permno", "eom"], how="left", validate="one_to_one")
    if a["prev3"].isna().any():
        raise ValueError(f"{int(a['prev3'].isna().sum())} lignes sans prévision à trois mois")
    e = a["eom"].to_numpy()
    a["z1"], a["z3"] = zscore_mensuel(a["ridge"].to_numpy(), e), zscore_mensuel(a["prev3"].to_numpy(), e)
    a["ridge_kit"] = a["ridge"]
    a["ridge"] = 0.5 * a["z1"] + 0.5 * a["z3"]
    return a


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-150 et du Ridge à trois mois, score de f-152 ; contrôle (a) de la référence."""
    periodes = VALIDATION if etape == "validation" else ("test",)
    f_j = SORTIE / ("modele.json" if etape == "validation" else "modele_test.json")
    lignes = (LIGNE_RIDGE, "trois_mois", LIGNE_HORIZONS)
    if f_j.exists() and all(chemin_pred(p, n).exists() for p in periodes for n in lignes):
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
    preds, j150 = ctx.predire(True, etape)
    for p, t in preds.items():
        ecrire_parquet(t, chemin_pred(p, LIGNE_RIDGE))
    del ctx
    c3 = ContexteTroisMois()
    p3, j3 = c3.predire(etape)
    correl = {}
    for p, t in p3.items():
        ecrire_parquet(t, chemin_pred(p, "trois_mois"))
        s = score_horizons(kit(p), t)
        ecrire_parquet(s, chemin_pred(p, LIGNE_HORIZONS))
        correl[p] = {"corr_rang_z1_z3_moyenne": float(s.groupby("eom")[["z1", "z3"]].apply(
            lambda g: g["z1"].rank().corr(g["z3"].rank())).mean()),
            "corr_rang_score_kit_moyenne": float(s.groupby("eom")[["ridge", "ridge_kit"]].apply(
                lambda g: g["ridge"].rank().corr(g["ridge_kit"].rank())).mean())}
    trace(f"corrélations de rang : {correl}")
    journal = {"reference": {**j_ref, "controle_a": controle}, LIGNE_RIDGE: j150, "trois_mois": j3,
               "correlations": correl}
    SORTIE.mkdir(parents=True, exist_ok=True)
    VR.ecrire_json(f_j, journal)
    return journal


# --- 3. Signaux et départage des shorts (f-151) ----------------------------------------------------------------------

def signal(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions passées au moteur pour une ligne (colonnes permno, eom, ridge)."""
    if LIGNES[ligne] in ("ridge148", "horizons"):
        t = pd.read_parquet(chemin_pred(periode, ligne))[["permno", "eom", "ridge"]]
        t["eom"] = pd.to_datetime(t["eom"])
        return t
    return kit(periode)[["permno", "eom", "ridge"]]


def reclasser_perdants(s: np.ndarray, E: np.ndarray, perdant: np.ndarray, m: int) -> np.ndarray:
    """Signal dont les m plus faibles valeurs parmi E sont réordonnées : les perdants peu échangés passent derrière
    les autres, l'ordre du signal gardé dans chaque sous-groupe ; le groupe garde ses valeurs de signal."""
    Ei = np.flatnonzero(E & np.isfinite(s))
    groupe = Ei[np.argsort(s[Ei], kind="stable")][:m]
    if len(groupe) < 2:
        return s.copy()
    ordre = np.lexsort((s[groupe], (perdant[groupe] > 0).astype(np.int64)))
    out = s.copy()
    out[groupe[ordre]] = np.sort(s[groupe])
    return out


def choisir_perdants_calmes(s, elig_long, elig_short, w_actuel, ctx, pp):
    """f-151 : longs de F03 ; dans le groupe G des 2 x n plus faibles vendables, les perdants peu échangés reculent."""
    longs = JS.longs_retenue(s, elig_long, elig_short, w_actuel, pp)
    s2 = reclasser_perdants(s, elig_short, ctx["perdant_calme"], GROUPE * pp.n_short)
    shorts = PF.choisir_jambe(s2, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


def avec_departage(prep: dict, v: pd.DataFrame | None = None) -> dict:
    v = variables() if v is None else v
    pc = RR.vecteurs_formation(prep, v, "perdant_calme")
    nJ = len(prep["permnos"])
    forms = {f: {**ctx, "perdant_calme": np.nan_to_num(pc.get(f, np.zeros(nJ)), nan=0.0),
                 "choix_jambes": choisir_perdants_calmes} for f, ctx in prep["formations"].items()}
    return {**prep, "formations": forms}


def groupe_g(c: dict, s_neutre: np.ndarray, pp) -> np.ndarray:
    """Les 2 x n_short plus faibles signaux neutralisés parmi les vendables (capacité au capital initial)."""
    mt = VR.masque_tradable(c, pp) & np.isfinite(s_neutre)
    Ei = np.flatnonzero(mt)
    return Ei[np.argsort(s_neutre[Ei], kind="stable")][:GROUPE * pp.n_short]


# --- 4. IC --------------------------------------------------------------------------------------------------------------

def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels des signaux et des variables : univers du panel, vendables, neutralisés, groupe G."""
    ref = kit(periode)
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = O.params_f03()
    v = variables()
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    tables = {"F03": ref[["permno", "eom", "ridge"]],
              LIGNE_RIDGE: signal(periode, LIGNE_RIDGE),
              LIGNE_HORIZONS: signal(periode, LIGNE_HORIZONS),
              "z3_seul": pd.read_parquet(chemin_pred(periode, "trois_mois"))[["permno", "eom", "prev3"]].rename(
                  columns={"prev3": "ridge"}),
              "stmn": v[["permno", "eom", "stmn"]].rename(columns={"stmn": "ridge"}),
              "moins_perdant_calme": v[["permno", "eom"]].assign(ridge=-v["perdant_calme"])}
    for t in tables.values():
        t["eom"] = pd.to_datetime(t["eom"])
    cible = ref[["permno", "eom", "ret_exc_lead1m"]]
    par_eom = {n: dict(tuple(t.groupby("eom"))) for n, t in tables.items()}
    lignes = []
    for eom, g in cible.groupby("eom"):
        f = int(np.searchsorted(dates.values, np.datetime64(eom, "ns"), side="right"))
        if f not in prep["formations"]:
            continue
        c = prep["formations"][f]
        g = g[g["permno"].isin(j_de)]
        r = np.full(nJ, np.nan)
        r[g["permno"].map(j_de).to_numpy()] = g["ret_exc_lead1m"].to_numpy()
        G = groupe_g(c, PF.neutraliser_signal(c["signal"], c, styles=True), pp)
        mc = pd.Timestamp(eom) + pd.offsets.MonthEnd(1)
        for nom, d in par_eom.items():
            t = d.get(pd.Timestamp(eom))
            if t is None:
                continue
            u = t.merge(cible[cible["eom"] == eom], on=["permno", "eom"])
            u = u.dropna(subset=["ridge", "ret_exc_lead1m"])
            t = t[t["permno"].isin(j_de)]
            x = np.full(nJ, np.nan)
            x[t["permno"].map(j_de).to_numpy()] = t["ridge"].to_numpy(dtype=np.float64)
            m = VR.masque_tradable(c, pp) & np.isfinite(r) & np.isfinite(x)
            xn = PF.neutraliser_signal(np.where(m, x, np.nan), c, styles=True) if m.sum() > 10 else x
            gg = G[np.isfinite(r[G]) & np.isfinite(x[G])]
            lignes.append({"periode": periode, "quoi": nom, "mois_cible": mc,
                           "univers": RR.correlation_rang(u["ridge"].to_numpy(), u["ret_exc_lead1m"].to_numpy()),
                           "tradables": RR.correlation_rang(x[m], r[m]),
                           "neutralise": RR.correlation_rang(xn[m], r[m]),
                           "groupe_G": RR.correlation_rang(x[gg], r[gg]),
                           "n_tradables": int(m.sum()), "n_G": int(len(gg))})
    return pd.DataFrame(lignes)


def resumer_ic(t: pd.DataFrame, groupes: dict) -> pd.DataFrame:
    out = []
    for nom, pers in groupes.items():
        for quoi in t["quoi"].unique():
            g = t[(t["quoi"] == quoi) & t["periode"].isin(pers)]
            d = {"periode": nom, "quoi": quoi, "tradables_moyens": float(g["n_tradables"].mean()), "mois": int(len(g))}
            for col in ("univers", "tradables", "neutralise", "groupe_G"):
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


# --- 5. Simulations, regroupement, choix ------------------------------------------------------------------------------

def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def mesurer(res: dict) -> dict:
    out = VR.mesurer(res)
    j = res["jour"]
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    out["lignes_max"] = int(j["n"].max())
    return out


def annuel(res: dict) -> pd.DataFrame:
    a = O.annuel(res)
    j = res["jour"]
    frais = j.groupby(j.index.year).apply(lambda x: 100 * (x["cout_trading"].sum() + x["emprunt"].sum()))
    return a.assign(**{"frais_%": a["annee"].map(frais).to_numpy()})


def preparer_ligne(periode: str, ligne: str) -> dict:
    prep = B.preparer(signal(periode, ligne), "ridge", debut=PERIODES[periode][0])
    return avec_departage(prep) if LIGNES[ligne] == "departage" else prep


def mesurer_f04(res: dict, initiales: list) -> dict:
    """Mesures de f04 (rotation sans les tranches de la construction initiale), frais et lignes en plus."""
    from . import lot_construction as LC
    out = LC.mesurer(res, initiales)
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    out["lignes_max"] = int(res["jour"]["n"].max())
    return out


def statut(ligne: str) -> str:
    if ligne in (REFERENCE, F04_REF):
        return "référence"
    return "information" if ligne in LIGNES_F04 else "candidat"


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : préparation, simulation (F03, ou F04 pour les lignes
    d'information), mesures, séries gardées."""
    t0 = time.time()
    sur_f04 = ligne in LIGNES_F04
    prep = preparer_ligne(periode, LIGNES_F04.get(ligne, ligne))
    out = {"periode": periode, "ligne": ligne, "statut": statut(ligne)}
    try:
        if sur_f04:
            from . import f04 as F4
            res, obj = F4.simuler("equilibre", True, periode, prep, pp=F4.params(), nom=ligne)
            ini = F4.initiales(res, obj)
            out.update(mesurer_f04(res, ini), note="")
        else:
            res = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1],
                            rendement_total=RENDEMENT_TOTAL_F03)
            ini = []
            out.update(mesurer(res), note="")
        VR.ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                          "initiales": ini, "annuel": annuel(res).assign(ligne=ligne, periode=periode)},
                         chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 4, prefixe: str = "") -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/interactions/<préfixe><période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{prefixe}{p}.csv") if (SORTIE / f"{prefixe}{p}.csv").exists()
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
                ecrire_csv(tables[p], SORTIE / f"{prefixe}{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    """2017-2020 : séries des deux périodes jointes, sans compter deux fois la construction initiale."""
    from .validation_2017_2018 import regrouper_series
    out = {"periode": "2017-2020", "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out, None
    res = regrouper_series(*(lire_series(p, ligne) for p in VALIDATION))
    out.update(mesurer(res), note="")
    return out, res


def ajouter_t(table: pd.DataFrame, jours: dict, ref: str = REFERENCE) -> pd.DataFrame:
    """Différence mensuelle de rendement net avec la référence (F03, ou F04 pour les lignes d'information)."""
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != ref and jours.get(n) is not None and jours.get(ref) is not None:
            for k, x in RR.t_difference(jours[n], jours[ref]).items():
                t.loc[i, k] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 537f0a2 appliquée littéralement : t >= 1,5, bêtas dans ±0,10, rotation < 400 %, aucun refus, +0,10 d'IR."""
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
        dc["filtres"] = bool(not refus and np.isfinite(dc["IR_net"]) and abs(dc["beta_quotidien"]) <= BORNE_BETA
                             and abs(dc["beta_mensuel"]) <= BORNE_BETA and dc["rotation"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["eligible"] = dc["filtres"] and dc["marge"] and dc["t_suffisant"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    return choix


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, différence mensuelle, choix sur 2017-2020 (choix.json)."""
    controle = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    trace(f"contrôles avant simulation : {list(controle)}")
    lancer([(p, n) for p in VALIDATION for n in LIGNES])
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    notes = {n: {p: tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION} for n in LIGNES}
    notes = {n: {p: ("" if pd.isna(x) else x) for p, x in d.items()} for n, d in notes.items()}
    lignes, jours = [], {}
    for n in LIGNES:
        d, res = regrouper(n, notes[n])
        lignes.append(d)
        jours[n] = None if res is None else res["jour"]
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        jp = {n: lire_series(p, n)["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        tables[p] = ajouter_t(tables[p], jp)
        ecrire_csv(tables[p], SORTIE / f"{p}.csv")
    ecrire_csv(reg, SORTIE / "regroupe.csv")
    ecarts = VR.verifier_reprise({"v1718": tables["v1718"], "v1920": tables["v1920"]}, reg)
    trace(f"contrôle (d) : écarts d'IR net de F03 {ecarts}")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    ecrire_csv(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), controle_d_ecarts_IR_net=ecarts,
                 test_2021_2026="ni prévu ni simulé avant le commit de ce fichier", test_lu=False,
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    VR.ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def regrouper_f04(ligne: str) -> dict:
    """2017-2020 pour une ligne sur F04 : périodes bout à bout, rotation sans leurs constructions initiales
    (comme f04.regrouper)."""
    a, b = (lire_series(p, ligne) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def verifier_reprise_f04(tables: dict) -> dict:
    """F04 recalculée redonne l'IR net de f-110_etale3_equilibre de sorties/f04/ à TOL_F04 près."""
    ecarts = {}
    for p, t in tables.items():
        ref = pd.read_csv(REPRISE_F04 / f"{p}.csv").set_index("ligne").loc["f-110_etale3_equilibre", "IR_net"]
        ecarts[p] = float(t.set_index("ligne").loc[F04_REF, "IR_net"] - ref)
    if max(abs(x) for x in ecarts.values()) > TOL_F04:
        raise SystemExit(f"F04 recalculée s'écarte de sorties/f04/ : {ecarts}")
    return ecarts


def valider_f04() -> pd.DataFrame:
    """Lignes d'information sur F04, 2017-2018, 2019-2020 et regroupées, t contre F04 ; aucun choix."""
    lancer([(p, n) for p in VALIDATION for n in LIGNES_F04], prefixe="f04_")
    tables = {p: pd.read_csv(SORTIE / f"f04_{p}.csv") for p in VALIDATION}
    ecarts = verifier_reprise_f04(tables)
    trace(f"reprise de F04 : écarts d'IR net {ecarts}")
    lignes, jours = [], {}
    for n in LIGNES_F04:
        notes = [x for x in (tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION)
                 if isinstance(x, str) and x]
        d = {"periode": "2017-2020", "ligne": n, "statut": statut(n)}
        if notes:
            d["note"] = " ; ".join(notes)
            jours[n] = None
        else:
            res = regrouper_f04(n)
            d.update(mesurer_f04(res, res["initiales"]), note="")
            jours[n] = res["jour"]
        lignes.append(d)
    reg = ajouter_t(pd.DataFrame(lignes), jours, F04_REF)
    for p in VALIDATION:
        jp = {n: lire_series(p, n)["jour"] if chemin_series(p, n).exists() else None for n in LIGNES_F04}
        ecrire_csv(ajouter_t(tables[p], jp, F04_REF), SORTIE / f"f04_{p}.csv")
    ecrire_csv(reg, SORTIE / "f04_regroupe.csv")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES_F04 if chemin_series(p, n).exists()]
    ecrire_csv(pd.concat(an, ignore_index=True), SORTIE / "f04_annuel_2017_2020.csv")
    VR.ecrire_json(SORTIE / "f04_reprise.json", {"ecarts_IR_net": ecarts, "tolerance": TOL_F04,
                                                 "ecrit_le": datetime.now().isoformat(timespec="seconds")})
    trace("\n" + reg.round(3).to_string(index=False))
    return reg


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; config.py = F03."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    pp = O.params_f03()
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


def test() -> pd.DataFrame:
    """Une seule lecture du test pour toutes les lignes : prévisions, IC, simulations, t, année par année."""
    ch = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds"), "lignes": list(LIGNES) + list(LIGNES_F04)}
        VR.ecrire_json(f_h, h)
    predire("test")
    ic("test")
    lancer([("test", n) for n in LIGNES], ouvriers=len(LIGNES))
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    ecrire_csv(t, SORTIE / "test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    ecrire_csv(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    lancer([("test", n) for n in LIGNES_F04], ouvriers=len(LIGNES_F04), prefixe="f04_")
    j4 = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES_F04}
    t4 = ajouter_t(pd.read_csv(SORTIE / "f04_test.csv"), j4, F04_REF)
    ecrire_csv(t4, SORTIE / "f04_test.csv")
    an4 = [lire_series("test", n)["annuel"] for n in LIGNES_F04 if chemin_series("test", n).exists()]
    ecrire_csv(pd.concat(an4, ignore_index=True), SORTIE / "f04_test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    VR.ecrire_json(f_h, h)
    ch.update(test_lu=True, test_lu_le=h["debut_lecture"])
    VR.ecrire_json(SORTIE / "choix_apres_test.json", ch)
    trace("\n" + t.round(3).to_string(index=False) + "\n" + t4.round(3).to_string(index=False))
    return t


# --- 6. Contrôles avant toute simulation -------------------------------------------------------------------------------

def perturber_apres(d: pd.DataFrame, fin: pd.Timestamp, cols: list[str], cle: str) -> pd.DataFrame:
    """Copie où les colonnes `cols` des lignes postérieures à `fin` (selon `cle`) sont changées (signe, x3, décalage)."""
    y = d.copy()
    apres = pd.to_datetime(y[cle]) > fin
    for c in cols:
        y.loc[apres, c] = -3 * y.loc[apres, c] + 1.0
    return y


def controle_point_dans_le_temps(eom: str, chars: pd.DataFrame, quot: pd.DataFrame, v: pd.DataFrame) -> dict:
    """Variables d'un mois identiques avec (1) panel et fichier quotidien coupés à la fin du mois, (2) les mois et
    séances d'après perturbés."""
    fin = pd.Timestamp(eom)
    debut = fin - pd.offsets.MonthEnd(1)
    cols = list(VARIABLES)
    a = v[v["eom"] == fin].sort_values("permno").reset_index(drop=True)
    # (1) coupé : seul le mois et ses séances (les mois d'avant ne servent pas, ils sont gardés pour la forme)
    ch1 = chars[chars["eom"] <= fin]
    q1 = quot[(pd.to_datetime(quot["date"]) <= fin) & (pd.to_datetime(quot["date"]) > debut - pd.offsets.MonthEnd(1))]
    b = calculer_variables(ch1, prix_du_mois(q1))
    b = b[b["eom"] == fin].sort_values("permno").reset_index(drop=True)
    # (2) perturbé : capitalisation, volume et rendement des mois suivants, prix des séances suivantes
    ch2 = perturber_apres(chars[chars["eom"] <= fin + pd.offsets.MonthEnd(3)], fin, ["me", "dolvol", "ret_1_0"], "eom")
    q2 = quot[(pd.to_datetime(quot["date"]) > debut - pd.offsets.MonthEnd(1))
              & (pd.to_datetime(quot["date"]) <= fin + pd.offsets.MonthEnd(3))]
    q2 = perturber_apres(q2, fin, ["prc"], "date")
    c = calculer_variables(ch2, prix_du_mois(q2))
    c = c[c["eom"] == fin].sort_values("permno").reset_index(drop=True)
    for x in (b, c):
        assert (x["permno"].to_numpy() == a["permno"].to_numpy()).all(), eom
        A, X = a[cols].to_numpy(np.float64), x[cols].to_numpy(np.float64)
        assert (np.isnan(A) == np.isnan(X)).all() and np.nanmax(np.abs(A - X), initial=0.0) < 1e-12, eom
    return {"mois": eom, "lignes": int(len(a)), "rotation_connue": float(a["tau"].notna().mean()),
            "part_perdants_calmes": float(a["perdant_calme"].mean())}


MOIS_CONTROLE = ("2017-06-30", "2019-11-30", "2023-03-31")


def controle_moteur(periode: str = "v1920") -> dict:
    """f-151 sans aucun perdant et f-152 avec z3 = z1 redonnent F03 à écart de VL nul."""
    pp, pc, fin = O.params_f03(), C.ParamsCouts(), PERIODES[periode][1]
    k = kit(periode)
    prep = B.preparer(k[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    tot = RENDEMENT_TOTAL_F03
    ref = B.simuler(prep, pp, pc, nom="F03", fin=fin, rendement_total=tot)["jour"]["nav"]
    v0 = variables()[["permno", "eom"]].assign(perdant_calme=0.0)
    nav1 = B.simuler(avec_departage(prep, v0), pp, pc, nom="f-151_vide", fin=fin, rendement_total=tot)["jour"]["nav"]
    s = score_horizons(k, k[["permno", "eom", "ridge"]].rename(columns={"ridge": "prev3"}))
    prep2 = B.preparer(s[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    nav2 = B.simuler(prep2, pp, pc, nom="f-152_z3_z1", fin=fin, rendement_total=tot)["jour"]["nav"]
    e1, e2 = float((nav1 / ref - 1).abs().max()), float((nav2 / ref - 1).abs().max())
    assert e1 < 1e-9 and e2 < 1e-6, (e1, e2)
    return {"periode": periode, "f151_sans_perdant_ecart_VL_max": e1, "f152_z3_egal_z1_ecart_VL_max": e2}


def controles() -> dict:
    """(b) point dans le temps sur trois mois, (c) fenêtres à trois mois, moteur ; écrits dans controles.json."""
    v = variables()
    chars, quot = lire_chars(), lire_quotidien()
    pit = [controle_point_dans_le_temps(m, chars, quot, v) for m in MOIS_CONTROLE]
    trace(f"(b) point dans le temps : {pit}")
    del chars, quot
    fen = controle_fenetres_trois_mois()
    trace(f"(c) fenêtres à trois mois vérifiées : {fen['etiquettes_verifiees']:,} étiquettes")
    mot = controle_moteur()
    trace(f"moteur : {mot}")
    desc = decrire(v)
    d = desc[(desc["eom"] >= "2016-12-31") & (desc["eom"] <= "2020-11-30")]
    out = {"point_dans_le_temps": pit, "fenetres_trois_mois": fen, "moteur": mot,
           "description_2017_2020": {"rotation_connue": float(d["rotation_connue"].mean()),
                                     "part_perdants_calmes": float(d["part_perdants_calmes"].mean()),
                                     "corr_rang_stmn_ret_1_0": float(d["corr_stmn_ret"].mean()),
                                     "corr_rang_stmn_taille": float(d["corr_stmn_taille"].mean()),
                                     "corr_rang_r_c_ret_1_0": float(d["corr_rc_ret"].mean())},
           "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    SORTIE.mkdir(parents=True, exist_ok=True)
    VR.ecrire_json(SORTIE / "controles.json", out)
    ecrire_csv(desc, SORTIE / "description_variables.csv")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["variables", "controles", "predire", "ic", "valider", "information_f04", "test"])
    e = a.parse_args().etape
    if e == "variables":
        variables(force=True)
    elif e == "controles":
        controles()
    elif e == "predire":
        predire("validation")
    elif e == "ic":
        ic("validation")
    elif e == "valider":
        valider()
    elif e == "information_f04":
        valider_f04()
    else:
        test()
