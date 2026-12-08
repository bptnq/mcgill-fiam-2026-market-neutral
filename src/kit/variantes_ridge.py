"""Variantes du Ridge passées dans la construction F03 (règle du 24/10, 15:25, dans JOURNAL.md, commit a74e52f).

    PYTHONPATH=src uv run python -m kit.variantes_ridge entrees    # variables 8-K et rangs dans le secteur (cache)
    PYTHONPATH=src uv run python -m kit.variantes_ridge predire    # prévisions 2017-2020 de chaque ligne et contrôles
    PYTHONPATH=src uv run python -m kit.variantes_ridge ic         # IC de rang 2017-2020 : univers, tradables, neutralisé
    PYTHONPATH=src uv run python -m kit.variantes_ridge valider    # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.variantes_ridge test       # refuse sans choix.json committé ; une seule lecture

Seul le modèle change : la construction est F03 (sorties/retenue.json). Chaque Ridge se calcule à partir de sommes
mensuelles pondérées (effectifs, sommes et produits croisés des entrées et de la cible), ce qui rend la pénalité, la
fenêtre et le rythme de réestimation libres sans relire le panel. Les étapes `predire`, `ic` et `valider` ne lisent
aucune cible ni aucun rendement postérieur à 2020-12.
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
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF

SORTIE = C.SORTIES / "variantes_ridge"
CACHE = C.CACHE / "variantes_ridge"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = {"v1718": ("2017-01-01", "2018-12-31"), "v1920": ("2019-01-01", "2020-12-31"),
            "test": (C.DEBUT_OOS, C.FIN_OOS)}
VALIDATION = ("v1718", "v1920")
ALPHAS = (10.0 ** np.arange(-1, 8.1, 0.1)) * 0.5          # grille de modele.walk_forward
DEBUT_TRAIN = np.datetime64(C.PREMIER_MOIS_CIBLE[:7], "M")
FENETRE_MOIS = 60
DECALAGE_8K = 1
CAPITAL = C.MANDAT.capital_initial
TOL_PREV = 0.9999                           # corrélation de rang mensuelle minimale avec les prévisions du kit
TOL_IC = 1e-4
TOL_REPRISE = 0.005
REPRISE = C.SORTIES / "validation_2017_2018"
REGLE = "JOURNAL.md, variantes du Ridge, 24/10 15:25 (commit a74e52f à 15:20:06), mise en œuvre de 14:38"

# ligne : (entrées, cible, poids, calendrier, nettoyage 8-K)
LIGNES = {
    REFERENCE: ("kit", "brut", False, "annuel", False),
    "f-021_cible_rang": ("kit", "rang", False, "annuel", False),
    "f-022_poids_cap": ("kit", "brut", True, "annuel", False),
    "f-023_fenetre5": ("kit", "brut", False, "fenetre5", False),
    "f-024_mensuel": ("kit", "brut", False, "mensuel", False),
    "f-025_8k": ("8k", "brut", False, "annuel", True),
    "f-026_secteur_ajout": ("secteur_ajout", "brut", False, "annuel", False),
    "f-026_secteur_seul": ("secteur_seul", "brut", False, "annuel", False),
    "f-027_rang_cap": ("kit", "rang", True, "annuel", False),
}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def ecrire_json(chemin, obj) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, chemin)


def ecrire_pickle(obj, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, chemin)


def ecrire_parquet(t: pd.DataFrame, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_parquet(tmp, index=False)
    os.replace(tmp, chemin)


def mois(x) -> np.ndarray:
    """Dates (fin de mois) en mois numpy."""
    return np.asarray(pd.to_datetime(x).to_numpy(), dtype="datetime64[M]")


# --- 1. Entrées ------------------------------------------------------------------------------------------------------

def colonnes_panel(noms: list[str]) -> pd.DataFrame:
    """Colonnes du panel dans l'ordre de cache/rangs_cles.parquet (vérifié)."""
    from . import donnees as D
    cles, _, _ = M.rangs_mensuels()
    p = D.panel()
    if not (p["permno"].to_numpy() == cles["permno"].to_numpy()).all() or not (p["eom"] == cles["eom"]).all():
        raise ValueError("panel et rangs_cles ne sont pas dans le même ordre")
    return p[noms].reset_index(drop=True)


def rangs_groupe(bloc: np.ndarray) -> np.ndarray:
    """Transformation de modele.rangs_mensuels sur un bloc : médiane du bloc, rang dense ramené à [-1, 1]."""
    med = np.nanmedian(np.where(np.isnan(bloc).all(0), 0.0, bloc), axis=0) if len(bloc) else 0
    bloc = np.where(np.isnan(bloc), med, bloc)
    r = rankdata(bloc, method="dense", axis=0) - 1.0
    mx = r.max(axis=0)
    return np.where(mx > 0, r / np.where(mx > 0, mx, 1) * 2 - 1, 0.0)


def rangs_secteur(force: bool = False) -> np.ndarray:
    """Les 147 caractéristiques en rangs [-1, 1] dans leur secteur GICS à 2 chiffres et leur mois (cache)."""
    f = CACHE / "rangs_secteur.npy"
    if f.exists() and not force:
        return np.load(f)
    cles, X, caracs = M.rangs_mensuels()
    p = colonnes_panel(caracs + ["gics"])
    brut = p[caracs].to_numpy(dtype=np.float64)
    sect = PF.code_secteur(p["gics"].to_numpy())
    S = np.empty_like(X)
    groupes = pd.DataFrame({"eom": cles["eom"].to_numpy(), "s": sect}).groupby(["eom", "s"]).indices
    for idx in groupes.values():
        S[idx] = rangs_groupe(brut[idx]).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, S)
    trace(f"rangs dans le secteur : {len(groupes)} groupes mois x secteur")
    return S


def variables_8k(force: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """31 variables 8-K de l'étape 1 au décalage d'un jour, en rangs mensuels, et k8_covered (comme reprise_qualifs)."""
    f = CACHE / "variables_8k.npz"
    from . import modele_pistes as MP
    E = MP.charger_main_etape1()
    noms = E.filing_feature_names()
    if f.exists() and not force:
        z = np.load(f)
        return z["X8"], z["couvert"], noms
    from fiam.paths import DATA_DIR
    cles, _, _ = M.rangs_mensuels()
    keys = cles[["permno", "eom"]].reset_index(drop=True)
    brut = E.filing_features(keys, E.load_filings(DATA_DIR), lag_days=DECALAGE_8K)
    couvert = ((brut["k8_months_since_202"] < 12) | (brut["k8_n_3m"] > 0)).to_numpy(dtype=np.float64)
    X8 = E.rank_by_month(pd.concat([keys[["eom"]], brut], axis=1), noms).to_numpy(dtype=np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / "variables_8k.tmp.npz"
    np.savez(tmp, X8=X8, couvert=couvert)
    os.replace(tmp, f)
    trace(f"variables 8-K : {X8.shape[1]} colonnes, couverture {couvert.mean():.3f}")
    return X8, couvert, noms


def entrees(nom: str) -> np.ndarray:
    """Matrice des entrées d'une famille, alignée sur cache/rangs_cles.parquet."""
    _, X, _ = M.rangs_mensuels()
    if nom == "kit":
        return X
    if nom == "8k":
        X8, couvert, _ = variables_8k()
        return np.hstack([X, X8, couvert[:, None].astype(np.float32)])
    S = rangs_secteur()
    if nom == "secteur_ajout":
        return np.hstack([X, S])
    if nom == "secteur_seul":
        return S
    raise ValueError(nom)


def cible_rang(y: np.ndarray, eom: np.ndarray) -> np.ndarray:
    """Rang de la cible dans son mois parmi les lignes connues, rangs moyens, centré et ramené à [-1, 1]."""
    out = np.full(len(y), np.nan)
    for idx in pd.Series(np.arange(len(y))).groupby(np.asarray(eom)).indices.values():
        ok = idx[~np.isnan(y[idx])]
        n = len(ok)
        if n > 1:
            out[ok] = (rankdata(y[ok]) - (n + 1) / 2) / ((n - 1) / 2)
        elif n == 1:
            out[ok] = 0.0
    return out


def poids_cap(me: np.ndarray, eom: np.ndarray, connu: np.ndarray) -> np.ndarray:
    """Racine de la capitalisation du mois t (manquante : médiane du mois), moyenne 1 par mois parmi les lignes connues."""
    w = np.sqrt(np.where(me > 0, me, np.nan))
    for idx in pd.Series(np.arange(len(w))).groupby(np.asarray(eom)).indices.values():
        b = w[idx]
        med = np.nanmedian(b) if np.isfinite(b).any() else 1.0
        b = np.where(np.isnan(b), med, b)
        k = connu[idx]
        w[idx] = b / (b[k].mean() if k.any() else b.mean())
    return w


# --- 2. Ridge par sommes mensuelles ------------------------------------------------------------------------------------

class Sommes:
    """Sommes pondérées par mois cible : n, Σx, Σxx', Σy, Σxy, Σy², sur les lignes dont la cible est connue."""

    def __init__(self, Z: np.ndarray, y: np.ndarray, w: np.ndarray, mois_cible: np.ndarray, taille: int = 4000):
        connu = ~np.isnan(y)
        self.mois = np.unique(mois_cible[connu])
        m, p = len(self.mois), Z.shape[1]
        self.n, self.sy, self.syy = np.zeros(m), np.zeros(m), np.zeros(m)
        self.sx, self.sxy, self.sxx = np.zeros((m, p)), np.zeros((m, p)), np.zeros((m, p, p))
        for k, mc in enumerate(self.mois):
            idx = np.flatnonzero(connu & (mois_cible == mc))
            for a in range(0, len(idx), taille):
                i = idx[a:a + taille]
                b, ww, yy = Z[i].astype(np.float64), w[i], y[i]
                bw = b * ww[:, None]
                self.n[k] += ww.sum()
                self.sy[k] += ww @ yy
                self.syy[k] += ww @ (yy * yy)
                self.sx[k] += bw.sum(0)
                self.sxy[k] += bw.T @ yy
                self.sxx[k] += bw.T @ b

    def total(self, debut, fin) -> dict:
        """Sommes des mois cibles de debut à fin inclus (mois numpy)."""
        k = (self.mois >= debut) & (self.mois <= fin)
        if not k.any():
            raise ValueError(f"aucun mois cible de {debut} à {fin}")
        return {"n": self.n[k].sum(), "sy": self.sy[k].sum(), "syy": self.syy[k].sum(), "sx": self.sx[k].sum(0),
                "sxy": self.sxy[k].sum(0), "sxx": self.sxx[k].sum(0), "mois": int(k.sum())}


def ajuster(tr: dict, va: dict | None = None, alpha: float | None = None) -> dict:
    """Ridge sur la cible centrée, entrées standardisées sur l'entraînement ; pénalité imposée ou choisie sur `va`."""
    n = tr["n"]
    mu = tr["sx"] / n
    sd = np.sqrt(np.maximum(np.diag(tr["sxx"]) / n - mu * mu, 0.0))
    sd[sd < 1e-12] = 1.0
    ym = tr["sy"] / n
    G = (tr["sxx"] - n * np.outer(mu, mu)) / np.outer(sd, sd)
    Xy = (tr["sxy"] - n * mu * ym) / sd
    vp, V = np.linalg.eigh(G)
    Vxy = V.T @ Xy
    out = {"mu": mu, "sd": sd, "ym": ym, "n_train": float(n), "mois_train": tr["mois"]}
    if alpha is None:
        if va is None:
            raise ValueError("ni pénalité ni validation")
        nv = va["n"]
        zz = (va["sxx"] - np.outer(va["sx"], mu) - np.outer(mu, va["sx"]) + nv * np.outer(mu, mu)) / np.outer(sd, sd)
        zy = (va["sxy"] - ym * va["sx"] - mu * va["sy"] + nv * mu * ym) / sd
        yy = va["syy"] - 2 * ym * va["sy"] + nv * ym * ym
        mse = []
        for a in ALPHAS:
            b = V @ (Vxy / (vp + a))
            mse.append((yy - 2 * b @ zy + b @ zz @ b) / nv)
        k = int(np.argmin(mse))
        alpha, out["mse_val"] = float(ALPHAS[k]), float(mse[k])
    out["alpha"] = float(alpha)
    out["b"] = V @ (Vxy / (vp + alpha))
    return out


def prevoir(Z: np.ndarray, lignes: np.ndarray, mod: dict) -> np.ndarray:
    return ((Z[lignes].astype(np.float64) - mod["mu"]) / mod["sd"]) @ mod["b"] + mod["ym"]


def residu_mensuel(eom: np.ndarray, s: np.ndarray, expo: np.ndarray) -> np.ndarray:
    """Résidu mensuel de s sur une constante et `expo` (nettoyage de la présence dans le corpus 8-K)."""
    out = np.full(len(s), np.nan)
    for idx in pd.Series(np.arange(len(s))).groupby(np.asarray(eom)).indices.values():
        ok = idx[~np.isnan(s[idx])]
        A = np.column_stack([np.ones(len(ok)), expo[ok]])
        coef, *_ = np.linalg.lstsq(A, s[ok], rcond=None)
        out[ok] = s[ok] - A @ coef
    return out


# --- 3. Calendriers ----------------------------------------------------------------------------------------------------

def m(s: str) -> np.datetime64:
    return np.datetime64(s, "M")


def debut_fenetre(fin: np.datetime64, cal: str) -> np.datetime64:
    if cal == "fenetre5":
        return max(DEBUT_TRAIN, fin - np.timedelta64(FENETRE_MOIS - 1, "M"))
    return DEBUT_TRAIN


def modele_annee_test(S: Sommes, annee: int, cal: str, alpha: float | None = None) -> dict:
    """Modèle de l'année de test `annee` : entraînement jusqu'à (Y-3)-12, pénalité choisie sur (Y-2)-(Y-1)."""
    fin = m(f"{annee - 3}-12")
    tr = S.total(debut_fenetre(fin, cal), fin)
    va = S.total(m(f"{annee - 2}-01"), m(f"{annee - 1}-12"))
    return ajuster(tr, va, alpha)


class Contexte:
    """Panel, cible et poids d'une ligne, et ses sommes mensuelles."""

    def __init__(self, ligne: str):
        fam, cible, pond, cal, net8k = LIGNES[ligne]
        self.ligne, self.cal, self.net8k = ligne, cal, net8k
        cles, _, _ = M.rangs_mensuels()
        self.cles = cles
        self.eom = mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        self.y = cible_rang(y, self.eom) if cible == "rang" else y
        connu = ~np.isnan(self.y)
        if pond:
            me = colonnes_panel(["me"])["me"].to_numpy(dtype=np.float64)
            self.w = poids_cap(me, self.eom, connu)
        else:
            self.w = np.ones(len(y))
        self.Z = entrees(fam)
        self.couvert = variables_8k()[1] if net8k else None
        t0 = time.time()
        self.S = Sommes(self.Z, self.y, self.w, self.mois_cible)
        trace(f"{ligne} : sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")

    def sortie(self, lignes: np.ndarray, s: np.ndarray) -> pd.DataFrame:
        out = self.cles.loc[lignes, ["permno", "eom", "date", "ret_exc_lead1m"]].copy()
        out["mois_cible"] = (self.cles.loc[lignes, "eom"] + pd.offsets.MonthEnd(1)).values
        out["ridge_brut"] = s
        out["ridge"] = residu_mensuel(self.eom[lignes], s, self.couvert[lignes]) if self.net8k else s
        return out.reset_index(drop=True)

    def lignes_de(self, debut: str, fin: str, borne_eom: str | None = None) -> np.ndarray:
        k = (self.mois_cible >= m(debut)) & (self.mois_cible <= m(fin))
        if borne_eom is not None:
            k &= self.eom <= m(borne_eom)
        return np.flatnonzero(k)

    def verifier(self, fin_train: np.datetime64, lignes: np.ndarray, quoi: str) -> None:
        """Aucune cible d'entraînement réalisée après la première prévision (fin de mois t de la première ligne)."""
        if fin_train > self.eom[lignes].min():
            raise K.Violation(f"{self.ligne} {quoi} : entraînement jusqu'à {fin_train}, prévision dès {self.eom[lignes].min()}")


def alphas_reference() -> dict:
    """Pénalités du kit par année de test (sorties/modele_journal.json)."""
    j = json.loads((C.SORTIES / "modele_journal.json").read_text(encoding="utf-8"))
    return {int(x["annee_test"]): float(x["alpha_ridge"]) for x in j}


def predire_validation(ctx: Contexte) -> tuple[dict, dict]:
    """Prévisions 2017-2018 et 2019-2020 d'une ligne, et son journal. Aucune cible de 2021 ou après n'est lue."""
    journal = {}
    if ctx.cal == "mensuel":
        alpha = alphas_reference()[2021]
        preds = {}
        for per in VALIDATION:
            lignes = ctx.lignes_de(*PERIODES[per])
            morceaux = []
            for t in np.unique(ctx.eom[lignes]):
                li = lignes[ctx.eom[lignes] == t]
                mod = ajuster(ctx.S.total(DEBUT_TRAIN, t), alpha=alpha)
                ctx.verifier(t, li, f"mensuel {t}")
                morceaux.append((li, prevoir(ctx.Z, li, mod)))
            li = np.concatenate([a for a, _ in morceaux])
            preds[per] = ctx.sortie(li, np.concatenate([b for _, b in morceaux]))
        journal["mensuel"] = {"alpha": alpha, "regle": "pénalité du modèle de 2021 de la référence, entraînement 2015-02 à t"}
        return preds, journal
    m21 = modele_annee_test(ctx.S, 2021, ctx.cal)
    journal["modele_2021"] = {"alpha": m21["alpha"], "mse_val": m21["mse_val"], "n_train": m21["n_train"],
                              "mois_train": m21["mois_train"]}
    li = ctx.lignes_de(*PERIODES["v1920"])
    ctx.verifier(m("2018-12"), li, "v1920")
    preds = {"v1920": ctx.sortie(li, prevoir(ctx.Z, li, m21))}
    morceaux = []
    for annee in (2017, 2018):
        fin = m(f"{annee - 1}-12")
        mod = ajuster(ctx.S.total(debut_fenetre(fin, ctx.cal), fin), alpha=m21["alpha"])
        li = ctx.lignes_de(f"{annee}-01-01", f"{annee}-12-31")
        ctx.verifier(fin, li, str(annee))
        morceaux.append(ctx.sortie(li, prevoir(ctx.Z, li, mod)))
        journal[f"modele_{annee}"] = {"alpha": mod["alpha"], "n_train": mod["n_train"], "mois_train": mod["mois_train"]}
    preds["v1718"] = pd.concat(morceaux, ignore_index=True)
    return preds, journal


def predire_test(ctx: Contexte) -> tuple[pd.DataFrame, dict]:
    """Prévisions 2021-2026 d'une ligne (étape test seulement)."""
    borne = str((pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1)).date())
    journal, morceaux = {}, []
    if ctx.cal == "mensuel":
        ref = alphas_reference()
        lignes = ctx.lignes_de(*PERIODES["test"], borne_eom=borne)
        for t in np.unique(ctx.eom[lignes]):
            li = lignes[ctx.eom[lignes] == t]
            annee = int(str(t + np.timedelta64(1, "M"))[:4])
            mod = ajuster(ctx.S.total(DEBUT_TRAIN, t), alpha=ref[annee])
            ctx.verifier(t, li, f"mensuel {t}")
            morceaux.append(ctx.sortie(li, prevoir(ctx.Z, li, mod)))
        journal["mensuel"] = {"alphas": ref}
        return pd.concat(morceaux, ignore_index=True), journal
    for annee in C.ANNEES_TEST:
        mod = modele_annee_test(ctx.S, annee, ctx.cal)
        li = ctx.lignes_de(f"{annee}-01-01", f"{annee}-12-31", borne_eom=borne)
        ctx.verifier(m(f"{annee - 3}-12"), li, str(annee))
        morceaux.append(ctx.sortie(li, prevoir(ctx.Z, li, mod)))
        journal[str(annee)] = {"alpha": mod["alpha"], "mse_val": mod["mse_val"], "n_train": mod["n_train"],
                               "mois_train": mod["mois_train"]}
    return pd.concat(morceaux, ignore_index=True), journal


def chemin_pred(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit_reference(periode: str) -> pd.DataFrame:
    """Prévisions du kit pour une période : test, modèle de 2021 pour 2019-2020, ridge_annee pour 2017-2018."""
    if periode == "test":
        return pd.read_parquet(C.SORTIES / "predictions.parquet")
    if periode == "v1920":
        return pd.read_parquet(C.SORTIES / "predictions_validation.parquet")
    from .validation_2017_2018 import penalite, ridge_annee
    cles, X, _ = M.rangs_mensuels()
    return pd.concat([ridge_annee(cles, X, a, penalite())[0] for a in (2017, 2018)], ignore_index=True)


def ic_mensuel(t: pd.DataFrame, col: str = "ridge") -> pd.Series:
    p = t.dropna(subset=["ret_exc_lead1m", col])
    return p.groupby("mois_cible")[[col, "ret_exc_lead1m"]].apply(
        lambda g: g[col].rank().corr(g["ret_exc_lead1m"].rank()))


def resume_ic(ic: pd.Series) -> dict:
    ic = ic.dropna()
    return {"ic": float(ic.mean()), "t": float(ic.mean() / ic.std() * np.sqrt(len(ic))), "mois": int(len(ic))}


def controle_reference(mien: pd.DataFrame, kit: pd.DataFrame, periode: str) -> dict:
    """Contrôle (a) : la référence recalculée retombe sur les prévisions du kit."""
    a = mien.merge(kit[["permno", "eom", "ridge"]], on=["permno", "eom"], suffixes=("", "_kit"), how="outer")
    if a["ridge"].isna().any() or a["ridge_kit"].isna().any():
        raise SystemExit(f"contrôle (a) {periode} : lignes différentes ({len(mien)} contre {len(kit)})")
    corr = a.groupby("eom")[["ridge", "ridge_kit"]].apply(lambda g: g["ridge"].rank().corr(g["ridge_kit"].rank()))
    ic_m = resume_ic(ic_mensuel(a, "ridge"))["ic"]
    ic_k = resume_ic(ic_mensuel(a, "ridge_kit"))["ic"]
    out = {"corr_rang_min": float(corr.min()), "ic": ic_m, "ic_kit": ic_k, "ecart_max_rel": float(
        (a["ridge"] - a["ridge_kit"]).abs().max() / a["ridge_kit"].abs().max())}
    if out["corr_rang_min"] < TOL_PREV or abs(ic_m - ic_k) > TOL_IC:
        raise SystemExit(f"contrôle (a) {periode} échoué : {out}")
    return out


def predire(etape: str = "validation") -> dict:
    """Prévisions de toutes les lignes (cache), contrôle (a) ; `etape` = 'validation' ou 'test'."""
    periodes = VALIDATION if etape == "validation" else ("test",)
    f_j = SORTIE / ("modele.json" if etape == "validation" else "modele_test.json")
    journal = json.loads(f_j.read_text(encoding="utf-8")) if f_j.exists() else {}
    for ligne in LIGNES:
        if all(chemin_pred(p, ligne).exists() for p in periodes) and ligne in journal:
            continue
        ctx = Contexte(ligne)
        if etape == "validation":
            preds, jl = predire_validation(ctx)
        else:
            pt, jl = predire_test(ctx)
            preds = {"test": pt}
        for p, t in preds.items():
            ecrire_parquet(t, chemin_pred(p, ligne))
        if ligne == REFERENCE:
            jl["controle_a"] = {p: controle_reference(preds[p], kit_reference(p), p) for p in periodes}
            if etape == "test":
                ref = alphas_reference()
                ecarts = {a: (jl[str(a)]["alpha"], ref[a]) for a in C.ANNEES_TEST if abs(jl[str(a)]["alpha"] / ref[a] - 1) > 1e-6}
                if ecarts:
                    raise SystemExit(f"contrôle (a) : pénalités du kit non retrouvées {ecarts}")
            elif abs(jl["modele_2021"]["alpha"] / alphas_reference()[2021] - 1) > 1e-6:
                raise SystemExit("contrôle (a) : pénalité de 2021 non retrouvée")
            trace(f"contrôle (a) {etape} : {jl['controle_a']}")
        journal[ligne] = jl
        ecrire_json(f_j, journal)
        del ctx
    if etape == "validation":
        verifier_f023()
    return journal


def verifier_f023() -> None:
    """f-023 est identique à la référence sur 2017-2020 : sa fenêtre de 60 mois n'y mord pas."""
    for p in VALIDATION:
        a, b = pd.read_parquet(chemin_pred(p, REFERENCE)), pd.read_parquet(chemin_pred(p, "f-023_fenetre5"))
        if len(a) != len(b) or not np.array_equal(a["ridge"].to_numpy(), b["ridge"].to_numpy()):
            raise SystemExit(f"f-023 diffère de la référence en {p}")


# --- 4. IC de rang : univers, tradables, signal neutralisé ------------------------------------------------------------

def masque_tradable(ctx: dict, pp: C.ParamsPortefeuille) -> np.ndarray:
    """Titres que F03 peut vendre à la formation, capacité comptée au capital initial."""
    pos_short = pp.brut_cible / 2 / pp.n_short * CAPITAL
    m_ = C.MANDAT
    return (ctx["univers"] & (ctx["adv"] * pp.max_jours_adv >= pos_short)
            & (ctx["me_formation"] >= m_.plancher_short_me) & (ctx["me_eom"] >= m_.plancher_short_me))


def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels de chaque ligne sur une période, dans les trois ensembles."""
    ref = pd.read_parquet(chemin_pred(periode, REFERENCE))
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = O.params_f03()
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    f_de = {}
    for eom in ref["eom"].unique():
        f = int(np.searchsorted(dates, eom, side="right"))
        if f in prep["formations"]:
            f_de[pd.Timestamp(eom)] = f
    lignes = []
    for ligne in LIGNES:
        t = pd.read_parquet(chemin_pred(periode, ligne))
        univ = ic_mensuel(t)
        for eom, g in t.groupby("eom"):
            f = f_de.get(pd.Timestamp(eom))
            if f is None:
                continue
            c = prep["formations"][f]
            g = g[g["permno"].isin(j_de)]
            j = g["permno"].map(j_de).to_numpy()
            s = np.full(len(prep["permnos"]), np.nan)
            r = np.full(len(prep["permnos"]), np.nan)
            s[j], r[j] = g["ridge"].to_numpy(), g["ret_exc_lead1m"].to_numpy()
            mt = masque_tradable(c, pp) & ~np.isnan(r) & ~np.isnan(s)
            sn = PF.neutraliser_signal(s, c, styles=True)
            mc = pd.Timestamp(eom) + pd.offsets.MonthEnd(1)
            lignes.append({"periode": periode, "ligne": ligne, "mois_cible": mc, "univers": univ.get(mc, np.nan),
                           "tradables": pd.Series(s[mt]).rank().corr(pd.Series(r[mt]).rank()),
                           "neutralise": pd.Series(sn[mt]).rank().corr(pd.Series(r[mt]).rank()),
                           "n_tradables": int(mt.sum())})
    return pd.DataFrame(lignes)


def resumer_ic(t: pd.DataFrame, groupes: dict) -> pd.DataFrame:
    out = []
    for nom, pers in groupes.items():
        for ligne in LIGNES:
            g = t[(t["ligne"] == ligne) & t["periode"].isin(pers)]
            d = {"periode": nom, "ligne": ligne, "tradables_moyens": float(g["n_tradables"].mean())}
            for col in ("univers", "tradables", "neutralise"):
                r = resume_ic(g[col])
                d[f"ic_{col}"], d[f"t_{col}"] = r["ic"], r["t"]
            d["mois"] = int(len(g))
            out.append(d)
    return pd.DataFrame(out)


def ic(etape: str = "validation") -> pd.DataFrame:
    periodes = VALIDATION if etape == "validation" else ("test",)
    t = pd.concat([ic_periode(p) for p in periodes], ignore_index=True)
    groupes = {"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)} if etape == "validation" \
        else {"test": ["test"]}
    res = resumer_ic(t, groupes)
    nom = "ic_validation" if etape == "validation" else "ic_test"
    O.ecrire_atomique(t, SORTIE / f"{nom}_mensuel.csv")
    O.ecrire_atomique(res, SORTIE / f"{nom}.csv")
    trace("\n" + res.round(3).to_string(index=False))
    return res


# --- 5. Simulations -------------------------------------------------------------------------------------------------

def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def mesurer(res: dict) -> dict:
    from .paquet_signaux import mesurer as mesurer_ps
    out = mesurer_ps(res)
    out["lignes_moyenne"] = float(res["jour"]["n"].mean())
    return out


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : préparation, simulation F03, mesures, séries gardées."""
    t0 = time.time()
    pred = pd.read_parquet(chemin_pred(periode, ligne))[["permno", "eom", "ridge"]]
    prep = B.preparer(pred, "ridge", debut=PERIODES[periode][0])
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    try:
        res = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1])
        out.update(mesurer(res), note="")
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                       "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 6) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/variantes_ridge/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    if a_faire:
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = [ex.submit(executer_ligne, p, n) for p, n in a_faire]
            for fu in futurs:
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


def regrouper(ligne: str, notes: dict) -> dict:
    """2017-2020 : séries des deux périodes jointes (mise en œuvre de 14:38, point 1)."""
    from .validation_2017_2018 import regrouper_series
    out = {"periode": "2017-2020", "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out
    a, b = (pickle.loads(chemin_series(p, ligne).read_bytes()) for p in VALIDATION)
    out.update(mesurer(regrouper_series(a, b)), note="")
    return out


def verifier_reprise(tables: dict, reg: pd.DataFrame) -> dict:
    """Contrôle (b) : F03 redonne les IR nets de sorties/validation_2017_2018/ à TOL_REPRISE près."""
    ecarts = {}
    for p, t in {**tables, "regroupe": reg}.items():
        ref = pd.read_csv(REPRISE / f"{p}.csv").set_index("ligne").loc[REFERENCE, "IR_net"]
        ecarts[p] = float(t.set_index("ligne").loc[REFERENCE, "IR_net"] - ref)
    if max(abs(x) for x in ecarts.values()) > TOL_REPRISE:
        raise SystemExit(f"contrôle (b) échoué : écarts d'IR net de F03 {ecarts}")
    return ecarts


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, choix sur 2017-2020 (choix.json)."""
    # f-023 a les prévisions de la référence sur 2017-2020 (verifier_f023) : elle n'y est pas resimulée.
    verifier_f023()
    travaux = [(p, n) for p in VALIDATION for n in LIGNES if n != "f-023_fenetre5"]
    tables = lancer(travaux)
    for p in VALIDATION:
        t = tables[p]
        if not (t["ligne"] == "f-023_fenetre5").any():
            r = t.set_index("ligne").loc[REFERENCE].to_dict()
            r.update(ligne="f-023_fenetre5", statut="candidat", note="", secondes=0.0)
            tables[p] = pd.concat([t, pd.DataFrame([r])], ignore_index=True)
            O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
            src = chemin_series(p, REFERENCE)
            ecrire_pickle(pickle.loads(src.read_bytes()), chemin_series(p, "f-023_fenetre5"))
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    notes = {n: {p: tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION} for n in LIGNES}
    notes = {n: {p: ("" if pd.isna(x) else x) for p, x in d.items()} for n, d in notes.items()}
    reg = pd.DataFrame([regrouper(n, notes[n]) for n in LIGNES])
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    ecarts = verifier_reprise({"v1718": tables["v1718"], "v1920": tables["v1920"]}, reg)
    trace(f"contrôle (b) : écarts d'IR net de F03 {ecarts}")
    an = [pickle.loads(chemin_series(p, n).read_bytes())["annuel"].assign(ligne=n) for p in VALIDATION for n in LIGNES]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = O.choisir(reg, CANDIDATS)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), controle_b_ecarts_IR_net=ecarts,
                 test_2021_2026="ni prévu ni simulé avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est retenue, seul ce fichier la désigne")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur candidat éligible : {choix['meilleur_candidat']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; aucune cible future."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = O.choisir(pd.read_csv(SORTIE / "regroupe.csv"), CANDIDATS)
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_candidat"] == ch["meilleur_candidat"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    # Réestimation mensuelle : retirer les cibles après t ne change pas le modèle de la formation t.
    cles, X, _ = M.rangs_mensuels()
    mc = mois(cles["eom"]) + np.timedelta64(1, "M")
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    t = m("2019-06")
    y2 = np.where(mc > t, np.nan, y)
    a = ajuster(Sommes(X, y, np.ones(len(y)), mc).total(DEBUT_TRAIN, t), alpha=alphas_reference()[2021])
    b = ajuster(Sommes(X, y2, np.ones(len(y)), mc).total(DEBUT_TRAIN, t), alpha=alphas_reference()[2021])
    assert np.array_equal(a["b"], b["b"]) and a["ym"] == b["ym"]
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
    """Une seule lecture du test pour toutes les lignes : prévisions, IC, simulations, année par année."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
        ecrire_json(f_h, h)
    predire("test")
    ic("test")
    tables = lancer([("test", n) for n in LIGNES], ouvriers=len(LIGNES))
    an = [pickle.loads(chemin_series("test", n).read_bytes())["annuel"] for n in LIGNES
          if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return tables["test"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["entrees", "predire", "ic", "valider", "test"])
    e = a.parse_args().etape
    if e == "entrees":
        variables_8k()
        rangs_secteur()
    elif e == "predire":
        predire("validation")
    elif e == "ic":
        ic("validation")
    elif e == "valider":
        valider()
    else:
        test()
