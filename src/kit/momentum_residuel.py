"""Momentum résiduel (Blitz, Huij et Martens 2011) et retournement résiduel d'un mois sur F04 à 271 lignes.
Règle du 25/10 dans JOURNAL.md, écrite et committée avant tout calcul de rendement et tout IC.

    PYTHONPATH=src uv run python -m kit.momentum_residuel signal      # rendements mensuels, régressions, signaux
    PYTHONPATH=src uv run python -m kit.momentum_residuel controles   # (b) point dans le temps, (c) resff3_12_1, (d)
    PYTHONPATH=src uv run python -m kit.momentum_residuel predire     # Ridge à 148 variables, 2017-2020, contrôle (a)
    PYTHONPATH=src uv run python -m kit.momentum_residuel ic          # IC 2017-2020
    PYTHONPATH=src uv run python -m kit.momentum_residuel valider     # 2017-2018, 2019-2020, regroupement, choix
    PYTHONPATH=src uv run python -m kit.momentum_residuel test --lecture T..   # refuse sans choix.json committé

Signal de la ligne du mois t (formation à la première séance après la fin de t, prévision de t + 1). Rendement
excédentaire mensuel du titre régressé, sur les 36 mois t - 35 à t (au moins 24), sur une constante, les trois facteurs
Fama-French mensuels et le rendement excédentaire de son secteur GICS à 2 chiffres (moyenne équipondérée des autres
titres du secteur, rendements écrêtés aux centiles 1 et 99 du mois). M = somme des résidus des mois t - 11 à t - 1
divisée par leur écart type (les onze mois présents) ; Rev = - résidu du mois t. Les mêmes sans le secteur (M_ff3,
Rev_ff3) servent au contrôle contre `resff3_12_1` et aux IC d'information.
Rendements : `ret` du panel depuis 2015-01 ; pour 2014-02 à 2014-12, `seas_1_1an` de la ligne m + 11, qui ne sert
qu'à une formation t >= m + 11. Les étapes `signal` à `valider` ne lisent aucune cible postérieure à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import time
import zipfile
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
from . import saisonnalite as SA
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "momentum_residuel"
CACHE = C.CACHE / "momentum_residuel"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, momentum résiduel, règle committée le 25/10 avant tout calcul de rendement"
REFERENCE = "F04"
CONTEXTE = "F03"
LIGNE_RIDGE = "f-100_resmom_ridge"
LIGNE_RANG = "f-101_resmom_rang25"
LIGNE_REV = "f-102_resrev_rang25"
LIGNES = {REFERENCE: "kit", CONTEXTE: "kit", LIGNE_RIDGE: "ridge148", LIGNE_RANG: "rang_M", LIGNE_REV: "rang_rev"}
CANDIDATS = [LIGNE_RIDGE, LIGNE_RANG, LIGNE_REV]
POIDS = 0.25
FENETRE = 36                  # mois de régression, t - 35 à t
OBS_MIN = 24                  # mois présents au moins dans la fenêtre
MOIS_MOMENTUM = (11, 1)       # résidus de t - 11 à t - 1, le mois t sauté
PAIRS_MIN = 10                # autres titres du secteur au moins pour sa moyenne
ECRETAGE = (0.01, 0.99)       # pour la moyenne du secteur seulement
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
TOL_REPRISE = 0.005
PARAMS_271 = F4.SORTIE / "parametres_271.json"
REPRISE_F04 = F4.SORTIE
MOIS_CONTROLE = ("2017-06-30", "2019-11-30", "2023-03-31")
FF_MENSUELS = Path("historique") / "facteurs" / "F-F_Research_Data_Factors_CSV.zip"
COLONNES_SIGNAL = ["M", "Rev", "M_ff3", "Rev_ff3", "n_obs", "secteur"]
# signaux d'information des IC : nom -> colonne de la table des signaux
SIGNAUX_IC = {"M_secteur": "M", "M_ff3": "M_ff3", "resff3_12_1": "resff3_12_1", "Rev_secteur": "Rev",
              "Rev_ff3": "Rev_ff3", "moins_ret_1_0": "moins_ret_1_0"}

trace, ecrire_json, ecrire_pickle, ecrire_parquet = VR.trace, VR.ecrire_json, VR.ecrire_pickle, VR.ecrire_parquet
ecrire_csv, mois_entier, ecreter = SA.ecrire_csv, SA.mois_entier, SA.ecreter


# --- 1. Rendements mensuels, facteurs, signal -------------------------------------------------------------------------

def chemin_externe(relatif: Path) -> Path:
    """Fichier de donnees_externes du worktree s'il existe, sinon celui du dépôt principal (hors git)."""
    for racine in (C.EXTERNES, C.CACHE.resolve().parent / "donnees_externes"):
        if (racine / relatif).exists():
            return racine / relatif
    raise FileNotFoundError(str(relatif))


def lire_ff_mensuels(contenu: str) -> pd.DataFrame:
    """Facteurs Fama-French mensuels (Mkt-RF, SMB, HML, RF en décimal), index = mois entier (année x 12 + mois - 1).
    Seul le premier bloc du fichier (les mois) est lu ; les moyennes annuelles qui suivent sont ignorées."""
    lignes = []
    for brut in contenu.splitlines():
        x = [v.strip() for v in brut.split(",")]
        if len(x) == 5 and len(x[0]) == 6 and x[0].isdigit():
            lignes.append([int(x[0])] + [float(v) for v in x[1:]])
        elif lignes and x and x[0] and not (len(x[0]) == 6 and x[0].isdigit()):
            break
    f = pd.DataFrame(lignes, columns=["aaaamm", "mkt", "smb", "hml", "rf"])
    f.index = (f["aaaamm"] // 100) * 12 + f["aaaamm"] % 100 - 1
    return f[["mkt", "smb", "hml", "rf"]] / 100.0


def facteurs_ff() -> pd.DataFrame:
    z = zipfile.ZipFile(chemin_externe(FF_MENSUELS))
    return lire_ff_mensuels(z.read(z.namelist()[0]).decode("latin1"))


def table_rendements(p: pd.DataFrame) -> pd.DataFrame:
    """Rendement du mois par titre : `ret` des lignes du panel ; avant le premier mois du panel, `seas_1_1an` de la
    ligne m + 11. Colonnes permno, mois, r (non écrêté), sect (secteur de la ligne qui le porte), connu (mois de
    cette ligne)."""
    m = mois_entier(p["eom"])
    premier = int(m.min())
    sect = PF.code_secteur(p["gics"].to_numpy()).astype(np.int64)
    perm = p["permno"].to_numpy(np.int64)
    a = pd.DataFrame({"permno": perm, "mois": m, "r": p["ret"].to_numpy(np.float64), "sect": sect, "connu": m})
    b = pd.DataFrame({"permno": perm, "mois": m - 11, "r": p["seas_1_1an"].to_numpy(np.float64), "sect": sect,
                      "connu": m})
    b = b[b["mois"] < premier]
    t = pd.concat([a, b], ignore_index=True)
    t = t[np.isfinite(t["r"])].reset_index(drop=True)
    if t.duplicated(["permno", "mois"]).any():
        raise ValueError("table des rendements non unique sur (permno, mois)")
    return t


def matrices(rend: pd.DataFrame, permnos: np.ndarray) -> dict:
    """Tables larges (mois x permno) : r, r écrêté dans son mois, secteur (-1 absent), mois où la valeur est connue."""
    mois = np.arange(int(rend["mois"].min()), int(rend["mois"].max()) + 1)
    i = rend["mois"].to_numpy(np.int64) - mois[0]
    j = np.searchsorted(permnos, rend["permno"].to_numpy(np.int64))
    T, N = len(mois), len(permnos)
    r = np.full((T, N), np.nan)
    rw = np.full((T, N), np.nan)
    sect = np.full((T, N), -1, dtype=np.int64)
    connu = np.full((T, N), np.iinfo(np.int64).max, dtype=np.int64)
    r[i, j] = rend["r"].to_numpy(np.float64)
    rw[i, j] = ecreter(rend["r"].to_numpy(np.float64), rend["mois"].to_numpy(), ECRETAGE)
    sect[i, j] = rend["sect"].to_numpy(np.int64)
    connu[i, j] = rend["connu"].to_numpy(np.int64)
    return {"mois": mois, "r": r, "rw": rw, "sect": sect, "connu": connu}


def moindres_carres(Y: np.ndarray, X: np.ndarray, masque: np.ndarray, obs_min: int) -> tuple[np.ndarray, np.ndarray]:
    """MCO titre par titre sur les mois du masque. Y (T x N), X (T x N x k). Renvoie (résidus T x N, NaN hors masque ou
    si moins de obs_min mois ; nombre de mois)."""
    m = masque.astype(np.float64)
    Xz = np.where(masque[..., None], X, 0.0)
    yz = np.where(masque, Y, 0.0)
    XtX = np.einsum("tn,tnk,tnl->nkl", m, Xz, Xz)
    Xty = np.einsum("tn,tnk->nk", yz, Xz)
    n = masque.sum(axis=0)
    ok = n >= obs_min
    if ok.any():
        ok[ok] = np.linalg.matrix_rank(XtX[ok]) == X.shape[2]
    b = np.full((Y.shape[1], X.shape[2]), np.nan)
    if ok.any():
        b[ok] = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    e = Y - np.einsum("tnk,nk->tn", np.nan_to_num(X), b)
    e = np.where(masque & ok[None, :], e, np.nan)
    return e, n


def signal_formation(t: int, permno_t: np.ndarray, sect_t: np.ndarray, mat: dict, ff: pd.DataFrame,
                     permnos: np.ndarray) -> dict:
    """Signaux des titres `permno_t` à la formation du mois entier t, avec les seules valeurs connues à t."""
    mois = mat["mois"]
    it = int(t - mois[0])
    i0 = max(0, it - FENETRE + 1)
    w = slice(i0, it + 1)
    mw = mois[w]
    f = ff.reindex(mw)
    if f.isna().any().any():
        raise ValueError(f"facteurs Fama-French manquants dans la fenêtre de {t}")
    connu = mat["connu"][w] <= t
    rw = np.where(connu, mat["rw"][w], np.nan)
    sect = np.where(connu, mat["sect"][w], -1)
    nsect = 100
    ok_s = np.isfinite(rw) & (sect >= 0)
    somme = np.zeros((len(mw), nsect))
    nombre = np.zeros((len(mw), nsect))
    for k in range(len(mw)):
        somme[k] = np.bincount(sect[k, ok_s[k]], weights=rw[k, ok_s[k]], minlength=nsect)
        nombre[k] = np.bincount(sect[k, ok_s[k]], minlength=nsect)
    J = np.searchsorted(permnos, permno_t)
    s = np.asarray(sect_t, dtype=np.int64)
    propre = ok_s[:, J] & (sect[:, J] == s[None, :])
    num = somme[:, s] - np.where(propre, rw[:, J], 0.0)
    den = nombre[:, s] - propre
    rf = f["rf"].to_numpy()
    moy_sect = np.where(den >= PAIRS_MIN, num / np.maximum(den, 1.0), np.nan) - rf[:, None]
    y = np.where(connu[:, J], mat["r"][w][:, J], np.nan) - rf[:, None]
    base = np.column_stack([np.ones(len(mw)), f[["mkt", "smb", "hml"]].to_numpy()])
    X3 = np.broadcast_to(base[:, None, :], (len(mw), len(J), 4))
    X5 = np.concatenate([X3, moy_sect[..., None]], axis=2)
    m3 = np.isfinite(y)
    m5 = m3 & np.isfinite(moy_sect)
    out = {}
    lo, hi = MOIS_MOMENTUM
    k_mom = [k for k in range(len(mw)) if t - lo <= mw[k] <= t - hi]
    for nom, X, msk in (("", X5, m5), ("_ff3", X3, m3)):
        e, n = moindres_carres(y, X, msk, OBS_MIN)
        em = e[k_mom] if len(k_mom) == lo - hi + 1 else np.full((lo - hi + 1, len(J)), np.nan)
        complet = np.isfinite(em).all(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.std(np.where(complet[None, :], em, 0.0), axis=0, ddof=1)
            mom = np.where(complet & (sd > 0), em.sum(axis=0) / np.where(sd > 0, sd, 1.0), np.nan)
        out["M" + nom] = mom
        out["Rev" + nom] = -e[-1] if mw[-1] == t else np.full(len(J), np.nan)
        out["n_obs" + nom] = n.astype(np.float64)
    return out


def signal_residuel(p: pd.DataFrame, rend: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
    """Signaux de chaque ligne de `p` (permno, eom, gics). Pour la ligne du mois t, ne lit que des rendements de mois
    au plus t portés par une ligne de mois au plus t, et les facteurs des mois t - 35 à t."""
    permnos = np.union1d(rend["permno"].to_numpy(np.int64), p["permno"].to_numpy(np.int64))
    mat = matrices(rend, permnos)
    t_ligne = mois_entier(p["eom"])
    sect = PF.code_secteur(p["gics"].to_numpy()).astype(np.int64)
    perm = p["permno"].to_numpy(np.int64)
    cols = {c: np.full(len(p), np.nan) for c in ("M", "Rev", "M_ff3", "Rev_ff3", "n_obs", "n_obs_ff3")}
    for t in np.unique(t_ligne):
        idx = np.flatnonzero(t_ligne == t)
        if t - mat["mois"][0] + 1 < OBS_MIN:
            continue
        o = signal_formation(int(t), perm[idx], sect[idx], mat, ff, permnos)
        for c in cols:
            cols[c][idx] = o[c]
    out = pd.DataFrame({"permno": perm, "eom": pd.to_datetime(p["eom"]).to_numpy(), **cols, "secteur": sect})
    return out


def lire_panel() -> pd.DataFrame:
    """Colonnes du panel utiles au signal et aux IC d'information, dans l'ordre de cache/rangs_cles.parquet."""
    cles, _, _ = M.rangs_mensuels()
    p = VR.colonnes_panel(["ret", "seas_1_1an", "gics", "resff3_12_1", "resff3_6_1", "ret_1_0", "ret_12_1"])
    p.insert(0, "eom", pd.to_datetime(cles["eom"]).to_numpy())
    p.insert(0, "permno", cles["permno"].to_numpy(np.int64))
    return p


def signaux(force: bool = False) -> pd.DataFrame:
    """Table des signaux de toutes les lignes du panel (cache/momentum_residuel/signaux.parquet), ordre de rangs_cles,
    avec `resff3_12_1` et `moins_ret_1_0` du panel pour les IC d'information."""
    f = CACHE / "signaux.parquet"
    if f.exists() and not force:
        s = pd.read_parquet(f)
        s["eom"] = pd.to_datetime(s["eom"])
        return s
    t0 = time.time()
    p = lire_panel()
    rend = table_rendements(p)
    ecrire_parquet(rend, CACHE / "rendements.parquet")
    s = signal_residuel(p, rend, facteurs_ff())
    s["resff3_12_1"] = p["resff3_12_1"].to_numpy(np.float64)
    s["moins_ret_1_0"] = -p["ret_1_0"].to_numpy(np.float64)
    ecrire_parquet(s, f)
    trace(f"signaux : {len(s):,} lignes, M connu sur {s['M'].notna().mean():.1%}, Rev sur {s['Rev'].notna().mean():.1%}"
          f" ({time.time() - t0:.0f} s)")
    return s


def correlation_mensuelle(s: pd.DataFrame, a: str, b: str) -> pd.Series:
    """Corrélation de rang de deux colonnes, mois par mois, parmi les lignes où les deux existent."""
    def c(g):
        g = g[[a, b]].dropna()
        return g[a].rank().corr(g[b].rank()) if len(g) > 50 else np.nan
    return s.groupby("eom")[[a, b]].apply(c)


def decrire(s: pd.DataFrame) -> pd.DataFrame:
    """Couverture et corrélations de rang moyennes par année, sans rendement futur."""
    paires = (("M_ff3", "resff3_12_1"), ("M", "resff3_12_1"), ("M", "M_ff3"), ("Rev", "moins_ret_1_0"),
              ("Rev", "Rev_ff3"), ("Rev_ff3", "moins_ret_1_0"), ("M", "Rev"))
    cor = {f"corr_{a}_{b}": correlation_mensuelle(s, a, b) for a, b in paires}
    lignes = []
    for an, g in s.groupby(s["eom"].dt.year):
        d = {"annee": an, "lignes": len(g), "part_M": float(g["M"].notna().mean()),
             "part_Rev": float(g["Rev"].notna().mean()), "part_resff3_12_1": float(g["resff3_12_1"].notna().mean()),
             "mois_moyens": float(g["n_obs"].mean())}
        for k, v in cor.items():
            x = v[v.index.year == an]
            d[k] = float(x.mean()) if x.notna().any() else np.nan
        lignes.append(d)
    return pd.DataFrame(lignes)


# --- 2. Ridge à 148 variables (f-100) ---------------------------------------------------------------------------------

def rang_m(cles: pd.DataFrame, s: pd.DataFrame) -> np.ndarray:
    """148e colonne : rang mensuel dense de M dans [-1, 1], transformation de modele.rangs_mensuels."""
    if not ((s["permno"].to_numpy() == cles["permno"].to_numpy()).all()
            and (pd.to_datetime(s["eom"]).to_numpy() == pd.to_datetime(cles["eom"]).to_numpy()).all()):
        raise ValueError("signaux et rangs_cles ne sont pas dans le même ordre")
    x = s["M"].to_numpy(np.float64)
    out = np.empty(len(x), dtype=np.float32)
    for idx in pd.Series(np.arange(len(x))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(x[idx][:, None])[:, 0].astype(np.float32)
    return out


class ContexteRidge(RR.ContexteRidge):
    """Comme reaction_resultats.ContexteRidge, avec le rang de M comme seule entrée ajoutée aux 147 du kit."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        self.y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        self.Z = np.hstack([X, rang_m(cles, signaux())[:, None]])
        t0 = time.time()
        self.S = VR.Sommes(self.Z, self.y, np.ones(len(self.y)), self.mois_cible)
        trace(f"sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")


def chemin_pred(periode: str, ligne: str) -> Path:
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


kit = SA.kit


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-100 ; contrôle (a) : la référence par les sommes retombe sur les prévisions de F04."""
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
    preds, j100 = ctx.predire(True, etape)
    correl = {}
    for p, t in preds.items():
        ecrire_parquet(t, chemin_pred(p, LIGNE_RIDGE))
        a = t[["permno", "eom", "ridge"]].merge(kit(p)[["permno", "eom", "ridge"]], on=["permno", "eom"],
                                                suffixes=("", "_kit"))
        correl[p] = float(a.groupby("eom")[["ridge", "ridge_kit"]].apply(
            lambda g: g["ridge"].rank().corr(g["ridge_kit"].rank())).mean())
    trace(f"corrélation de rang moyenne de f-100 avec la prévision de F04 : {correl}")
    journal = {"reference": {**j_ref, "controle_a": controle}, LIGNE_RIDGE: j100,
               "corr_rang_moyenne_avec_F04": correl}
    SORTIE.mkdir(parents=True, exist_ok=True)
    ecrire_json(f_j, journal)
    return journal


# --- 3. Scores des lignes ---------------------------------------------------------------------------------------------

melanger = SA.melanger


def score(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions passées au moteur pour une ligne (permno, eom, ridge)."""
    mode = LIGNES[ligne]
    if mode == "ridge148":
        t = pd.read_parquet(chemin_pred(periode, LIGNE_RIDGE))[["permno", "eom", "ridge"]]
        t["eom"] = pd.to_datetime(t["eom"])
        return t
    k = kit(periode)
    if mode == "rang_M":
        return melanger(k, signaux(), "M")
    if mode == "rang_rev":
        return melanger(k, signaux(), "Rev")
    return k[["permno", "eom", "ridge"]]


# --- 4. IC ------------------------------------------------------------------------------------------------------------

def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels : univers du panel, vendables, neutralisés contre bêta et styles, nets de la prévision du kit."""
    ref = kit(periode)
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = F4.params()
    s = signaux()
    tables = {REFERENCE: ref[["permno", "eom", "ridge"]], LIGNE_RIDGE: score(periode, LIGNE_RIDGE),
              LIGNE_RANG: score(periode, LIGNE_RANG), LIGNE_REV: score(periode, LIGNE_REV)}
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
            net = SA.residu_rang(x[mk], kv[mk]) if mk.sum() > 10 and nom != REFERENCE else np.array([])
            lignes.append({"periode": periode, "quoi": nom, "mois_cible": mc,
                           "univers": RR.correlation_rang(u["ridge"].to_numpy(), u["ret_exc_lead1m"].to_numpy()),
                           "tradables": RR.correlation_rang(x[m], r[m]),
                           "neutralise": RR.correlation_rang(xn[m], r[m]),
                           "net_prevision": RR.correlation_rang(net, r[mk]) if len(net) else np.nan,
                           "n_univers": int(len(u)), "n_tradables": int(m.sum())})
    return pd.DataFrame(lignes)


def ic(etape: str = "validation") -> pd.DataFrame:
    periodes = VALIDATION if etape == "validation" else ("test",)
    t = pd.concat([ic_periode(p) for p in periodes], ignore_index=True)
    groupes = ({"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)} if etape == "validation"
               else {"test": ["test"]})
    res = SA.resumer_ic(t, groupes)
    nom = "ic_validation" if etape == "validation" else "ic_test"
    ecrire_csv(t, SORTIE / f"{nom}_mensuel.csv")
    ecrire_csv(res, SORTIE / f"{nom}.csv")
    final = "2017-2020" if etape == "validation" else "test"
    trace("\n" + res[res["periode"] == final].round(3).to_string(index=False))
    return res


# --- 5. Simulations, part propre, regroupement, choix -----------------------------------------------------------------

params_271 = SA.params_271


def chemin_series(periode: str, ligne: str) -> Path:
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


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
        out.update(SA.mesurer(res, obj), note="")
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                       "initiales": ini, "annuel": SA.annuel(res).assign(ligne=ligne, periode=periode)},
                      chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 5) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/momentum_residuel/<période>.csv."""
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


def regrouper_tout(tables: dict) -> tuple[pd.DataFrame, dict]:
    """Lignes 2017-2020 regroupées, part propre comprise ; jours par ligne (None si refusée)."""
    F = SA.facteurs_arcana()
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
            d.update(SA.part_propre(res["jour"], F))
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
    """Règle : t >= 1,5 contre F04, bêtas dans ±0,10, rotation < 400 %, aucun refus, +0,10 d'IR net."""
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
        dc["eligible"] = bool((not refus) and np.isfinite(dc["IR_net"]) and dc["betas"] and dc["rotation_ok"]
                              and dc["marge"] and dc["t_suffisant"])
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
    F = SA.facteurs_arcana()
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    for i, n in t["ligne"].items():
        if jours.get(n) is not None:
            for k, x in SA.part_propre(jours[n], F).items():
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
    """Copie du panel où ret, seas_1_1an et gics des lignes postérieures à `fin` sont changés."""
    y = p.copy()
    apres = pd.to_datetime(y["eom"]) > fin
    for c in ("ret", "seas_1_1an"):
        y.loc[apres, c] = -3 * y.loc[apres, c] + 1.0
    y.loc[apres, "gics"] = "15101010"
    return y


def controle_point_dans_le_temps(eom: str, p: pd.DataFrame, s: pd.DataFrame, ff: pd.DataFrame | None = None) -> dict:
    """Contrôle (b) : signaux d'un mois identiques avec le panel et les facteurs coupés à la fin du mois, puis avec les
    lignes et les facteurs des mois suivants perturbés."""
    fin = pd.Timestamp(eom)
    ff = facteurs_ff() if ff is None else ff
    t = int(mois_entier(pd.Series([fin]))[0])
    cols = ["M", "Rev", "M_ff3", "Rev_ff3", "n_obs"]
    a = s[s["eom"] == fin].sort_values("permno").reset_index(drop=True)
    ff2 = ff.copy()
    ff2.loc[ff2.index > t] = -ff2.loc[ff2.index > t] + 0.05
    for q, f in ((p[pd.to_datetime(p["eom"]) <= fin], ff[ff.index <= t]), (perturber_apres(p, fin), ff2)):
        x = signal_residuel(q[pd.to_datetime(q["eom"]) == fin], table_rendements(q), f)
        x = x.sort_values("permno").reset_index(drop=True)
        assert (x["permno"].to_numpy() == a["permno"].to_numpy()).all(), eom
        A, X = a[cols].to_numpy(np.float64), x[cols].to_numpy(np.float64)
        assert (np.isnan(A) == np.isnan(X)).all() and np.nanmax(np.abs(A - X), initial=0.0) < 1e-9, eom
    return {"mois": eom, "lignes": int(len(a)), "part_M": float(a["M"].notna().mean()),
            "part_Rev": float(a["Rev"].notna().mean()), "mois_moyens": float(a["n_obs"].mean())}


def controle_resff3(s: pd.DataFrame) -> dict:
    """Contrôle (c) : M_ff3 (Blitz, Huij et Martens sur Fama-French) retombe sur `resff3_12_1` du panel."""
    c = correlation_mensuelle(s[s["eom"] >= pd.Timestamp("2016-12-31")], "M_ff3", "resff3_12_1").dropna()
    out = {"mois": int(len(c)), "corr_rang_moyenne": float(c.mean()), "corr_rang_mediane": float(c.median()),
           "corr_rang_min": float(c.min())}
    assert out["corr_rang_moyenne"] > 0.9, out
    return out


def controle_poids_nul() -> dict:
    """Contrôle (d) : à poids nul, les scores de f-101 et f-102 sont identiques à la prévision de F04."""
    s = signaux()
    out = {}
    for p in VALIDATION:
        k = kit(p)
        for col in ("M", "Rev"):
            m = melanger(k, s, col, poids=0.0)
            assert np.array_equal(m["ridge"].to_numpy(), k["ridge"].to_numpy(), equal_nan=True), (p, col)
        out[p] = "identiques"
    return out


def controles() -> dict:
    """(b), (c), (d) et description de la couverture ; écrits dans controles.json, avant toute simulation."""
    s = signaux()
    p = lire_panel()
    ff = facteurs_ff()
    pit = [controle_point_dans_le_temps(m, p, s, ff) for m in MOIS_CONTROLE]
    trace(f"(b) point dans le temps : {pit}")
    cr = controle_resff3(s)
    trace(f"(c) M_ff3 contre resff3_12_1 : {cr}")
    pn = controle_poids_nul()
    trace(f"(d) poids nul : {pn}")
    params_271()
    desc = decrire(s)
    ecrire_csv(desc, SORTIE / "couverture.csv")
    trace("\n" + desc.round(3).to_string(index=False))
    out = {"point_dans_le_temps": pit, "resff3_12_1": cr, "poids_nul": pn,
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
