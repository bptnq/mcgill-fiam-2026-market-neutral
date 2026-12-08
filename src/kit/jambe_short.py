"""Jambe courte : repère comparable, appariement, momentum du mois croisé avec la rotation, conservation à trois mois.

Règle écrite et committée le 24/10 avant tout calcul, diagnostic compris (JOURNAL.md, commit 974e61a). Étapes, dans
cet ordre ; chacune reprend ce qui est déjà écrit :

    PYTHONPATH=src uv run python -m kit.jambe_short previsions   # rotation du mois, STM, Ridge à 148 variables, Ridge à 3 mois
    PYTHONPATH=src uv run python -m kit.jambe_short diagnostic   # repère comparable de la retenue, validation puis test
    PYTHONPATH=src uv run python -m kit.jambe_short validation   # candidats et lignes d'information, IC partiel, choix.json
    PYTHONPATH=src uv run python -m kit.jambe_short test         # refuse sans choix.json ; toutes les lignes, une fois
    PYTHONPATH=src uv run python -m kit.jambe_short glissante    # validation glissante, pour information
    PYTHONPATH=src uv run python -m kit.jambe_short graphique    # graphique et tableau du diagnostic pour le deck

« Vendables » : titres que la jambe courte pouvait vendre à la formation (signal, cotation, au moins 500 M$ en fin de
mois et à la formation, filtre de capacité du moteur pour une ligne short à la VL de la formation). Les variantes ne
changent que le choix des noms, par la clé « choix_jambes » du contexte que lit portefeuille.cibles ; B_score change
le score lui-même. Poids, neutralités, bande et contrôles du moteur restent ceux de la retenue.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import attribution as AT
from . import backtest as B
from . import config as C
from . import controles as K
from . import diagnostics as G
from . import donnees as D
from . import modele as M
from . import portefeuille as PF
from . import rapport as RP
from .secteur_risque import params_retenue

SORTIE = C.SORTIES / "jambe_short"
CACHE = C.CACHE / "jambe_short"
PERIODES = {"validation": ("2019-01-01", "2020-12-31"), "test": (C.DEBUT_OOS, C.FIN_OOS)}
QUINTILES = 5
MIN_CELLULE = 6                 # titres vendables d'une cellule à la formation, sinon secteur, sinon quintile
ECRETAGE_REPERE = AT.CLIP_RENDEMENT
ECRETAGE_IC = 0.50
GROUPE_DEPARTAGE = 2            # B1 : groupe des 2 x n_short plus faibles signaux vendables
BORNE_BETA = 0.10
MARGE_IR = 0.10
T_MIN_IC = 2.0
ALPHAS_RIDGE = (10.0 ** np.arange(-1, 8.1, 0.1)) * 0.5     # grille de modele.walk_forward

# ligne -> statut, choix des noms (fonction et paramètres), tampon s'il change, signal s'il change
LIGNES = {
    "retenue": {"statut": "retenue"},
    "A_apparie_5": {"statut": "candidat", "choix": ("apparie", 5)},
    "A_apparie_10": {"statut": "candidat", "choix": ("apparie", 10)},
    "A_apparie_20": {"statut": "candidat", "choix": ("apparie", 20)},
    "B_departage": {"statut": "candidat", "choix": ("departage",)},
    "B_score": {"statut": "candidat", "signal": "b_score"},
    "C_3mois_t5": {"statut": "candidat", "choix": ("trois_mois",), "tampon": 5.0},
    "C_3mois_t2_5": {"statut": "candidat", "choix": ("trois_mois",), "tampon": 2.5, "meme_tampon": "retenue_t2_5"},
    "C_3mois_t1_5": {"statut": "candidat", "choix": ("trois_mois",), "tampon": 1.5, "meme_tampon": "retenue_t1_5"},
    "retenue_t2_5": {"statut": "information", "tampon": 2.5},
    "retenue_t1_5": {"statut": "information", "tampon": 1.5},
}
CANDIDATS = tuple(n for n, d in LIGNES.items() if d["statut"] == "candidat")
LIGNES_B = ("B_departage", "B_score")
JAMBES = ("long", "short")
COMPOSANTES = ("univers", "secteur_taille", "choix", "ponderation")


def trace(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


# --- 1. Rotation du mois et momentum croisé (B) -------------------------------------------------------------

def rotation(dolvol, me, dernier_prix, prix_moyen, seances):
    """Actions échangées / actions en circulation, par séance : dolvol x dernier prix / (me x 1e6 x prix moyen) / séances.

    me en M$, dolvol en dollars du mois. Le prix moyen ramène le volume en dollars à un volume en actions ; sans lui, un
    titre qui a baissé dans le mois aurait une rotation gonflée.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        x = (np.asarray(dolvol, dtype=np.float64) * np.asarray(dernier_prix, dtype=np.float64)
             / (np.asarray(me, dtype=np.float64) * 1e6 * np.asarray(prix_moyen, dtype=np.float64))
             / np.asarray(seances, dtype=np.float64))
    return np.where(np.isfinite(x) & (x >= 0), x, np.nan)


def rotation_mensuelle(force: bool = False) -> pd.DataFrame:
    """Rendement et rotation du mois t pour chaque ligne du panel (permno, eom), prix tirés du fichier quotidien du mois."""
    f = CACHE / "rotation.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    d = pd.read_parquet(D.quotidien_parquet(), columns=["permno", "date", "prc"])
    d["date"] = pd.to_datetime(d["date"])
    d["prc"] = d["prc"].abs().where(lambda x: x > 0)
    d["eom"] = d["date"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    d = d.sort_values(["permno", "date"])
    g = d.groupby(["permno", "eom"]).agg(prix_moyen=("prc", "mean"), dernier_prix=("prc", "last"),
                                         seances=("date", "size")).reset_index()
    p = D.lire_parquet(C.CHARS, ["permno", "eom", "me", "dolvol", "ret"])
    p["eom"] = pd.to_datetime(p["eom"])
    p["permno"] = p["permno"].astype(np.int64)
    g["permno"] = g["permno"].astype(np.int64)
    t = p.merge(g, on=["permno", "eom"], how="left", validate="one_to_one")
    t["rotation"] = rotation(t["dolvol"], t["me"], t["dernier_prix"], t["prix_moyen"], t["seances"])
    out = t[["permno", "eom", "ret", "rotation"]].rename(columns={"ret": "ret_mois"})
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f, index=False)
    return out


def rang_centre(x: np.ndarray, masque: np.ndarray | None = None) -> np.ndarray:
    """Rang moyen dans [-1, 1] parmi les valeurs finies du masque ; 0 ailleurs (au milieu)."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x) & (np.ones(len(x), dtype=bool) if masque is None else masque)
    out = np.zeros(len(x))
    n = int(ok.sum())
    if n >= 2:
        out[ok] = (rankdata(x[ok]) - 1.0) / (n - 1.0) * 2.0 - 1.0
    return out


def stm_formation(ctx: dict, masque: np.ndarray) -> np.ndarray:
    """STM = r x tau, rangs centrés du rendement et de la rotation du mois t pris parmi le masque (B1, IC partiel)."""
    return rang_centre(ctx["ret_mois"], masque) * rang_centre(ctx["rotation"], masque)


def rangs_mensuels_dense(x: np.ndarray, eom: np.ndarray) -> np.ndarray:
    """Rang dense dans [-1, 1] mois par mois, trous comblés par la médiane du mois (comme modele.rangs_mensuels)."""
    out = np.zeros(len(x), dtype=np.float32)
    for _, idx in pd.Series(np.arange(len(x))).groupby(np.asarray(eom)).indices.items():
        b = np.asarray(x[idx], dtype=np.float64)
        med = np.nanmedian(b) if np.isfinite(b).any() else 0.0
        b = np.where(np.isfinite(b), b, med)
        r = rankdata(b, method="dense") - 1.0
        mx = r.max()
        out[idx] = (r / mx * 2 - 1) if mx > 0 else 0.0
    return out


def stm_panel(cles: pd.DataFrame, X: np.ndarray, caracs: list[str]) -> np.ndarray:
    """148e variable de B2 : rang de ret_1_0 (déjà dans la matrice) x rang dense de la rotation du mois, sur le panel."""
    rot = rotation_mensuelle()
    r = cles[["permno", "eom"]].merge(rot, on=["permno", "eom"], how="left", validate="one_to_one")
    tau = rangs_mensuels_dense(r["rotation"].to_numpy(), cles["eom"].to_numpy())
    return (X[:, caracs.index("ret_1_0")].astype(np.float64) * tau).astype(np.float32)


# --- 2. Ridge du kit sur une autre matrice ou une autre cible ------------------------------------------------

def fenetres(cles: pd.DataFrame, annee: int, horizon: int = 1):
    """Lignes d'une année : entraînement et validation dont le dernier mois cible tombe dans la fenêtre, toute la
    validation (pour prévoir 2019-2020), test (config.decoupage)."""
    d = C.decoupage(annee)
    mc = cles["eom"] + pd.offsets.MonthEnd(1)
    der = cles["eom"] + pd.offsets.MonthEnd(horizon)       # dernier mois cible que lit l'étiquette
    tr = ((mc >= d["train_debut"]) & (der <= d["train_fin"])).to_numpy()
    va = ((mc >= d["val_debut"]) & (der <= d["val_fin"])).to_numpy()
    va_tous = ((mc >= d["val_debut"]) & (mc <= d["val_fin"])).to_numpy()
    te = ((mc >= d["test_debut"]) & (mc <= d["test_fin"])
          & (cles["eom"] <= pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1))).to_numpy()
    return tr, va, va_tous, te, d, der


def ridge_walk_forward(cles: pd.DataFrame, X: np.ndarray, y: np.ndarray, horizon: int = 1,
                       nom: str = "") -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Ridge du kit (modele.walk_forward) : standardisation sur l'entraînement, pénalité choisie chaque année par
    l'erreur quadratique de validation. Prévisions de 2019-2020 tirées des coefficients de 2021, comme le kit."""
    connu = ~np.isnan(y)
    val, tests, journal = None, [], []
    for annee in C.ANNEES_TEST:
        f_tr, f_va, va_tous, te, d, der = fenetres(cles, annee, horizon)
        tr, va = f_tr & connu, f_va & connu
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te], d)
        if not (der[tr].max() <= pd.Timestamp(d["train_fin"]) and der[va].max() <= pd.Timestamp(d["val_fin"])):
            raise K.Violation(f"{nom} {annee} : une étiquette lit un mois hors de sa fenêtre")
        mu = X[tr].mean(axis=0, dtype=np.float64)
        sd = X[tr].std(axis=0, dtype=np.float64)
        sd[sd == 0] = 1.0
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xva = ((X[va] - mu) / sd).astype(np.float32)
        ytr, yva = y[tr], y[va]
        ymoy = ytr.mean()
        Gm, Xy = M._gram(Xtr, ytr - ymoy)
        vp, V = np.linalg.eigh(Gm)
        Vxy = V.T @ Xy
        coefs = [V @ (Vxy / (vp + a)) for a in ALPHAS_RIDGE]
        mse = [np.mean((yva - (Xva @ c.astype(np.float32) + ymoy)) ** 2) for c in coefs]
        k = int(np.argmin(mse))
        coef = coefs[k].astype(np.float32)

        def prevoir(lignes):
            return ((X[lignes] - mu) / sd).astype(np.float32) @ coef + ymoy

        tests.append(pd.DataFrame({"permno": cles.loc[te, "permno"].to_numpy(), "eom": cles.loc[te, "eom"].to_numpy(),
                                   "prevision": prevoir(te)}))
        if annee == C.ANNEES_TEST[0]:
            val = pd.DataFrame({"permno": cles.loc[va_tous, "permno"].to_numpy(),
                                "eom": cles.loc[va_tous, "eom"].to_numpy(), "prevision": prevoir(va_tous)})
        journal.append({"modele": nom, "annee_test": annee, "horizon": horizon, "alpha": float(ALPHAS_RIDGE[k]),
                        "mse_val": float(mse[k]), "n_train": int(tr.sum()), "n_val": int(va.sum()),
                        "n_test": int(te.sum()), "dernier_mois_cible_train": str(der[tr].max().date()),
                        "dernier_mois_cible_val": str(der[va].max().date())})
    return val, pd.concat(tests, ignore_index=True), journal


def cible_trois_mois(cles: pd.DataFrame) -> np.ndarray:
    """Somme de ret_exc_lead1m des lignes t, t+1 et t+2 du même titre (mois consécutifs), NaN si l'une manque."""
    t = cles[["permno", "eom", "ret_exc_lead1m"]].reset_index()
    t = t.sort_values(["permno", "eom"])
    y = t["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    out = y.copy()
    for h in (1, 2):
        meme = (t["permno"].shift(-h) == t["permno"]) & (t["eom"].shift(-h) == t["eom"] + pd.offsets.MonthEnd(h))
        suivant = t["ret_exc_lead1m"].shift(-h).to_numpy(dtype=np.float64)
        out = np.where(meme.to_numpy(), out + suivant, np.nan)
    res = np.full(len(cles), np.nan)
    res[t["index"].to_numpy()] = out
    return res


def ecart_au_kit(val: pd.DataFrame, test: pd.DataFrame) -> float:
    """Plus grand écart entre une prévision réécrite et la colonne ridge des prévisions du kit."""
    ecarts = []
    for p, nom in [(val, "predictions_validation.parquet"), (test, "predictions.parquet")]:
        kit = pd.read_parquet(C.SORTIES / nom, columns=["permno", "eom", "ridge"])
        kit["eom"] = pd.to_datetime(kit["eom"]).astype("datetime64[ns]")
        m = p.assign(eom=pd.to_datetime(p["eom"]).astype("datetime64[ns]")).merge(
            kit, on=["permno", "eom"], how="inner", validate="one_to_one")
        if len(m) != len(kit):
            raise ValueError(f"{nom} : {len(m)} lignes communes sur {len(kit)}")
        ecarts.append(float(np.abs(m["prevision"] - m["ridge"]).max()))
    return max(ecarts)


def previsions(force: bool = False) -> dict:
    """Rotation, contrôle du Ridge réécrit, Ridge à 148 variables (B2) et Ridge à trois mois (C), en cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    rot = rotation_mensuelle(force)
    trace(f"rotation : {rot['rotation'].notna().mean():.1%} des lignes du panel")
    cles, X, caracs = M.rangs_mensuels()
    y1 = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    journal, controles = [], {}
    if force or not (CACHE / "controle_ridge.json").exists():
        val, test, j = ridge_walk_forward(cles, X, y1, 1, "controle_147")
        controles["ecart_max_au_kit"] = ecart_au_kit(val, test)
        (CACHE / "controle_ridge.json").write_text(json.dumps(controles), encoding="utf-8")
        trace(f"contrôle : Ridge réécrit contre le kit, écart max {controles['ecart_max_au_kit']:.2e}")
    controles = json.loads((CACHE / "controle_ridge.json").read_text(encoding="utf-8"))
    if controles["ecart_max_au_kit"] > 1e-5:
        raise ValueError(f"le Ridge réécrit ne redonne pas le kit : {controles['ecart_max_au_kit']:.2e}")
    if force or not (CACHE / "b_score_test.parquet").exists():
        X148 = np.column_stack([X, stm_panel(cles, X, caracs)])
        val, test, j = ridge_walk_forward(cles, X148, y1, 1, "b_score")
        del X148
        journal += j
        for nom, p in [("validation", val), ("test", test)]:
            p.rename(columns={"prevision": "ridge"}).to_parquet(CACHE / f"b_score_{nom}.parquet", index=False)
        trace("B2 : Ridge à 148 variables écrit")
    if force or not (CACHE / "trois_mois_test.parquet").exists():
        y3 = cible_trois_mois(cles)
        val, test, j = ridge_walk_forward(cles, X, y3, 3, "trois_mois")
        journal += j
        for nom, p in [("validation", val), ("test", test)]:
            p.rename(columns={"prevision": "prev3"}).to_parquet(CACHE / f"trois_mois_{nom}.parquet", index=False)
        trace("C : Ridge à trois mois écrit")
    if journal:
        pd.DataFrame(journal).to_csv(SORTIE / "ridge_penalites.csv", index=False)
    (SORTIE / "controles.json").write_text(json.dumps(controles, indent=1), encoding="utf-8")
    return controles


# --- 3. Choix des noms des variantes (clé « choix_jambes » du contexte) -------------------------------------

def vendables(ctx: dict, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT) -> np.ndarray:
    """Masque des titres que la jambe courte pouvait vendre à la formation (règle de portefeuille.cibles)."""
    with np.errstate(invalid="ignore"):
        cap = ctx["univers"] & (ctx["adv"] * pp.max_jours_adv >= pp.brut_cible / 2 / pp.n_short * nav)
        plancher = (ctx["me_formation"] >= m.plancher_short_me) & (ctx["me_eom"] >= m.plancher_short_me)
    return cap & plancher


def longs_retenue(s, elig_long, elig_short, w_actuel, pp):
    """Longs de la retenue, retirés ensuite de elig_short (comme portefeuille.cibles)."""
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    return longs


def voisinages(longs, E, beta, vol, secteur, k) -> dict:
    """Pour chaque long, les k vendables du même secteur les plus proches en bêta et volatilité, du plus proche au moins proche."""
    Ei = np.flatnonzero(E)
    sb = float(np.std(beta[Ei])) or 1.0
    sv = float(np.std(vol[Ei])) or 1.0
    out = {}
    for i in longs.tolist():
        cand = Ei[secteur[Ei] == secteur[i]]
        d = np.hypot((beta[cand] - beta[i]) / sb, (vol[cand] - vol[i]) / sv)
        out[i] = cand[np.argsort(d, kind="stable")[:k]]
    return out


def apparier(s, E, deja, longs, beta, vol, secteur, n, tampon, k) -> np.ndarray:
    """Shorts appariés aux longs : un short gardé doit rester voisin d'un long et dans la bande du tampon ; chaque long
    sans short prend le plus faible signal libre de son voisinage ; les plus faibles signaux libres complètent."""
    V = voisinages(longs, E, beta, vol, secteur, k)
    Ei = np.flatnonzero(E)
    ordre = Ei[np.argsort(s[Ei], kind="stable")]                 # plus faible signal d'abord
    position = {j: r for r, j in enumerate(ordre.tolist())}
    ensembles = {i: set(v.tolist()) for i, v in V.items()}
    voisins = set().union(*ensembles.values()) if ensembles else set()
    gardes = [j for j in np.flatnonzero(deja).tolist()
              if j in position and position[j] < tampon * n and j in voisins]
    gardes = sorted(gardes, key=lambda j: position[j])[:n]
    pris = set(gardes)
    longs_ordre = sorted(longs.tolist(), key=lambda i: -s[i])
    apparies = set()
    for j in gardes:
        for i in longs_ordre:
            if i not in apparies and j in ensembles[i]:
                apparies.add(i)
                break
    for i in longs_ordre:
        if len(pris) >= n:
            break
        if i in apparies:
            continue
        libres = [j for j in V[i].tolist() if j not in pris]
        if libres:
            pris.add(min(libres, key=lambda j: s[j]))
            apparies.add(i)
    for j in ordre.tolist():
        if len(pris) >= n:
            break
        pris.add(j)
    return np.array(sorted(pris, key=lambda j: position[j]), dtype=np.int64)


def choisir_apparie(s, elig_long, elig_short, w_actuel, ctx, pp, k):
    """A : longs de la retenue, shorts appariés dans le voisinage (secteur, bêta, volatilité) de chaque long."""
    longs = longs_retenue(s, elig_long, elig_short, w_actuel, pp)
    beta = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    shorts = apparier(s, elig_short, w_actuel < 0, longs, beta, ctx["vol"], ctx["secteur"], pp.n_short, pp.tampon, k)
    return longs, shorts


def departager(s: np.ndarray, E: np.ndarray, stm: np.ndarray, m: int) -> np.ndarray:
    """Signal dont les m plus faibles valeurs parmi E sont réordonnées par la moyenne des centiles de signal et de STM."""
    Ei = np.flatnonzero(E)
    groupe = Ei[np.argsort(s[Ei], kind="stable")][:m]
    if len(groupe) < 2:
        return s.copy()
    c_s = (rankdata(s[groupe]) - 1) / (len(groupe) - 1)
    c_stm = (rankdata(stm[groupe]) - 1) / (len(groupe) - 1)
    ordre = np.lexsort((s[groupe], 0.5 * c_s + 0.5 * c_stm))
    out = s.copy()
    out[groupe[ordre]] = np.sort(s[groupe])
    return out


def choisir_departage(s, elig_long, elig_short, w_actuel, ctx, pp):
    """B1 : longs de la retenue ; parmi les 2 x n plus faibles signaux vendables, STM départage."""
    longs = longs_retenue(s, elig_long, elig_short, w_actuel, pp)
    s2 = departager(s, elig_short, stm_formation(ctx, elig_short), GROUPE_DEPARTAGE * pp.n_short)
    shorts = PF.choisir_jambe(s2, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


def choisir_jambe_double(s1, s3, eligible, deja, n, tampon, sens) -> np.ndarray:
    """Comme portefeuille.choisir_jambe, mais une ligne tenue reste si son rang à un mois OU à trois mois est dans la bande."""
    idx = np.flatnonzero(eligible)
    if len(idx) == 0:
        return idx
    ordre1 = idx[np.argsort(-sens * s1[idx], kind="stable")]
    cle3 = np.where(np.isnan(s3[idx]), np.inf, -sens * s3[idx])
    ordre3 = idx[np.argsort(cle3, kind="stable")]
    pos1 = {j: r for r, j in enumerate(ordre1.tolist())}
    pos3 = {j: r for r, j in enumerate(ordre3.tolist())}
    gardes = [j for j in np.flatnonzero(deja).tolist()
              if j in pos1 and (pos1[j] < tampon * n or (np.isfinite(s3[j]) and pos3[j] < tampon * n))]
    gardes = sorted(gardes, key=lambda j: pos1[j])[:n]
    pris = set(gardes)
    for j in ordre1.tolist():
        if len(pris) >= n:
            break
        pris.add(j)
    return np.array(sorted(pris, key=lambda j: pos1[j]), dtype=np.int64)


def choisir_trois_mois(s, elig_long, elig_short, w_actuel, ctx, pp):
    """C : dans chaque jambe, une ligne tenue n'est vendue que si ses prévisions à un et à trois mois la sortent."""
    s3 = PF.neutraliser_signal(ctx["prev3"], ctx, styles=pp.neutralite == "facteurs")
    longs = choisir_jambe_double(s, s3, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts = choisir_jambe_double(s, s3, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


FONCTIONS = {"apparie": choisir_apparie, "departage": choisir_departage, "trois_mois": choisir_trois_mois}


# --- 4. Repère comparable -----------------------------------------------------------------------------------

def groupes_repere(me: np.ndarray, secteur: np.ndarray, V: np.ndarray, min_cellule: int = MIN_CELLULE):
    """Quintile de taille (bornes prises parmi les vendables) et niveau du repère : 0 cellule, 1 secteur, 2 quintile."""
    bornes = np.quantile(me[V], np.linspace(0, 1, QUINTILES + 1)[1:-1])
    q = np.searchsorted(bornes, np.nan_to_num(me, nan=0.0), side="right").astype(np.int64)
    sect = secteur.astype(np.int64)
    cle = sect * QUINTILES + q
    n_c = np.bincount(cle[V], minlength=int(cle.max()) + 1)
    n_s = np.bincount(sect[V], minlength=int(sect.max()) + 1)
    niveau = np.where(n_c[cle] >= min_cellule, 0, np.where(n_s[sect] >= min_cellule, 1, 2))
    return q, cle, niveau


def repere_du_jour(r: np.ndarray, V: np.ndarray, cle: np.ndarray, sect: np.ndarray, q: np.ndarray,
                   niveau: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, float]:
    """Repère de chaque ligne idx (moyenne de son groupe parmi les vendables, sans elle) et moyenne des vendables.

    r : rendements de la séance déjà écrêtés, NaN quand le titre ne cote pas.
    """
    rv = r[V]
    ok = ~np.isnan(rv)
    x = np.where(ok, rv, 0.0)
    moyenne = float(x.sum() / max(ok.sum(), 1))
    cles_V = [cle[V], sect[V], q[V]]
    cles_i = [cle[idx], sect[idx], q[idx]]
    S = [np.bincount(c, x, minlength=int(max(c.max(initial=0), ci.max(initial=0))) + 1) for c, ci in zip(cles_V, cles_i)]
    N = [np.bincount(c, ok, minlength=len(s_)) for c, s_ in zip(cles_V, S)]
    lev = niveau[idx]
    Si = np.choose(lev, [S[0][cles_i[0]], S[1][cles_i[1]], S[2][cles_i[2]]])
    Ni = np.choose(lev, [N[0][cles_i[0]], N[1][cles_i[1]], N[2][cles_i[2]]]).astype(np.float64)
    propre = V[idx] & ~np.isnan(r[idx])
    num = Si - np.where(propre, r[idx], 0.0)
    den = Ni - propre
    return np.where(den > 0, num / np.maximum(den, 1.0), moyenne), moyenne


def decomposer(w: np.ndarray, r: np.ndarray, p: np.ndarray, r_vend: float, r_kit: float) -> dict:
    """Rendement de chaque jambe contre l'univers du kit = univers + secteur et taille + choix + pondération."""
    out = {}
    for nom, m, sens in [("long", w > 0, 1.0), ("short", w < 0, -1.0)]:
        a = np.abs(w[m])
        G_, n = float(a.sum()), int(m.sum())
        if n == 0:
            out.update({f"{c}_{nom}": 0.0 for c in COMPOSANTES})
            continue
        e = r[m] - p[m]
        out[f"univers_{nom}"] = sens * G_ * (r_vend - r_kit)
        out[f"secteur_taille_{nom}"] = sens * float(a @ (p[m] - r_vend))
        out[f"choix_{nom}"] = sens * G_ / n * float(e.sum())
        out[f"ponderation_{nom}"] = sens * float((a - G_ / n) @ e)
    return out


def navs_formation(res: dict, dates: pd.DatetimeIndex) -> dict:
    """VL de chaque formation avant ses coûts (celle que lit le filtre de capacité de portefeuille.cibles)."""
    prog = res["rebal"][res["rebal"]["motif"] == "programme"].reset_index(drop=True)
    out = {}
    for f, rb in zip(res["formations"], prog.itertuples()):
        if f["date"] != rb.date:
            raise ValueError("formations et rééquilibrages programmés désalignés")
        out[int(np.searchsorted(dates, f["date"]))] = f["nav"] / (1.0 - rb.cout_frac)
    return out


def repere(res: dict, prep: dict, pp: C.ParamsPortefeuille) -> dict:
    """Décomposition quotidienne de chaque jambe contre le repère comparable, détail par ligne et niveaux des repères."""
    R, dates = prep["R"], prep["dates"]
    navs = navs_formation(res, dates)
    jours_f = sorted(prep["formations"])
    k, f_courant = -1, None
    jour, details, niveaux = [], [], []
    for t, idx, w, r in res["lignes"]:
        while k + 1 < len(jours_f) and jours_f[k + 1] < t:
            k += 1
        if k < 0 or len(idx) == 0:
            continue
        f = jours_f[k]
        if f != f_courant:
            ctx = prep["formations"][f]
            V = vendables(ctx, navs[f], pp)
            q, cle, niveau = groupes_repere(ctx["me_formation"], ctx["secteur"], V)
            U = ctx["univers"]
            f_courant = f
        rj = np.clip(R[t].astype(np.float64), -ECRETAGE_REPERE, ECRETAGE_REPERE)
        ru = rj[U]
        r_kit = float(np.nanmean(ru)) if (~np.isnan(ru)).any() else 0.0
        p, r_vend = repere_du_jour(rj, V, cle, ctx["secteur"].astype(np.int64), q, niveau, idx)
        jour.append({"date": dates[t], "r_vendables": r_vend, "r_kit": r_kit, **decomposer(w, r, p, r_vend, r_kit)})
        details.append(pd.DataFrame({"t": t, "k": k, "j": idx, "w": w, "c": w * r, "c_kit": w * (r - r_kit),
                                     "c_repere": w * (r - p)}))
        niveaux.append(pd.DataFrame({"w": w, "niveau": niveau[idx], "vendable": V[idx]}))
    nv = pd.concat(niveaux, ignore_index=True)
    jambe = np.where(nv["w"] > 0, "long", "short")
    part = {f"{j}_niveau_{n}": float(((jambe == j) & (nv["niveau"] == n)).sum() / max((jambe == j).sum(), 1))
            for j in JAMBES for n in range(3)}
    part.update({f"{j}_hors_vendables": float(((jambe == j) & ~nv["vendable"]).sum() / max((jambe == j).sum(), 1))
                 for j in JAMBES})
    return {"jour": pd.DataFrame(jour).set_index("date"), "details": pd.concat(details, ignore_index=True),
            "niveaux": part}


def reussite(d: pd.DataFrame) -> pd.DataFrame:
    """Taux de réussite et ratio gain moyen / perte moyenne par ligne-mois et par séjour : brut, contre le kit, contre le repère."""
    d = d.sort_values(["j", "t"]).reset_index(drop=True)
    signe = np.sign(d["w"])
    d["sejour"] = ((d["j"] != d["j"].shift()) | (d["t"] - d["t"].shift() != 1) | (signe != signe.shift())).cumsum()
    lignes = []
    for base, cles in [("ligne-mois", ["k", "j"]), ("sejour", ["sejour"])]:
        g = d.groupby(cles).agg(w=("w", "first"), c=("c", "sum"), c_kit=("c_kit", "sum"), c_repere=("c_repere", "sum"))
        for jambe, sous in [("long", g[g["w"] > 0]), ("short", g[g["w"] < 0])]:
            ligne = {"base": base, "jambe": jambe, "n": len(sous)}
            for suffixe, col in [("brut", "c"), ("contre_kit", "c_kit"), ("contre_repere", "c_repere")]:
                gain = sous[col] > 0
                ligne[f"taux_reussite_{suffixe}"] = float(gain.mean())
                ligne[f"gain_sur_perte_{suffixe}"] = float(sous.loc[gain, col].mean() / -sous.loc[~gain, col].mean())
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def an_t(x: pd.Series) -> tuple[float, float]:
    """Moyenne quotidienne annualisée en points de VL, et son t."""
    s = x.std()
    return 100 * 252 * float(x.mean()), float(x.mean() / s * np.sqrt(len(x))) if s > 0 else np.nan


def resume_repere(jr: pd.DataFrame) -> dict:
    """Par jambe : contre le kit, les quatre composantes, contre le repère (choix + pondération), en points par an et t."""
    out = {}
    for j in JAMBES:
        series = {c: jr[f"{c}_{j}"] for c in COMPOSANTES}
        series["contre_kit"] = sum(series.values())
        series["contre_repere"] = series["choix"] + series["ponderation"]
        for c, x in series.items():
            out[f"{j}_{c}_%/an"], out[f"{j}_{c}_t"] = an_t(x)
    return out


def rang_des_shorts(res: dict, prep_kit: dict, pp: C.ParamsPortefeuille) -> float:
    """Rang moyen, à chaque formation, du signal neutralisé du kit des shorts parmi les vendables hors longs (0 = le plus faible)."""
    dates = prep_kit["dates"]
    navs = navs_formation(res, dates)
    j_de = {int(x): i for i, x in enumerate(prep_kit["permnos"])}
    rangs = []
    for d, g in res["positions"].groupby("date"):
        f = int(np.searchsorted(dates, d))
        ctx = prep_kit["formations"][f]
        s = PF.neutraliser_signal(ctx["signal"], ctx) if pp.neutralite == "facteurs" else ctx["signal"]
        jj, w = g["permno"].map(j_de).to_numpy(), g["poids"].to_numpy()
        E = vendables(ctx, navs[f], pp) & ~np.isnan(s)
        E[jj[w > 0]] = False
        r = np.full(len(s), np.nan)
        r[E] = (rankdata(s[E]) - 1) / max(E.sum() - 1, 1)
        rangs.append(np.nanmean(r[jj[w < 0]]))
    return float(np.mean(rangs))


# --- 5. Effet marginal de STM sur les shorts admissibles (condition de B) -----------------------------------

def ic_cellules(x: np.ndarray, y: np.ndarray, cellule: np.ndarray) -> float:
    """Corrélation des rangs de x et de y, chacun diminué de sa moyenne dans chaque cellule."""
    rx, ry = rankdata(x) / len(x), rankdata(y) / len(y)
    dx = rx - pd.Series(rx).groupby(cellule).transform("mean").to_numpy()
    dy = ry - pd.Series(ry).groupby(cellule).transform("mean").to_numpy()
    if dx.std() == 0 or dy.std() == 0:
        return np.nan
    return float(np.corrcoef(dx, dy)[0, 1])


def ic_partiel(prep: dict, res_retenue: dict, pp: C.ParamsPortefeuille, fin: str) -> pd.DataFrame:
    """Par formation : IC partiel de STM contre le rendement jusqu'à la formation suivante, parmi les vendables, à
    secteur et quintile de signal donnés ; puis restreint aux deux quintiles de signal les plus faibles."""
    R, dates = prep["R"], prep["dates"]
    navs = navs_formation(res_retenue, dates)
    fs = sorted(navs)
    s1 = int(np.searchsorted(dates, pd.Timestamp(fin), side="right")) - 1
    lignes = []
    for i, f in enumerate(fs):
        f_fin = fs[i + 1] if i + 1 < len(fs) else s1
        ctx = prep["formations"][f]
        s = PF.neutraliser_signal(ctx["signal"], ctx) if pp.neutralite == "facteurs" else ctx["signal"]
        V = vendables(ctx, navs[f], pp) & ~np.isnan(s)
        stm = stm_formation(ctx, V)[V]
        rr = np.clip(R[f + 1:f_fin + 1][:, V].astype(np.float64), -ECRETAGE_IC, ECRETAGE_IC)
        fwd = np.prod(1.0 + np.nan_to_num(rr), axis=0) - 1.0
        sv = s[V]
        bornes = np.quantile(sv, np.linspace(0, 1, QUINTILES + 1)[1:-1])
        q = np.searchsorted(bornes, sv, side="right")
        cell = ctx["secteur"][V].astype(np.int64) * QUINTILES + q
        faibles = q <= 1
        lignes.append({"date": dates[f], "n": int(V.sum()), "ic_tous": ic_cellules(stm, fwd, cell),
                       "n_faibles": int(faibles.sum()),
                       "ic_faibles": ic_cellules(stm[faibles], fwd[faibles], cell[faibles])})
    return pd.DataFrame(lignes)


def resume_ic(t: pd.DataFrame, col: str = "ic_tous") -> dict:
    """Moyenne des IC mensuels et t ordinaire."""
    x = t[col].dropna()
    return {"IC": float(x.mean()), "t": float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 1 else np.nan,
            "mois": int(len(x))}


# --- 6. Préparation et mesure des lignes --------------------------------------------------------------------

def annoter(prep: dict, periode: str) -> None:
    """Ajoute à chaque formation le rendement et la rotation du mois t, et la prévision à trois mois (si elle existe)."""
    rot = rotation_mensuelle()
    f3 = CACHE / f"trois_mois_{periode}.parquet"
    p3 = pd.read_parquet(f3) if f3.exists() else None
    dates = prep["dates"]
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    par_eom = dict(tuple(rot.groupby("eom")))
    par_eom3 = dict(tuple(p3.assign(eom=pd.to_datetime(p3["eom"])).groupby("eom"))) if p3 is not None else {}
    vus = set()
    for eom, g in par_eom.items():
        f = int(np.searchsorted(dates, eom, side="right"))
        if f not in prep["formations"]:
            continue
        ctx = prep["formations"][f]
        g = g[g["permno"].isin(j_de)]
        jj = g["permno"].map(j_de).to_numpy()
        for cle, col in [("ret_mois", "ret_mois"), ("rotation", "rotation")]:
            ctx[cle] = np.full(nJ, np.nan)
            ctx[cle][jj] = g[col].to_numpy(dtype=np.float64)
        if p3 is not None:
            ctx["prev3"] = np.full(nJ, np.nan)
            g3 = par_eom3.get(eom)
            if g3 is not None:
                g3 = g3[g3["permno"].isin(j_de)]
                ctx["prev3"][g3["permno"].map(j_de).to_numpy()] = g3["prev3"].to_numpy(dtype=np.float64)
        vus.add(f)
    if vus != set(prep["formations"]):
        raise ValueError(f"{len(set(prep['formations']) - vus)} formations sans rotation du mois")


def preparer(periode: str, signal: str = "kit") -> dict:
    """Préparation d'une période avec le signal du kit, ou celui de B2, annotée pour les variantes."""
    debut, _ = PERIODES[periode]
    if signal == "kit":
        pred = pd.read_parquet(C.SORTIES / ("predictions_validation.parquet" if periode == "validation"
                                            else "predictions.parquet"))
    else:
        pred = pd.read_parquet(CACHE / f"b_score_{periode}.parquet")
        pred["eom"] = pd.to_datetime(pred["eom"])
    prep = B.preparer(pred, params_retenue().signal, debut=debut)
    annoter(prep, periode)
    return prep


def params_ligne(nom: str) -> C.ParamsPortefeuille:
    """La retenue, au tampon de la ligne s'il change."""
    pp = params_retenue()
    return replace(pp, tampon=LIGNES[nom]["tampon"]) if "tampon" in LIGNES[nom] else pp


def prep_ligne(nom: str, prep: dict) -> dict:
    """Préparation de la ligne : celle de la période, avec la fonction de choix des noms de la variante."""
    choix = LIGNES[nom].get("choix")
    if choix is None:
        return prep
    fn = partial(FONCTIONS[choix[0]], **({"k": choix[1]} if choix[0] == "apparie" else {}))
    return {**prep, "formations": {f: {**ctx, "choix_jambes": fn} for f, ctx in prep["formations"].items()}}


def ecrire_series(res: dict, periode: str, nom: str) -> None:
    """Séries quotidiennes et rééquilibrages d'une ligne, en cache, pour la validation glissante."""
    d = CACHE / "series"
    d.mkdir(parents=True, exist_ok=True)
    res["jour"][["r_net", "r_brut", "rf", "bench", "spx"]].to_parquet(d / f"{periode}_{nom}.parquet")
    rb = res["rebal"][["date", "rotation", "motif"]].copy()
    rb["initiale"] = False
    rb.iloc[0, rb.columns.get_loc("initiale")] = True
    rb.to_parquet(d / f"{periode}_{nom}_rebal.parquet", index=False)


def mesurer(nom: str, prep_v: dict, prep_kit: dict, periode: str) -> tuple[dict, dict]:
    """Une ligne : simulation, résumé (shorts_resultats.resume), repère comparable par jambe, rang des shorts."""
    from .shorts_resultats import resume
    pp = params_ligne(nom)
    fin = PERIODES[periode][1]
    res = B.simuler(prep_v, pp, C.ParamsCouts(), nom=nom, fin=fin)
    ecrire_series(res, periode, nom)
    rep = repere(res, prep_v, pp)
    out = {**resume(res), **resume_repere(rep["jour"]), "rang_moyen_shorts": rang_des_shorts(res, prep_kit, pp),
           "ecart_rang_jambes": G.ecart_rang_signal(res, prep_kit, pp)}
    return out, {"res": res, "repere": rep}


def ajouter(chemin, ligne: dict) -> pd.DataFrame:
    """Ajoute une ligne au CSV (écriture atomique) et renvoie la table."""
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame()
    t = pd.concat([t, pd.DataFrame([ligne])], ignore_index=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(chemin)
    return t


def lancer(periode: str) -> pd.DataFrame:
    """Toutes les lignes d'une période ; chaque ligne est écrite dès qu'elle finit, une reprise saute le fait."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    chemin = SORTIE / f"{periode}.csv"
    faits = set(pd.read_csv(chemin)["ligne"]) if chemin.exists() else set()
    preps = {}
    for nom, d in LIGNES.items():
        if nom in faits:
            continue
        signal = d.get("signal", "kit")
        for sig in {"kit", signal}:
            if sig not in preps:
                preps[sig] = preparer(periode, sig)
        t0 = time.time()
        info = {"periode": periode, "ligne": nom, "statut": d["statut"], "tampon": params_ligne(nom).tampon}
        try:
            mes, _ = mesurer(nom, prep_ligne(nom, preps[signal]), preps["kit"], periode)
            info.update(mes, note="")
        except K.Violation as e:
            info["note"] = f"refusé par les contrôles : {e}"
        info["secondes"] = round(time.time() - t0)
        ajouter(chemin, info)
        trace(f"{periode} {nom} : IR net {info.get('IR_net', np.nan):.3f}, bêtas {info.get('beta_quotidien', np.nan):.2f} "
              f"et {info.get('beta_mensuel', np.nan):.2f}, rotation {info.get('rotation_9.3_%/an', np.nan):.0f} %, "
              f"shorts contre repère {info.get('short_contre_repere_%/an', np.nan):.2f} {info['note']}")
    f_ic = SORTIE / f"ic_partiel_{periode}.csv"
    if not f_ic.exists():
        prep = preps.get("kit") or preparer(periode)
        pp = params_retenue()
        res = B.simuler(prep, pp, C.ParamsCouts(), nom="retenue", fin=PERIODES[periode][1])
        ic_partiel(prep, res, pp, PERIODES[periode][1]).to_csv(f_ic, index=False, float_format="%.6f")
    return pd.read_csv(chemin)


# --- 7. Règle de choix (JOURNAL.md, 24/10) ------------------------------------------------------------------

def choisir(v: pd.DataFrame, ic: dict, borne_beta: float = BORNE_BETA, marge_ir: float = MARGE_IR) -> dict:
    """Candidats aux bêtas dans ±borne, rotation 9.3 sous le seuil, non refusés, condition propre tenue (B : IC partiel
    positif avec t ≥ 2 ; C à tampon < 5 : bat la retenue au même tampon de la marge) ; le meilleur IR net remplace la
    retenue s'il la bat de la marge."""
    t = v.set_index("ligne")
    ref = float(t.loc["retenue", "IR_net"])
    choix = {"ligne": "retenue", "IR_net_retenue": ref, "ic_partiel": ic, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index or pd.isna(t.loc[c, "IR_net"]):
            choix["candidats"][c] = {"passe": False, "note": "absent ou refusé par les contrôles"}
            continue
        r = t.loc[c]
        d = {"IR_net": float(r["IR_net"]), "beta_quotidien": float(r["beta_quotidien"]),
             "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"])}
        d["filtres"] = bool(abs(d["beta_quotidien"]) <= borne_beta and abs(d["beta_mensuel"]) <= borne_beta
                            and d["rotation"] < 100 * C.ROTATION_MAX_ANNUELLE)
        propre = True
        if c in LIGNES_B:
            propre = bool(ic["IC"] > 0 and ic["t"] >= T_MIN_IC)
        meme = LIGNES[c].get("meme_tampon")
        if meme is not None:
            ir_meme = float(t.loc[meme, "IR_net"]) if meme in t.index and pd.notna(t.loc[meme, "IR_net"]) else np.nan
            d["IR_net_meme_tampon"] = ir_meme
            propre = bool(np.isfinite(ir_meme) and d["IR_net"] >= ir_meme + marge_ir)
        d["condition_propre"] = propre
        d["passe"] = d["filtres"] and propre
        choix["candidats"][c] = d
        if d["passe"] and (meilleur is None or d["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_candidat"] = meilleur
    if meilleur is not None and choix["candidats"][meilleur]["IR_net"] >= ref + marge_ir:
        choix["ligne"] = meilleur
    return choix


def validation() -> dict:
    """Validation 2019-2020, IC partiel, puis le choix écrit dans choix.json avant toute simulation de test."""
    v = lancer("validation")
    ic = resume_ic(pd.read_csv(SORTIE / "ic_partiel_validation.csv"))
    choix = choisir(v, ic)
    choix.update(periode_de_choix="validation 2019-01 à 2020-12", regle="JOURNAL.md, jambe courte, 24/10 (commit 974e61a)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    trace(f"choix sur la validation : {choix['ligne']} (meilleur candidat {choix['meilleur_candidat']})")
    return choix


def verifier_choix() -> dict:
    """Recalcule le choix depuis validation.csv et l'IC partiel de validation ; il doit être celui de choix.json."""
    ecrit = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ic = resume_ic(pd.read_csv(SORTIE / "ic_partiel_validation.csv"))
    recalcule = choisir(pd.read_csv(SORTIE / "validation.csv"), ic)
    if recalcule["ligne"] != ecrit["ligne"]:
        raise AssertionError(f"jambe courte : choix recalculé {recalcule['ligne']} contre {ecrit['ligne']}")
    test = SORTIE / "test_horodatage.json"
    if test.exists():
        lu = json.loads(test.read_text(encoding="utf-8"))["debut"]
        if not ecrit["ecrit_le"] < lu:
            raise AssertionError("jambe courte : le test a commencé avant l'écriture du choix")
    return ecrit


def test(relire: bool = False) -> pd.DataFrame:
    """Le test, lu une fois pour toutes les lignes ensemble, après choix.json."""
    if not (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json absent : lancer la validation d'abord")
    t = SORTIE / "test.csv"
    if t.exists() and len(pd.read_csv(t)) == len(LIGNES) and not relire:
        raise SystemExit("test.csv est complet : le test se lit une fois (--relire pour le recalculer)")
    h = SORTIE / "test_horodatage.json"
    if not h.exists():
        h.write_text(json.dumps({"debut": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    return lancer("test")


# --- 8. Diagnostic de la retenue ----------------------------------------------------------------------------

def diagnostic() -> pd.DataFrame:
    """Repère comparable de la retenue sur la validation puis le test ; contrôle de l'identité avec attribution."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    lignes, reus, niveaux = [], [], []
    for periode in PERIODES:
        prep = preparer(periode)
        pp = params_retenue()
        res = B.simuler(prep, pp, C.ParamsCouts(), nom="retenue", fin=PERIODES[periode][1])
        rep = repere(res, prep, pp)
        jr = rep["jour"]
        sel = AT.attribuer(res, prep)["selection"].reindex(jr.index)
        for j in JAMBES:
            total = sum(jr[f"{c}_{j}"] for c in COMPOSANTES)
            ecart = float(np.abs(total - sel[f"selection_{j}"] - sel[f"dimensionnement_{j}"]).max())
            if ecart > 1e-10:
                raise ValueError(f"{periode} {j} : la décomposition ne retombe pas sur attribution ({ecart:.2e})")
        jr.to_csv(SORTIE / f"repere_quotidien_{periode}.csv", date_format="%Y-%m-%d", float_format="%.8g")
        rs = resume_repere(jr)
        for j in JAMBES:
            for c in ("contre_kit", *COMPOSANTES, "contre_repere"):
                lignes.append({"periode": periode, "jambe": j, "composante": c, "%VL/an": rs[f"{j}_{c}_%/an"],
                               "t": rs[f"{j}_{c}_t"]})
        r = reussite(rep["details"])
        r.insert(0, "periode", periode)
        reus.append(r)
        niveaux.append({"periode": periode, **rep["niveaux"]})
        trace(f"diagnostic {periode} : shorts contre kit {rs['short_contre_kit_%/an']:.2f}, contre repère "
              f"{rs['short_contre_repere_%/an']:.2f} (t = {rs['short_contre_repere_t']:.2f}) ; longs contre repère "
              f"{rs['long_contre_repere_%/an']:.2f} (t = {rs['long_contre_repere_t']:.2f})")
    t = pd.DataFrame(lignes)
    t.to_csv(SORTIE / "diagnostic.csv", index=False, float_format="%.4f")
    pd.concat(reus, ignore_index=True).to_csv(SORTIE / "reussite.csv", index=False, float_format="%.4f")
    pd.DataFrame(niveaux).to_csv(SORTIE / "repere_niveaux.csv", index=False, float_format="%.4f")
    return t


# --- 9. Validation glissante (information) ------------------------------------------------------------------

def series(nom: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Séries quotidiennes et rééquilibrages d'une ligne, validation et test bout à bout."""
    d = CACHE / "series"
    jr = pd.concat([pd.read_parquet(d / f"{p}_{nom}.parquet") for p in PERIODES]).sort_index()
    rb = pd.concat([pd.read_parquet(d / f"{p}_{nom}_rebal.parquet") for p in PERIODES], ignore_index=True)
    return jr, rb


def stats_fenetre(jr: pd.DataFrame, rb: pd.DataFrame, debut, fin) -> dict:
    """IR net, bêtas et rotation 9.3 (constructions initiales exclues) sur une fenêtre de dates."""
    j = jr[(jr.index >= pd.Timestamp(debut)) & (jr.index <= pd.Timestamp(fin))]
    s = RP.stats_serie(j["r_net"], j)
    r = rb[(rb["date"] >= pd.Timestamp(debut)) & (rb["date"] <= pd.Timestamp(fin)) & ~rb["initiale"]]
    return {"IR_net": s["ir"], "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
            "rotation_9.3_%/an": 100 * r["rotation"].sum() / (len(j) / 252)}


def glissante() -> pd.DataFrame:
    """Chaque année Y de test choisit, par la règle, sur ses deux années précédentes ; on garde son année Y."""
    ics = pd.concat([pd.read_csv(SORTIE / f"ic_partiel_{p}.csv", parse_dates=["date"]) for p in PERIODES])
    tables = {nom: series(nom) for nom in LIGNES}
    lignes, morceaux, fenetres_ = [], [], []
    for annee in range(int(C.DEBUT_OOS[:4]), int(C.FIN_OOS[:4]) + 1):
        debut, fin = f"{annee - 2}-01-01", f"{annee - 1}-12-31"
        v = pd.DataFrame([{"ligne": nom, **stats_fenetre(*tables[nom], debut, fin)} for nom in LIGNES])
        fenetres_.append(v.assign(annee=annee, fenetre=f"{annee - 2}-{annee - 1}"))
        ic = resume_ic(ics[(ics["date"] >= debut) & (ics["date"] <= fin)])
        ch = choisir(v, ic)
        choisie = ch["ligne"]
        a, b = f"{annee}-01-01", min(f"{annee}-12-31", C.FIN_OOS)
        jr = tables[choisie][0]
        morceau = jr[(jr.index >= a) & (jr.index <= b)]
        morceaux.append(morceau)
        ret = tables["retenue"][0]
        ret = ret[(ret.index >= a) & (ret.index <= b)]
        lignes.append({"annee": annee, "fenetre": f"{annee - 2}-{annee - 1}", "ligne_choisie": choisie,
                       "meilleur_candidat": ch["meilleur_candidat"], "IR_net_fenetre_choisie": float(
                           v.set_index("ligne").loc[choisie, "IR_net"]),
                       "IC_partiel_fenetre": ic["IC"], "IC_partiel_t": ic["t"],
                       "IR_net_annee_choisie": RP.stats_serie(morceau["r_net"], morceau)["ir"],
                       "IR_net_annee_retenue": RP.stats_serie(ret["r_net"], ret)["ir"]})
    t = pd.DataFrame(lignes)
    g = pd.concat(morceaux).sort_index()
    ret = tables["retenue"][0]
    ret = ret[ret.index >= C.DEBUT_OOS]
    choix_val = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))["ligne"]
    fixe = tables[choix_val][0]
    fixe = fixe[fixe.index >= C.DEBUT_OOS]
    resume_g = {}
    for nom, x in [("glissante", g), ("retenue", ret), (f"choix_validation_{choix_val}", fixe)]:
        s = RP.stats_serie(x["r_net"], x)
        resume_g[nom] = {"IR_net": s["ir"], "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
                         "vol_%": 100 * s["vol"]}
    t.to_csv(SORTIE / "glissante.csv", index=False, float_format="%.4f")
    pd.concat(fenetres_, ignore_index=True).to_csv(SORTIE / "glissante_fenetres.csv", index=False, float_format="%.4f")
    (SORTIE / "glissante.json").write_text(json.dumps(resume_g, ensure_ascii=False, indent=1), encoding="utf-8")
    trace(f"glissante : {resume_g}")
    return t


# --- 10. Graphique et tableau du diagnostic, pour le deck ------------------------------------------------------

LIBELLES = {"contre_kit": "Total vs all-stock universe", "univers": "Universe: shortable & liquid vs all stocks",
            "secteur_taille": "Sector x size tilt", "choix": "Stock selection within its cell",
            "ponderation": "Sizing: actual vs equal weights", "contre_repere": "= vs comparable benchmark"}
TITRES_PERIODE = {"validation": "Validation 2019-2020", "test": "Test 01/2021-08/2026"}


def tableau_diagnostic() -> str:
    """Tableau du deck : composantes par jambe et période, puis taux de réussite contre le repère (markdown, anglais)."""
    d = pd.read_csv(SORTIE / "diagnostic.csv").set_index(["periode", "jambe", "composante"])
    r = pd.read_csv(SORTIE / "reussite.csv").set_index(["periode", "base", "jambe"])
    cols = [(p, j) for p in PERIODES for j in JAMBES]
    tete = "| % of NAV per year, before costs (t) | " + " | ".join(
        f"{TITRES_PERIODE[p]}, {'longs' if j == 'long' else 'shorts'}" for p, j in cols) + " |"
    lignes = [tete, "|---" * (len(cols) + 1) + "|"]
    for c in ("contre_kit", *COMPOSANTES, "contre_repere"):
        vals = [f"{d.loc[(p, j, c), '%VL/an']:+.1f} ({d.loc[(p, j, c), 't']:.1f})" for p, j in cols]
        lignes.append(f"| {LIBELLES[c]} | " + " | ".join(vals) + " |")
    for base, nom in [("ligne-mois", "position-month"), ("sejour", "holding period")]:
        for mesure, lib in [("taux_reussite", "hit rate"), ("gain_sur_perte", "avg gain / avg loss")]:
            vals = [f"{r.loc[(p, base, j), f'{mesure}_contre_repere']:.0%}" if mesure == "taux_reussite"
                    else f"{r.loc[(p, base, j), f'{mesure}_contre_repere']:.2f}" for p, j in cols]
            lignes.append(f"| vs benchmark, {lib} per {nom} | " + " | ".join(vals) + " |")
    note = ("Comparable benchmark: for each position, the equal-weighted return of the other shortable, liquid stocks "
            "(at least US$500m at formation, pass the fund's capacity filter) in the same GICS sector and the same size "
            "quintile, carried at the position's own weight. Rows 2 to 5 add up to row 1; row 6 is selection + "
            "sizing. Retained portfolio (sorties/retenue.json); source: sorties/jambe_short/.")
    texte = "\n".join(lignes) + "\n\n" + note + "\n"
    (SORTIE / "diagnostic.md").write_text(texte, encoding="utf-8")
    return texte


def graphique() -> None:
    """Petits multiples jambe x période : barres signées des composantes, structure de marché contre décisions du livre."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fond, encre, encre_2, grille = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e3"
    couleur = {"contre_kit": encre, "univers": "#eb6834", "secteur_taille": "#eb6834",
               "choix": "#2a78d6", "ponderation": "#2a78d6"}          # palette validée (validate_palette.js)
    d = pd.read_csv(SORTIE / "diagnostic.csv").set_index(["periode", "jambe", "composante"])
    ordre = ["contre_kit", *COMPOSANTES]
    tous = [d.loc[(p, j, c), "%VL/an"] for p in PERIODES for j in JAMBES for c in ordre]
    lim = max(abs(min(tous)), abs(max(tous))) * 1.45
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex=True, facecolor=fond)
    for i, j in enumerate(JAMBES):
        for k, p in enumerate(PERIODES):
            ax = axes[i, k]
            y = np.arange(len(ordre))[::-1]
            for yy, c in zip(y, ordre):
                v, tt = d.loc[(p, j, c), "%VL/an"], d.loc[(p, j, c), "t"]
                ax.barh(yy, v, height=0.62, color=couleur[c], zorder=3)
                ax.annotate(f"{v:+.1f}  (t {tt:.1f})", (v, yy), xytext=(5 if v >= 0 else -5, 0),
                            textcoords="offset points", ha="left" if v >= 0 else "right", va="center",
                            fontsize=8.5, color=encre_2)
            ax.axvline(0, color="#9a9994", lw=0.9, zorder=2)
            ax.axhline(y[0] - 0.5, color=grille, lw=0.9)
            ax.set_yticks(y)
            ax.set_yticklabels([LIBELLES[c] for c in ordre] if k == 0 else [""] * len(ordre), fontsize=9, color=encre)
            ax.set_xlim(-lim, lim)
            ax.set_facecolor(fond)
            ax.grid(axis="x", color=grille, lw=0.6, zorder=0)
            ax.tick_params(colors=encre_2, labelsize=8.5, length=0)
            for cote in ("top", "right", "left"):
                ax.spines[cote].set_visible(False)
            ax.spines["bottom"].set_color("#c9c8c2")
            sel = d.loc[(p, j, "contre_repere")]
            ax.set_title(f"{'Long' if j == 'long' else 'Short'} leg, {TITRES_PERIODE[p]}", fontsize=10, color=encre,
                         loc="left", pad=16, fontweight="bold")
            ax.text(0, 1.015, f"vs comparable benchmark (selection + sizing): {sel['%VL/an']:+.1f} (t {sel['t']:.1f})",
                    transform=ax.transAxes, fontsize=9, color=encre_2, va="bottom")
            if i == 1:
                ax.set_xlabel("% of NAV per year, before costs", color=encre_2, fontsize=9)
    legende = [Line2D([], [], color=encre, lw=7, label="Total vs all-stock universe (attribution of section 11)"),
               Line2D([], [], color="#eb6834", lw=7, label="Market structure: size of the universe, sector x size tilt"),
               Line2D([], [], color="#2a78d6", lw=7, label="Portfolio decisions: stock selection and sizing")]
    fig.legend(handles=legende, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=encre)
    fig.suptitle("Long and short legs against a comparable benchmark: same GICS sector, same size quintile, "
                 "shortable and liquid, weighted like the book", fontsize=11, color=encre, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(SORTIE / "diagnostic.png", dpi=160, facecolor=fond)
    plt.close(fig)
    tableau_diagnostic()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["previsions", "diagnostic", "validation", "test", "glissante", "graphique"])
    ap.add_argument("--relire", action="store_true", help="recalculer un test déjà lu")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.action == "graphique":
        graphique()
    else:
        {"previsions": previsions, "diagnostic": diagnostic, "validation": validation, "test": lambda: test(a.relire),
         "glissante": glissante}[a.action]()
