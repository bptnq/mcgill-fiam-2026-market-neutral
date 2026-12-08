"""« Lazy prices » dans la construction F03 (règle du 24/10, 16:00, dans JOURNAL.md, commit a705b82).

    PYTHONPATH=src uv run python -m kit.lazy_prices similarites   # similarités 10-K / 10-K précédent (textes du cache)
    PYTHONPATH=src uv run python -m kit.lazy_prices variables     # variables du mois, couverture
    PYTHONPATH=src uv run python -m kit.lazy_prices predire       # Ridge f-031 sur 2017-2020, contrôle (i)
    PYTHONPATH=src uv run python -m kit.lazy_prices ic            # IC 2017-2020 des variables et des signaux
    PYTHONPATH=src uv run python -m kit.lazy_prices valider       # contrôle (iii), 2017-2018, 2019-2020, choix.json
    PYTHONPATH=src uv run python -m kit.lazy_prices test          # refuse sans choix.json committé ; une seule lecture

Similarités (Cohen, Malloy et Nguyen 2020) entre le 10-K d'un CIK et son 10-K précédent (déposé de 250 à 500 jours
avant) : cosinus et Jaccard sur le document entier, cosinus sur les sections 1A et 7. Un 10-K sert à la formation f
s'il est déposé avant la date de f et moins de 366 jours avant ; seules les lignes d'au moins 2 Md$ à la fin du mois
ont une valeur. Les étapes `similarites` à `valider` ne lisent aucune cible ni aucun rendement postérieur à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import edgar as ED
from . import lazy_textes as LT
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import reaction_resultats as RR
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "lazy_prices"
CACHE = C.CACHE / "lazy_prices"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = VR.PERIODES
VALIDATION = VR.VALIDATION
ECART_PRECEDENT = (250, 500)                 # jours entre le 10-K et le 10-K précédent comparé
AGE_MAX = 366                                # jours entre le dépôt et la date de la formation (strictement moins)
SEUIL_ME = LT.SEUIL_ME                       # M$ à la fin du mois t
MOTS_SECTION = 200
POIDS = 0.25
GROUPE_DEPARTAGE = 2
T_MIN = 1.5
MARGE_IR = 0.10
VARIABLES = ("sim_cos", "sim_jac", "sim_rf", "sim_mda")
SCORE = "sim_cos"
REGLE = "JOURNAL.md, Lazy prices, 24/10 16:00 (commit a705b82 à 15:55:04), règles de 14:35, 14:38, 15:32 et 15:37"
LIGNES = {REFERENCE: "kit", "f-031_lazy_ridge": "ridge", "f-032_lazy_departage": "departage",
          "f-033_lazy_rang25": "rang25"}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]
LIGNE_RIDGE = "f-031_lazy_ridge"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Mots, sections, similarités ------------------------------------------------------------------------------------

def mots_vides() -> frozenset:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


RE_MOT = re.compile(r"[a-z]{2,}")
RE_DEBUT = {"rf": re.compile(r"^\s*item\s*1a\b", re.I | re.M), "mda": re.compile(r"^\s*item\s*7(?![0-9a-z])", re.I | re.M)}
RE_FIN = {"rf": re.compile(r"^\s*item\s*(1b|2)(?![0-9a-z])", re.I | re.M),
          "mda": re.compile(r"^\s*item\s*(7a|8)(?![0-9a-z])", re.I | re.M)}


def compter(texte: str, vides: frozenset) -> Counter:
    """Fréquence des mots (minuscules, au moins deux lettres, mots vides retirés)."""
    return Counter(w for w in RE_MOT.findall(texte.lower()) if w not in vides)


def section(texte: str, quoi: str) -> str:
    """La plus longue des paires (titre de début, premier titre de fin qui suit) ; '' sans paire."""
    fins = [m.start() for m in RE_FIN[quoi].finditer(texte)]
    meilleur = ""
    for d in RE_DEBUT[quoi].finditer(texte):
        apres = [f for f in fins if f > d.end()]
        if apres:
            s = texte[d.start():apres[0]]
            if len(s) > len(meilleur):
                meilleur = s
    return meilleur


def cosinus(a: Counter, b: Counter) -> float:
    if not a or not b:
        return np.nan
    petit, grand = (a, b) if len(a) < len(b) else (b, a)
    num = sum(v * grand.get(k, 0) for k, v in petit.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(num / (na * nb))


def jaccard(a: Counter, b: Counter) -> float:
    if not a or not b:
        return np.nan
    sa, sb = set(a), set(b)
    return float(len(sa & sb) / len(sa | sb))


def profil(texte: str, vides: frozenset) -> dict:
    """Comptes du document entier et des deux sections (une section de moins de 200 mots est vide)."""
    out = {"doc": compter(texte, vides)}
    for q in ("rf", "mda"):
        c = compter(section(texte, q), vides)
        out[q] = c if sum(c.values()) >= MOTS_SECTION else Counter()
    return out


def similarites_cik(cik: int, docs: list[tuple[str, str]]) -> list[dict]:
    """Pour chaque 10-K du CIK (accession, date de dépôt), similarités avec le 10-K précédent dans la fenêtre."""
    vides = mots_vides()
    docs = sorted(docs, key=lambda x: (x[1], x[0]))
    profils, out = {}, []
    for k, (acc, d) in enumerate(docs):
        t = LT.lire_texte(cik, acc)
        if t is None:
            continue
        profils[acc] = profil(t, vides)
        p = profils[acc]
        ligne = {"cik": cik, "accession": acc, "date_depot": d, "mots": sum(p["doc"].values()),
                 "mots_rf": sum(p["rf"].values()), "mots_mda": sum(p["mda"].values()), "precedent": None}
        dd = np.datetime64(d)
        prec = [(a2, d2) for a2, d2 in docs[:k] if a2 in profils
                and ECART_PRECEDENT[0] <= (dd - np.datetime64(d2)) / np.timedelta64(1, "D") <= ECART_PRECEDENT[1]]
        if prec:
            a2, d2 = prec[-1]
            q = profils[a2]
            ligne.update(precedent=a2, date_precedent=d2, sim_cos=cosinus(p["doc"], q["doc"]),
                         sim_jac=jaccard(p["doc"], q["doc"]), sim_rf=cosinus(p["rf"], q["rf"]),
                         sim_mda=cosinus(p["mda"], q["mda"]))
        out.append(ligne)
        for a_old in [a for a in profils if (dd - np.datetime64(dict(docs)[a])) / np.timedelta64(1, "D")
                      > ECART_PRECEDENT[1]]:
            del profils[a_old]                     # plus jamais comparé : libère la mémoire
    return out


def _lot(args):
    return [r for cik, docs in args for r in similarites_cik(cik, docs)]


def construire_similarites(force: bool = False, ouvriers: int = 8) -> pd.DataFrame:
    """Table des 10-K lus et de leurs similarités (cache hors git)."""
    f = CACHE / "similarites.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    t = LT.liste_documents()
    t = t[t["form"] == "10-K"]
    groupes = [(int(c), list(zip(g["accession"], g["date_depot"].dt.strftime("%Y-%m-%d"))))
               for c, g in t.groupby("cik")]
    lots = [groupes[i::ouvriers * 4] for i in range(ouvriers * 4)]
    t0, lignes = time.time(), []
    with ProcessPoolExecutor(max_workers=ouvriers, mp_context=get_context("spawn")) as ex:
        for r in ex.map(_lot, lots):
            lignes.extend(r)
    s = pd.DataFrame(lignes)
    for c in VARIABLES + ("date_precedent",):
        if c not in s:
            s[c] = np.nan
    s["date_depot"] = pd.to_datetime(s["date_depot"])
    s["date_precedent"] = pd.to_datetime(s["date_precedent"])
    s = s.sort_values(["cik", "date_depot"]).reset_index(drop=True)
    VR.ecrire_parquet(s, f)
    trace(f"{len(s)} 10-K lus sur {len(t)} listés, {s['sim_cos'].notna().sum()} comparés ({time.time() - t0:.0f} s)")
    return s


# --- 2. Variables du mois ----------------------------------------------------------------------------------------------

def dates_formation(eom: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Date de la séance f (première après eom) ; au-delà des séances connues, le lendemain de eom."""
    f = np.searchsorted(dates.values, eom.astype("datetime64[ns]"), side="right")
    out = (eom.astype("datetime64[ns]") + np.timedelta64(1, "D")).astype("datetime64[ns]")
    ok = f < len(dates)
    out[ok] = dates.values[f[ok]]
    return out


def variables_mensuelles(cles: pd.DataFrame, dates: pd.DatetimeIndex, sim: pd.DataFrame, lien: pd.DataFrame,
                         me: np.ndarray) -> pd.DataFrame:
    """Variables du mois t pour chaque ligne (permno, eom) de `cles`, dans son ordre.

    Dernier 10-K du CIK de la ligne (lien du mois t) déposé strictement avant la date de f et moins de 366 jours
    avant ; valeur seulement si `me` à la fin du mois t vaut au moins 2 Md$.
    """
    base = cles[["permno", "eom"]].copy().reset_index(drop=True)
    base["eom"] = pd.to_datetime(base["eom"])
    base["_n"] = np.arange(len(base))
    base["me"] = me
    li = lien[["permno", "eom", "cik"]].dropna().drop_duplicates(["permno", "eom"]).copy()
    li["eom"] = pd.to_datetime(li["eom"])
    li["cik"] = li["cik"].astype(np.int64)
    base = base.merge(li, on=["permno", "eom"], how="left", validate="one_to_one")
    base["date_f"] = dates_formation(base["eom"].values, dates)
    avec = base[base["cik"].notna() & (base["me"] >= SEUIL_ME)].copy()
    avec["cik"] = avec["cik"].astype(np.int64)
    s = sim[["cik", "accession", "date_depot", "precedent"] + list(VARIABLES)].copy()
    s["cik"] = s["cik"].astype(np.int64)
    s["date_depot"] = pd.to_datetime(s["date_depot"]).astype("datetime64[ns]")
    avec["date_f"] = avec["date_f"].astype("datetime64[ns]")
    m = pd.merge_asof(avec.sort_values("date_f"), s.sort_values("date_depot"), left_on="date_f",
                      right_on="date_depot", by="cik", direction="backward", allow_exact_matches=False)
    age = (m["date_f"] - m["date_depot"]).dt.days
    m["age"] = age
    garde = age < AGE_MAX
    for c in VARIABLES:
        m[c] = np.where(garde, m[c].to_numpy(np.float64), np.nan)
    m.loc[~garde, ["accession", "precedent"]] = None
    m.loc[~garde, "date_depot"] = pd.NaT
    out = base[["_n", "permno", "eom", "me", "cik", "date_f"]].merge(
        m[["_n", "accession", "date_depot", "precedent", "age"] + list(VARIABLES)], on="_n", how="left")
    out = out.sort_values("_n").drop(columns="_n").reset_index(drop=True)
    for c in VARIABLES:
        out[f"{c}_rc"] = np.nan
    for idx in out.groupby("eom").indices.values():
        for c in VARIABLES:
            out.loc[out.index[idx], f"{c}_rc"] = RR.rang_centre(out[c].to_numpy(np.float64)[idx])
    return out


def entrees_marche():
    dates, permnos, _, _ = D.matrice_quotidienne()
    return dates, permnos


def construire_variables(force: bool = False) -> pd.DataFrame:
    f_v = CACHE / "variables.parquet"
    if f_v.exists() and not force:
        return pd.read_parquet(f_v)
    dates, _ = entrees_marche()
    cles, _, _ = M.rangs_mensuels()
    me = VR.colonnes_panel(["me"])["me"].to_numpy(np.float64)
    v = variables_mensuelles(cles[["permno", "eom"]], dates, construire_similarites(), ED.lien(), me)
    VR.ecrire_parquet(v, f_v)
    trace(f"variables : {v['sim_cos'].notna().mean():.3f} des lignes du panel avec `sim_cos`")
    return v


def controle_point_dans_le_temps(eom: str = "2019-06-30") -> dict:
    """Contrôle (iii) : chaque 10-K lu est déposé avant f ; un mois recalculé sans les 10-K déposés à f ou après
    redonne les mêmes valeurs, et les similarités d'un échantillon se recalculent depuis les textes."""
    v = pd.read_parquet(CACHE / "variables.parquet")
    sim = pd.read_parquet(CACHE / "similarites.parquet")
    ok = v["sim_cos"].notna() | v["sim_jac"].notna()
    assert (pd.to_datetime(v.loc[ok, "date_depot"]) < pd.to_datetime(v.loc[ok, "date_f"])).all(), \
        "un 10-K lu à la date de f ou après"
    assert (pd.to_datetime(v.loc[ok, "date_f"]) - pd.to_datetime(v.loc[ok, "date_depot"])).dt.days.max() < AGE_MAX
    assert (v.loc[ok, "me"] >= SEUIL_ME).all(), "une valeur sur une ligne de moins de 2 Md$"
    sp = sim[sim["precedent"].notna()]
    assert (sp["date_precedent"] < sp["date_depot"]).all(), "un 10-K comparé à un 10-K postérieur"
    dates, _ = entrees_marche()
    eom = pd.Timestamp(eom)
    lignes = v[pd.to_datetime(v["eom"]) == eom].reset_index(drop=True)
    date_f = pd.Timestamp(lignes["date_f"].iloc[0])
    avant = sim[sim["date_depot"] < date_f]
    me = lignes["me"].to_numpy(np.float64)
    v2 = variables_mensuelles(lignes[["permno", "eom"]], dates, avant, ED.lien(), me)
    ecarts = {c: float(np.nanmax(np.abs(lignes[c].to_numpy() - v2[c].to_numpy()), initial=0.0)) for c in VARIABLES}
    trous = {c: bool((lignes[c].isna().to_numpy() == v2[c].isna().to_numpy()).all()) for c in VARIABLES}
    # recalcul depuis les textes, sur un échantillon fixe de 10-K de ce mois
    ech = lignes[lignes["sim_cos"].notna()].sort_values("accession").head(20)
    vides, ecart_txt = mots_vides(), 0.0
    for r in ech.itertuples(index=False):
        p = profil(LT.lire_texte(r.cik, r.accession), vides)
        q = profil(LT.lire_texte(r.cik, r.precedent), vides)
        ecart_txt = max(ecart_txt, abs(cosinus(p["doc"], q["doc"]) - r.sim_cos), abs(jaccard(p["doc"], q["doc"]) - r.sim_jac))
    if max(ecarts.values()) > 1e-9 or not all(trous.values()) or ecart_txt > 1e-9:
        raise SystemExit(f"contrôle (iii) échoué au {eom:%Y-%m} : écarts {ecarts}, trous {trous}, textes {ecart_txt}")
    return {"mois": f"{eom:%Y-%m}", "ecart_max": ecarts, "lignes": int(len(lignes)), "dix_k_avant": int(len(avant)),
            "dix_k_tous": int(len(sim)), "echantillon_textes": int(len(ech)), "ecart_textes": ecart_txt}


def resume_variables(v: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    """Couverture et distribution par année (lignes du panel), sans rendement futur."""
    t = v.assign(annee=pd.to_datetime(v["eom"]).dt.year)
    out = []
    for a, g in t.groupby("annee"):
        gros = g[g["me"] >= SEUIL_ME]
        d = {"annee": a, "lignes": len(g), "lignes_2Md": len(gros)}
        for c in VARIABLES:
            d[f"part_2Md_{c}"] = float(gros[c].notna().mean()) if len(gros) else np.nan
            d[f"mediane_{c}"] = float(g[c].median())
        d["age_moyen_j"] = float(g.loc[g["sim_cos"].notna(), "age"].mean())
        out.append(d)
    return pd.DataFrame(out)


# --- 3. Ridge f-031 : 147 rangs du kit + 4 rangs de similarité ---------------------------------------------------------

def rangs_variables(cles: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
    if not (v["permno"].to_numpy() == cles["permno"].to_numpy()).all():
        raise ValueError("variables et rangs_cles ne sont pas dans le même ordre")
    V = v[list(VARIABLES)].to_numpy(dtype=np.float64)
    out = np.empty(V.shape, dtype=np.float32)
    for idx in pd.Series(np.arange(len(V))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(V[idx]).astype(np.float32)
    return out


class ContexteRidge(RR.ContexteRidge):
    """Comme pour l'EAR, avec les quatre similarités à la place des trois variables EAR."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        self.y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        v = pd.read_parquet(CACHE / "variables.parquet")
        self.Z = np.hstack([X, rangs_variables(cles, v)])
        t0 = time.time()
        self.S = VR.Sommes(self.Z, self.y, np.ones(len(self.y)), self.mois_cible)
        trace(f"sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")


def chemin_pred(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit(periode: str) -> pd.DataFrame:
    f = chemin_pred(periode, REFERENCE)
    if not f.exists():
        VR.ecrire_parquet(VR.kit_reference(periode), f)
    return pd.read_parquet(f)


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-031 et contrôle (i) : la référence par les sommes retombe sur le kit."""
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
            raise SystemExit("contrôle (i) : pénalité de 2021 non retrouvée")
    else:
        ecarts = {a: (j_ref[str(a)]["alpha"], alphas[a]) for a in C.ANNEES_TEST
                  if abs(j_ref[str(a)]["alpha"] / alphas[a] - 1) > 1e-6}
        if ecarts:
            raise SystemExit(f"contrôle (i) : pénalités du kit non retrouvées {ecarts}")
    trace(f"contrôle (i) {etape} : {controle}")
    preds, jl = ctx.predire(True, etape)
    for p, t in preds.items():
        VR.ecrire_parquet(t, chemin_pred(p, LIGNE_RIDGE))
    journal = {"reference": {**j_ref, "controle_i": controle}, LIGNE_RIDGE: jl}
    SORTIE.mkdir(parents=True, exist_ok=True)
    VR.ecrire_json(f_j, journal)
    return journal


# --- 4. Signaux des lignes --------------------------------------------------------------------------------------------

def variables_cache() -> pd.DataFrame:
    v = pd.read_parquet(CACHE / "variables.parquet")
    v["eom"] = pd.to_datetime(v["eom"])
    return v


def combiner(pred: pd.DataFrame, v: pd.DataFrame, poids: float = POIDS) -> pd.DataFrame:
    """f-033 : (1 - poids) x rang centré de la prévision + poids x rang centré de `sim_cos` ; sans valeur, 0."""
    t = pred[["permno", "eom", "ridge"]].merge(v[["permno", "eom", SCORE]], on=["permno", "eom"], how="left",
                                               validate="one_to_one")
    s = np.full(len(t), np.nan)
    for idx in t.groupby("eom").indices.values():
        p = t["ridge"].to_numpy(np.float64)[idx]
        e = t[SCORE].to_numpy(np.float64)[idx]
        e = np.where(np.isnan(p), np.nan, e)
        re_ = np.nan_to_num(RR.rang_centre(e), nan=0.0)
        s[idx] = (1 - poids) * RR.rang_centre(p) + poids * re_
    t["ridge"] = s
    return t[["permno", "eom", "ridge"]]


def signal(periode: str, ligne: str) -> pd.DataFrame:
    mode = LIGNES[ligne]
    if mode == "ridge":
        return pd.read_parquet(chemin_pred(periode, LIGNE_RIDGE))[["permno", "eom", "ridge"]]
    p = kit(periode)[["permno", "eom", "ridge"]]
    if mode == "rang25":
        return combiner(p, variables_cache())
    return p


def choisir_departage(s, elig_long, elig_short, w_actuel, ctx, pp):
    """f-032 : longs de F03 ; parmi les 2 x n plus faibles signaux vendables hors longs, `sim_cos` départage."""
    from . import jambe_short as JS
    longs = JS.longs_retenue(s, elig_long, elig_short, w_actuel, pp)
    s2 = JS.departager(s, elig_short, ctx["sim"], GROUPE_DEPARTAGE * pp.n_short)
    shorts = PF.choisir_jambe(s2, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


def avec_departage(prep: dict) -> dict:
    """Rang centré de `sim_cos` dans le mois (0, le milieu, sans valeur) passé au départage."""
    sim = RR.vecteurs_formation(prep, variables_cache(), f"{SCORE}_rc")
    nJ = len(prep["permnos"])
    forms = {f: {**ctx, "sim": np.nan_to_num(sim.get(f, np.full(nJ, np.nan)), nan=0.0),
                 "choix_jambes": choisir_departage} for f, ctx in prep["formations"].items()}
    return {**prep, "formations": forms}


# --- 5. IC ------------------------------------------------------------------------------------------------------------

def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels : similarités (lignes qui l'ont, tradables, neutralisées) et signaux des lignes (comme à 15:37)."""
    ref = kit(periode)
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = O.params_f03()
    v = variables_cache()
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    sig = {n: signal(periode, n) for n in LIGNES if LIGNES[n] != "departage"}
    univ = {n: VR.ic_mensuel(t.merge(ref[["permno", "eom", "ret_exc_lead1m", "mois_cible"]], on=["permno", "eom"]))
            for n, t in sig.items()}
    lignes = []
    for eom, g in ref.groupby("eom"):
        f = int(np.searchsorted(dates.values, np.datetime64(eom, "ns"), side="right"))
        if f not in prep["formations"]:
            continue
        c = prep["formations"][f]
        g = g[g["permno"].isin(j_de)]
        r = np.full(nJ, np.nan)
        r[g["permno"].map(j_de).to_numpy()] = g["ret_exc_lead1m"].to_numpy()
        mt = VR.masque_tradable(c, pp) & ~np.isnan(r)
        mc = pd.Timestamp(eom) + pd.offsets.MonthEnd(1)
        ve = v[v["eom"] == eom]
        ve = ve[ve["permno"].isin(j_de)]
        jv = ve["permno"].map(j_de).to_numpy()
        tout = g.merge(ve[["permno"] + list(VARIABLES)], on="permno", how="left")
        for col in VARIABLES:
            x = np.full(nJ, np.nan)
            x[jv] = ve[col].to_numpy(np.float64)
            m = mt & ~np.isnan(x)
            xn = PF.neutraliser_signal(x, c, styles=True) if m.sum() > 10 else x
            tu = tout.dropna(subset=[col, "ret_exc_lead1m"])
            lignes.append({"periode": periode, "quoi": col, "mois_cible": mc,
                           "univers": RR.correlation_rang(tu[col].to_numpy(), tu["ret_exc_lead1m"].to_numpy()),
                           "tradables": RR.correlation_rang(x[m], r[m]),
                           "neutralise": RR.correlation_rang(xn[m], r[m]),
                           "n_tradables": int(m.sum()), "couverture_tradables": float(m.sum() / max(mt.sum(), 1))})
        for n, t in sig.items():
            tt = t[t["eom"] == eom]
            tt = tt[tt["permno"].isin(j_de)]
            s = np.full(nJ, np.nan)
            s[tt["permno"].map(j_de).to_numpy()] = tt["ridge"].to_numpy()
            m = mt & ~np.isnan(s)
            sn = PF.neutraliser_signal(s, c, styles=True)
            lignes.append({"periode": periode, "quoi": n, "mois_cible": mc, "univers": univ[n].get(mc, np.nan),
                           "tradables": RR.correlation_rang(s[m], r[m]),
                           "neutralise": RR.correlation_rang(sn[m], r[m]),
                           "n_tradables": int(m.sum()), "couverture_tradables": 1.0})
    return pd.DataFrame(lignes)


def resumer_ic(t: pd.DataFrame, groupes: dict) -> pd.DataFrame:
    out = []
    for nom, pers in groupes.items():
        for quoi in list(VARIABLES) + [n for n in LIGNES if LIGNES[n] != "departage"]:
            g = t[(t["quoi"] == quoi) & t["periode"].isin(pers)]
            d = {"periode": nom, "quoi": quoi, "tradables_moyens": float(g["n_tradables"].mean()),
                 "couverture_tradables": float(g["couverture_tradables"].mean()), "mois": int(len(g))}
            for col in ("univers", "tradables", "neutralise"):
                r = VR.resume_ic(g[col])
                d[f"ic_{col}"], d[f"t_{col}"] = r["ic"], r["t"]
            out.append(d)
    return pd.DataFrame(out)


def ic(etape: str = "validation") -> pd.DataFrame:
    periodes = VALIDATION if etape == "validation" else ("test",)
    t = pd.concat([ic_periode(p) for p in periodes], ignore_index=True)
    groupes = ({"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)} if etape == "validation"
               else {"test": ["test"]})
    res = resumer_ic(t, groupes)
    nom = "ic_validation" if etape == "validation" else "ic_test"
    SORTIE.mkdir(parents=True, exist_ok=True)
    O.ecrire_atomique(t, SORTIE / f"{nom}_mensuel.csv")
    O.ecrire_atomique(res, SORTIE / f"{nom}.csv")
    trace("\n" + res.round(3).to_string(index=False))
    return res


# --- 6. Simulations ---------------------------------------------------------------------------------------------------

def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_ligne(periode: str, ligne: str) -> dict:
    t0 = time.time()
    prep = B.preparer(signal(periode, ligne), "ridge", debut=PERIODES[periode][0])
    if LIGNES[ligne] == "departage":
        prep = avec_departage(prep)
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    try:
        res = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1])
        out.update(VR.mesurer(res), note="")
        VR.ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                          "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 4) -> dict:
    import os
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
                O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


# --- 7. Regroupement, différence mensuelle, choix ---------------------------------------------------------------------

def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    from .validation_2017_2018 import regrouper_series
    out = {"periode": "2017-2020", "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out, None
    res = regrouper_series(*(lire_series(p, ligne) for p in VALIDATION))
    out.update(VR.mesurer(res), note="")
    return out, res


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for k, x in RR.t_difference(jours[n], jours[REFERENCE]).items():
                t.loc[i, k] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 16:00 : filtres de 14:35, marge de 0,10 d'IR net et t >= 1,5 ; le meilleur IR net des éligibles."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        filtres = bool(O.passe_filtres(r)) and not (isinstance(r.get("note"), str) and r.get("note"))
        dc = {"IR_net": float(r.get("IR_net", np.nan)), "beta_quotidien": float(r.get("beta_quotidien", np.nan)),
              "beta_mensuel": float(r.get("beta_mensuel", np.nan)), "rotation": float(r.get("rotation_9.3_%/an", np.nan)),
              "t_diff": float(r.get("t_diff", np.nan)), "diff_mensuelle_%": float(r.get("diff_mensuelle_%", np.nan)),
              "filtres": filtres}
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
    """Contrôle (iii) d'abord, puis 2017-2018 et 2019-2020 simulés, regroupés, t, choix sur 2017-2020."""
    pit = controle_point_dans_le_temps()
    trace(f"contrôle (iii) : {pit}")
    figer_variables_validation()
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
        O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    ecarts = VR.verifier_reprise({"v1718": tables["v1718"], "v1920": tables["v1920"]}, reg)
    trace(f"contrôle (ii) : écarts d'IR net de F03 {ecarts}")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), controle_ii_ecarts_IR_net=ecarts,
                 controle_iii=pit, test_2021_2026="ni prévu ni simulé avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    VR.ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; 10-K lus à temps."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    if (CACHE / "variables.parquet").exists() and (CACHE / "similarites.parquet").exists() and LT.TEXTES.exists():
        ch["controle_iii_recalcule"] = controle_point_dans_le_temps("2018-03-31")
    return ch


def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def figer_variables_validation() -> None:
    """Copie des variables qui ont servi au choix (téléchargement arrêté après les 10-K de début 2021)."""
    v = pd.read_parquet(CACHE / "variables.parquet")
    VR.ecrire_parquet(v, CACHE / "variables_validation.parquet")


def controle_identite_validation(fin: str = "2020-12-31") -> dict:
    """Les variables de 2015-01 à `fin`, recalculées sur le téléchargement complet, sont celles du choix."""
    a = pd.read_parquet(CACHE / "variables_validation.parquet")
    b = pd.read_parquet(CACHE / "variables.parquet")
    ka = pd.to_datetime(a["eom"]) <= pd.Timestamp(fin)
    kb = pd.to_datetime(b["eom"]) <= pd.Timestamp(fin)
    a, b = a[ka].reset_index(drop=True), b[kb].reset_index(drop=True)
    assert len(a) == len(b) and (a["permno"].to_numpy() == b["permno"].to_numpy()).all()
    ecarts = {c: float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()), initial=0.0)) for c in VARIABLES}
    trous = {c: bool((a[c].isna().to_numpy() == b[c].isna().to_numpy()).all()) for c in VARIABLES}
    if max(ecarts.values()) > 1e-12 or not all(trous.values()):
        raise SystemExit(f"variables de la validation changées par le téléchargement complet : {ecarts}, {trous}")
    return {"jusqu_a": fin, "lignes": int(len(a)), "ecart_max": ecarts}


def test() -> pd.DataFrame:
    """Une seule lecture du test pour toutes les lignes : prévisions, IC, simulations, t, année par année."""
    choix_committe()
    identite = controle_identite_validation()
    trace(f"variables de la validation inchangées sur le téléchargement complet : {identite}")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds"), "identite_validation": identite}
        VR.ecrire_json(f_h, h)
    predire("test")
    ic("test")
    tables = lancer([("test", n) for n in LIGNES], ouvriers=len(LIGNES))
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    VR.ecrire_json(f_h, h)
    return tables["test"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["similarites", "variables", "predire", "ic", "valider", "test"])
    e = a.parse_args().etape
    if e == "similarites":
        construire_similarites(force=True)
    elif e == "variables":
        v = construire_variables(force=True)
        SORTIE.mkdir(parents=True, exist_ok=True)
        O.ecrire_atomique(resume_variables(v, construire_similarites()), SORTIE / "couverture_variables.csv")
    elif e == "predire":
        predire("validation")
    elif e == "ic":
        ic("validation")
    elif e == "valider":
        valider()
    else:
        test()
