"""Réaction du marché aux résultats (EAR) dans la construction F03 (règle du 24/10, 15:37, dans JOURNAL.md, commit 69446c5).

    PYTHONPATH=src uv run python -m kit.reaction_resultats variables   # AR quotidiens, publications EDGAR, variables du mois
    PYTHONPATH=src uv run python -m kit.reaction_resultats predire     # Ridge f-028 sur 2017-2020, contrôle (i)
    PYTHONPATH=src uv run python -m kit.reaction_resultats ic          # IC 2017-2020 des variables et des signaux
    PYTHONPATH=src uv run python -m kit.reaction_resultats valider     # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.reaction_resultats test        # refuse sans choix.json committé ; une seule lecture

EAR : rendement anormal cumulé des séances 0 et +1 d'une publication (8-K item 2.02 d'EDGAR, radiées comprises), net
du marché (bêta ex ante contre le SPY) et de la moyenne de son secteur parmi les titres d'au moins 500 M$. Un EAR
ne sert à la formation f que si sa séance +1 tombe au plus tard en f - 1. Les étapes `variables` à `valider` ne
lisent aucune cible ni aucun rendement mensuel postérieur à 2020-12 ; les variables, elles, couvrent tout le panel.
"""
from __future__ import annotations

import argparse
import json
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
from . import edgar as ED
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "reaction_resultats"
CACHE = C.CACHE / "reaction_resultats"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = VR.PERIODES
VALIDATION = VR.VALIDATION
ECRETAGE = 0.50
AGE_MAX = 90                                 # jours civils entre le jour 0 et la séance f - 1
SUE_AVANT = (120, 1)                         # clôture du trimestre publié : de 120 à 1 jours avant le jour 0
POIDS_EAR = 0.25
GROUPE_DEPARTAGE = 2
T_MIN = 1.5
MARGE_IR = 0.10
VARIABLES = ("ear", "ear_sue", "ear_dec")
REGLE = "JOURNAL.md, réaction aux résultats, 24/10 15:37 (commit 69446c5 à 15:36:48), règles de 14:35, 14:38 et 15:32"
LIGNES = {REFERENCE: "kit", "f-028_ear_ridge": "ridge", "f-029_ear_departage": "departage",
          "f-030_ear_rang25": "rang25"}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]
LIGNE_RIDGE = "f-028_ear_ridge"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Rendements anormaux quotidiens --------------------------------------------------------------------------------

def moyennes_secteur(e: np.ndarray, sect: np.ndarray, vend: np.ndarray) -> np.ndarray:
    """ē de chaque titre, séance par séance : moyenne des e de son secteur parmi les vendables qui ont un rendement.

    Sans secteur (sect < 0 : pas de ligne de panel le mois précédent) ou secteur vide ce jour-là : la moyenne de
    tous les vendables ; sans aucun vendable : 0.
    """
    ok = ~np.isnan(e) & vend[None, :]
    ev = np.where(ok, e, 0.0)
    n = ok.sum(1)
    tout = np.where(n > 0, ev.sum(1) / np.maximum(n, 1), 0.0)
    out = np.repeat(tout[:, None], e.shape[1], axis=1)
    for c in np.unique(sect[sect >= 0]):
        cols = sect == c
        nc = ok[:, cols].sum(1)
        moy = np.where(nc > 0, ev[:, cols].sum(1) / np.maximum(nc, 1), tout)
        out[:, cols] = moy[:, None]
    return out


def ar_quotidiens(R: np.ndarray, dates: pd.DatetimeIndex, spx: np.ndarray, rf: np.ndarray, panel: pd.DataFrame,
                  permnos: np.ndarray) -> np.ndarray:
    """AR[t, j] = e - ē (règle de 15:37) ; rendement manquant : 0. Une séance ne lit que son mois précédent et elle-même."""
    nT, nJ = R.shape
    j_de = pd.Series(np.arange(nJ), index=permnos)
    p = panel[panel["permno"].isin(j_de.index)]
    par_eom = {eom: g for eom, g in p.groupby("eom")}
    mois = dates.to_period("M")
    debuts = np.flatnonzero(np.r_[True, mois[1:] != mois[:-1]])
    m_ex = np.nan_to_num(spx) - rf
    AR = np.zeros((nT, nJ), dtype=np.float32)
    for k, a in enumerate(debuts):
        b = debuts[k + 1] if k + 1 < len(debuts) else nT
        beta = B.betas_ex_ante(R, spx, a - 1) if a > 0 else np.full(nJ, np.nan)
        beta = np.where(np.isnan(beta), 1.0, beta)
        r = np.clip(R[a:b].astype(np.float64), -ECRETAGE, ECRETAGE)
        e = r - rf[a:b, None] - beta[None, :] * m_ex[a:b, None]
        g = par_eom.get((mois[a] - 1).to_timestamp(how="end").normalize())
        if g is None:
            ebar = np.zeros_like(e)            # janvier 2015 : pas de mois précédent dans le panel
        else:
            js = j_de[g["permno"].values].to_numpy()
            sect = np.full(nJ, -1, dtype=np.int64)
            sect[js] = PF.code_secteur(g["gics"].values)
            vend = np.zeros(nJ, dtype=bool)
            vend[js] = g["me"].to_numpy(dtype=np.float64) >= C.MANDAT.plancher_short_me
            ebar = moyennes_secteur(e, sect, vend)
        ar = e - ebar
        ar[np.isnan(r)] = 0.0
        AR[a:b] = ar
    return AR


# --- 2. Publications, SUE du trimestre publié, variables du mois ------------------------------------------------------

def candidats_sue(ev: pd.DataFrame, sue: pd.DataFrame) -> pd.DataFrame:
    """Toutes les SUE du BPA du même CIK dont la clôture tombe de 120 à 1 jours avant le jour 0, une ligne par
    (publication, trimestre). La plus récente se choisit à la formation, parmi celles déjà déposées : choisir ici
    la plus récente de toutes laisserait une SUE déposée plus tard masquer une SUE déjà connue (contrôle (iii))."""
    e = ev[["n_ev", "cik", "jour0"]].copy()
    e["cik"] = e["cik"].astype(np.int64)
    s = sue[["cik", "fin", "valeur", "connue"]].rename(columns={"valeur": "sue", "connue": "connue_sue"}).copy()
    s["cik"] = s["cik"].astype(np.int64)
    m = e.merge(s, on="cik", how="inner")
    d = (m["jour0"].values.astype("datetime64[ns]") - m["fin"].values.astype("datetime64[ns]")) / np.timedelta64(1, "D")
    m = m[(d >= SUE_AVANT[1]) & (d <= SUE_AVANT[0])]
    return m[["n_ev", "fin", "sue", "connue_sue"]].reset_index(drop=True)


def variables_mensuelles(cles: pd.DataFrame, dates: pd.DatetimeIndex, ev: pd.DataFrame,
                         cand: pd.DataFrame | None = None) -> pd.DataFrame:
    """Variables du mois t pour chaque ligne (permno, eom), dans l'ordre de `cles`.

    `ev` : une ligne par publication, colonnes n_ev, permno, i0 (séance du jour 0), jour0, ear. Un événement sert si
    i0 + 1 <= f - 1, f étant la première séance après eom ; on prend le dernier. `cand` : SUE candidates de chaque
    publication (candidats_sue) ; on garde la plus récente déposée au plus tard en f - 1.
    """
    f = np.searchsorted(dates.values, cles["eom"].values.astype("datetime64[ns]"), side="right")
    base = pd.DataFrame({"permno": cles["permno"].to_numpy(np.int64), "eom": cles["eom"].values,
                         "lim": (f - 1).astype(np.int64), "_n": np.arange(len(cles))})
    e = ev[["n_ev", "permno", "i0", "jour0", "ear"]].copy()
    e["permno"] = e["permno"].astype(np.int64)
    e["i1"] = (e["i0"] + 1).astype(np.int64)
    m = pd.merge_asof(base.sort_values("lim"), e.sort_values("i1"), left_on="lim", right_on="i1", by="permno",
                      direction="backward")
    m = m.sort_values("_n").reset_index(drop=True)
    jour_lim = dates.values[m["lim"].to_numpy()]
    age = (jour_lim - m["jour0"].values.astype("datetime64[ns]")) / np.timedelta64(1, "D")
    m["age"] = age
    ear = np.where(age < AGE_MAX, m["ear"].to_numpy(np.float64), np.nan)
    m["ear"] = ear
    m["sue"], m["connue_sue"], m["fin_sue"] = np.nan, pd.NaT, pd.NaT
    if cand is not None and len(cand):
        k = m.loc[~np.isnan(ear), ["n_ev", "lim"]].reset_index().rename(columns={"index": "_ligne"})
        k["n_ev"] = k["n_ev"].astype(np.int64)
        c = k.merge(cand, on="n_ev", how="inner")
        c = c[c["connue_sue"].values.astype("datetime64[ns]") <= dates.values[c["lim"].to_numpy()]]
        c = c.sort_values(["_ligne", "fin"]).drop_duplicates("_ligne", keep="last").set_index("_ligne")
        m.loc[c.index, "sue"] = c["sue"].to_numpy(np.float64)
        m.loc[c.index, "connue_sue"] = c["connue_sue"].values
        m.loc[c.index, "fin_sue"] = c["fin"].values
    sue = m["sue"].to_numpy(np.float64)
    m["ear_sue"] = np.where(~np.isnan(sue), ear * np.sign(sue), np.nan)
    m["ear_dec"] = ear * (1.0 - age / AGE_MAX)
    return m.drop(columns=["_n", "i1"])


def charger_marche():
    dates, permnos, R, _ = D.matrice_quotidienne()
    bm = D.benchmark(dates)
    return dates, permnos, R, bm["spx"].to_numpy(dtype=np.float64), bm["rf"].to_numpy(dtype=np.float64)


def sue_bpa(lm: pd.DataFrame) -> pd.DataFrame:
    """SUE trimestrielles du BPA d'EDGAR (cache hors git ; jamais écrites dans donnees_externes/)."""
    from . import surprise_edgar as SE
    f = CACHE / "sue_bpa.parquet"
    if f.exists():
        return pd.read_parquet(f)
    vq = SE.variables_trimestrielles(ED.lire_faits(lm["cik"].unique()))
    s = vq[vq["variable"] == "sue_bpa"][["cik", "fin", "valeur", "connue"]].reset_index(drop=True)
    VR.ecrire_parquet(s, f)
    return s


def publications(AR: np.ndarray, dates: pd.DatetimeIndex, permnos: np.ndarray, sue: pd.DataFrame,
                 cal: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Publications 2.02 d'EDGAR reliées à un titre de la matrice, avec leur EAR, et leurs SUE candidates."""
    from . import surprise_edgar as SE
    lm = ED.lien()
    if cal is None:
        cal = SE.calendrier_edgar(lm)
    if "cik" not in cal:
        # calendrier_edgar ne garde que permno et date : le CIK revient par le lien du mois du dépôt, celui qui a
        # rattaché la publication au permno (publications_202)
        lien = lm[["permno", "eom", "cik"]].drop_duplicates(["permno", "eom"]).astype({"eom": "datetime64[ns]"})
        cal = cal.assign(eom=(pd.to_datetime(cal["filing_date"]) + pd.offsets.MonthEnd(0)).dt.normalize())
        cal = cal.merge(lien, on=["permno", "eom"], how="left", validate="many_to_one").drop(columns="eom")
    j_de = pd.Series(np.arange(len(permnos)), index=permnos)
    ev = cal[cal["permno"].isin(j_de.index) & cal["cik"].notna()].copy()
    j = j_de[ev["permno"].values].to_numpy()
    i0 = ev["i0"].to_numpy(np.int64)
    ev["jour0"] = dates.values[i0]
    ev["ear"] = AR[i0, j].astype(np.float64) + AR[i0 + 1, j].astype(np.float64)
    ev = ev[["permno", "cik", "filing_date", "form_type", "i0", "jour0", "ear"]].reset_index(drop=True)
    ev.insert(0, "n_ev", np.arange(len(ev), dtype=np.int64))
    return ev, candidats_sue(ev, sue)


def construire_variables(force: bool = False) -> pd.DataFrame:
    """AR quotidiens, publications et variables du mois (caches hors git), et résumé descriptif."""
    f_v, f_e = CACHE / "variables.parquet", CACHE / "publications.parquet"
    if f_v.exists() and f_e.exists() and not force:
        return pd.read_parquet(f_v)
    t0 = time.time()
    dates, permnos, R, spx, rf = charger_marche()
    panel = D.panel()[["permno", "eom", "me", "gics"]]
    AR = ar_quotidiens(R, dates, spx, rf, panel, permnos)
    trace(f"AR quotidiens : {AR.shape} en {time.time() - t0:.0f} s")
    lm = ED.lien()
    ev, cand = publications(AR, dates, permnos, sue_bpa(lm))
    VR.ecrire_parquet(ev, f_e)
    cles, _, _ = M.rangs_mensuels()
    v = variables_mensuelles(cles[["permno", "eom"]], dates, ev, cand)
    VR.ecrire_parquet(v, f_v)
    trace(f"{len(ev):,} publications, {cand['n_ev'].nunique() / len(ev):.3f} avec une SUE candidate ; "
          f"variables : {v['ear'].notna().mean():.3f} des lignes avec `ear`")
    return v


def controle_point_dans_le_temps(eom: str = "2019-06-30") -> dict:
    """Contrôle (iii) : les variables d'un mois, recalculées sans rien de postérieur à f - 1, sont les mêmes."""
    from . import surprise_edgar as SE
    v = pd.read_parquet(CACHE / "variables.parquet")
    ev_tout = pd.read_parquet(CACHE / "publications.parquet")
    ok_ear = v["ear"].notna()
    assert (v.loc[ok_ear, "i0"] + 1 <= v.loc[ok_ear, "lim"]).all(), "un EAR lu avant sa séance +1"
    dates, permnos, R, spx, rf = charger_marche()
    ok_sue = v["ear_sue"].notna()
    assert (v.loc[ok_sue, "connue_sue"].values <= dates.values[v.loc[ok_sue, "lim"].to_numpy()]).all(), \
        "une SUE lue avant son dépôt"
    eom = pd.Timestamp(eom)
    lim = int(np.searchsorted(dates.values, eom.to_datetime64(), side="right")) - 1
    d2 = dates[:lim + 1]
    panel = D.panel()[["permno", "eom", "me", "gics"]]
    AR2 = ar_quotidiens(R[:lim + 1], d2, spx[:lim + 1], rf[:lim + 1], panel[panel["eom"] <= eom], permnos)
    cal = SE.calendrier_edgar(ED.lien())
    cal = cal[(cal["filing_date"] <= d2[-1]) & (cal["i0"] + 1 <= lim)]
    sue = pd.read_parquet(CACHE / "sue_bpa.parquet")
    sue = sue[sue["connue"] <= d2[-1]]
    ev2, cand2 = publications(AR2, d2, permnos, sue, cal=cal)
    lignes = v[v["eom"] == eom]
    v2 = variables_mensuelles(lignes[["permno", "eom"]].reset_index(drop=True), dates, ev2, cand2)
    ecarts = {c: float(np.nanmax(np.abs(lignes[c].to_numpy() - v2[c].to_numpy()), initial=0.0)) for c in VARIABLES}
    memes_trous = {c: bool((lignes[c].isna().to_numpy() == v2[c].isna().to_numpy()).all()) for c in VARIABLES}
    if max(ecarts.values()) > 1e-6 or not all(memes_trous.values()):
        raise SystemExit(f"contrôle (iii) échoué au {eom:%Y-%m} : écarts {ecarts}, trous {memes_trous}")
    return {"mois": f"{eom:%Y-%m}", "ecart_max": ecarts, "lignes": int(len(lignes)),
            "publications_avant": int(len(ev2)), "publications_toutes": int(len(ev_tout))}


def resume_variables(v: pd.DataFrame) -> pd.DataFrame:
    """Couverture et distribution des variables par année (toutes les lignes du panel), sans rendement futur."""
    t = v.assign(annee=pd.to_datetime(v["eom"]).dt.year)
    out = []
    for a, g in t.groupby("annee"):
        d = {"annee": a, "lignes": len(g)}
        for c in VARIABLES:
            d[f"part_{c}"] = float(g[c].notna().mean())
        d["ear_mediane_abs_%"] = 100 * float(g["ear"].abs().median())
        d["age_moyen_j"] = float(g.loc[g["ear"].notna(), "age"].mean())
        out.append(d)
    return pd.DataFrame(out)


# --- 3. Ridge f-028 : 147 rangs du kit + 3 rangs EAR -------------------------------------------------------------------

def rangs_variables(cles: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
    """Rangs mensuels [-1, 1] des trois variables, transformation de modele.rangs_mensuels, toutes lignes du mois."""
    if not (v["permno"].to_numpy() == cles["permno"].to_numpy()).all():
        raise ValueError("variables et rangs_cles ne sont pas dans le même ordre")
    V = v[list(VARIABLES)].to_numpy(dtype=np.float64)
    out = np.empty(V.shape, dtype=np.float32)
    for idx in pd.Series(np.arange(len(V))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(V[idx]).astype(np.float32)
    return out


def sous_sommes(S: VR.Sommes, p: int) -> VR.Sommes:
    """Les sommes des p premières entrées : celles du Ridge du kit seul (contrôle (i))."""
    T = object.__new__(VR.Sommes)
    T.mois, T.n, T.sy, T.syy = S.mois, S.n, S.sy, S.syy
    T.sx, T.sxy, T.sxx = S.sx[:, :p], S.sxy[:, :p], S.sxx[:, :p, :p]
    return T


class ContexteRidge:
    """Panel, cible, entrées (kit + EAR) et sommes mensuelles ; la référence lit les 147 premières colonnes."""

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

    def lignes_de(self, debut: str, fin: str, borne_eom: str | None = None) -> np.ndarray:
        k = (self.mois_cible >= VR.m(debut[:7])) & (self.mois_cible <= VR.m(fin[:7]))
        if borne_eom is not None:
            k &= self.eom <= VR.m(borne_eom[:7])
        return np.flatnonzero(k)

    def sortie(self, lignes: np.ndarray, s: np.ndarray) -> pd.DataFrame:
        out = self.cles.loc[lignes, ["permno", "eom", "date", "ret_exc_lead1m"]].copy()
        out["mois_cible"] = (self.cles.loc[lignes, "eom"] + pd.offsets.MonthEnd(1)).values
        out["ridge"] = s
        return out.reset_index(drop=True)

    def verifier(self, fin_train, lignes: np.ndarray, quoi: str) -> None:
        if fin_train > self.eom[lignes].min():
            raise K.Violation(f"{quoi} : entraînement jusqu'à {fin_train}, prévision dès {self.eom[lignes].min()}")

    def predire(self, avec_ear: bool, etape: str) -> tuple[dict, dict]:
        """Prévisions de la référence (avec_ear=False) ou de f-028, comme variantes_ridge (calendrier annuel)."""
        S, Z = (self.S, self.Z) if avec_ear else (sous_sommes(self.S, self.X.shape[1]), self.X)
        journal, preds = {}, {}
        if etape == "validation":
            m21 = VR.modele_annee_test(S, 2021, "annuel")
            journal["modele_2021"] = {k: m21[k] for k in ("alpha", "mse_val", "n_train", "mois_train")}
            li = self.lignes_de(*PERIODES["v1920"])
            self.verifier(VR.m("2018-12"), li, "v1920")
            preds["v1920"] = self.sortie(li, VR.prevoir(Z, li, m21))
            morceaux = []
            for annee in (2017, 2018):
                fin = VR.m(f"{annee - 1}-12")
                mod = VR.ajuster(S.total(VR.DEBUT_TRAIN, fin), alpha=m21["alpha"])
                li = self.lignes_de(f"{annee}-01-01", f"{annee}-12-31")
                self.verifier(fin, li, str(annee))
                morceaux.append(self.sortie(li, VR.prevoir(Z, li, mod)))
                journal[f"modele_{annee}"] = {"alpha": mod["alpha"], "n_train": mod["n_train"]}
            preds["v1718"] = pd.concat(morceaux, ignore_index=True)
            return preds, journal
        borne = str((pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1)).date())
        morceaux = []
        for annee in C.ANNEES_TEST:
            mod = VR.modele_annee_test(S, annee, "annuel")
            li = self.lignes_de(f"{annee}-01-01", f"{annee}-12-31", borne_eom=borne)
            self.verifier(VR.m(f"{annee - 3}-12"), li, str(annee))
            morceaux.append(self.sortie(li, VR.prevoir(Z, li, mod)))
            journal[str(annee)] = {k: mod[k] for k in ("alpha", "mse_val", "n_train", "mois_train")}
        preds["test"] = pd.concat(morceaux, ignore_index=True)
        return preds, journal


def chemin_pred(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit(periode: str) -> pd.DataFrame:
    """Prévisions du kit pour une période (cache) : celles que F03 trade."""
    f = chemin_pred(periode, REFERENCE)
    if not f.exists():
        VR.ecrire_parquet(VR.kit_reference(periode), f)
    return pd.read_parquet(f)


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-028 et contrôle (i) : la référence par les sommes retombe sur le kit."""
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

def rang_centre(x: np.ndarray) -> np.ndarray:
    """Rang moyen ramené à [-1, 1] parmi les valeurs connues ; NaN reste NaN."""
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    n = int(ok.sum())
    if n > 1:
        out[ok] = (rankdata(x[ok]) - (n + 1) / 2) / ((n - 1) / 2)
    elif n == 1:
        out[ok] = 0.0
    return out


def combiner(pred: pd.DataFrame, v: pd.DataFrame, poids: float = POIDS_EAR) -> pd.DataFrame:
    """f-030 : (1 - poids) x rang centré de la prévision + poids x rang centré de `ear` ; sans `ear`, 0."""
    t = pred[["permno", "eom", "ridge"]].merge(v[["permno", "eom", "ear"]], on=["permno", "eom"], how="left",
                                               validate="one_to_one")
    s = np.full(len(t), np.nan)
    for idx in t.groupby("eom").indices.values():
        p = t["ridge"].to_numpy(np.float64)[idx]
        e = t["ear"].to_numpy(np.float64)[idx]
        e = np.where(np.isnan(p), np.nan, e)
        re = np.nan_to_num(rang_centre(e), nan=0.0)
        s[idx] = (1 - poids) * rang_centre(p) + poids * re
    t["ridge"] = s
    return t[["permno", "eom", "ridge"]]


def variables_cache() -> pd.DataFrame:
    v = pd.read_parquet(CACHE / "variables.parquet")
    v["eom"] = pd.to_datetime(v["eom"])
    return v


def signal(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions passées au moteur pour une ligne (colonnes permno, eom, ridge)."""
    mode = LIGNES[ligne]
    if mode == "ridge":
        return pd.read_parquet(chemin_pred(periode, LIGNE_RIDGE))[["permno", "eom", "ridge"]]
    p = kit(periode)[["permno", "eom", "ridge"]]
    if mode == "rang25":
        return combiner(p, variables_cache())
    return p


def choisir_departage_ear(s, elig_long, elig_short, w_actuel, ctx, pp):
    """f-029 : longs de F03 ; parmi les 2 x n plus faibles signaux vendables hors longs, `ear` départage."""
    from . import jambe_short as JS
    longs = JS.longs_retenue(s, elig_long, elig_short, w_actuel, pp)
    s2 = JS.departager(s, elig_short, ctx["ear"], GROUPE_DEPARTAGE * pp.n_short)
    shorts = PF.choisir_jambe(s2, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


def vecteurs_formation(prep: dict, v: pd.DataFrame, col: str) -> dict:
    """Pour chaque formation f de prep : la variable du mois t (eom précédant f), alignée sur les titres."""
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    out = {}
    for eom, g in v[v[col].notna()].groupby("eom"):
        f = int(np.searchsorted(dates.values, np.datetime64(eom, "ns"), side="right"))
        if f not in prep["formations"]:
            continue
        g = g[g["permno"].isin(j_de)]
        x = np.full(len(prep["permnos"]), np.nan)
        x[g["permno"].map(j_de).to_numpy()] = g[col].to_numpy(np.float64)
        out[f] = x
    return out


def avec_departage(prep: dict) -> dict:
    ear = vecteurs_formation(prep, variables_cache(), "ear")
    nJ = len(prep["permnos"])
    forms = {f: {**ctx, "ear": np.nan_to_num(ear.get(f, np.full(nJ, np.nan)), nan=0.0),
                 "choix_jambes": choisir_departage_ear} for f, ctx in prep["formations"].items()}
    return {**prep, "formations": forms}


# --- 5. IC : variables et signaux, tradables et neutralisés ----------------------------------------------------------

def correlation_rang(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10:
        return np.nan
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels : variables EAR (tradables qui l'ont, puis neutralisées) et signaux des lignes (comme le 15:25)."""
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
                           "univers": correlation_rang(tu[col].to_numpy(), tu["ret_exc_lead1m"].to_numpy()),
                           "tradables": correlation_rang(x[m], r[m]), "neutralise": correlation_rang(xn[m], r[m]),
                           "n_tradables": int(m.sum()), "couverture_tradables": float(m.sum() / max(mt.sum(), 1))})
        for n, t in sig.items():
            tt = t[t["eom"] == eom]
            tt = tt[tt["permno"].isin(j_de)]
            s = np.full(nJ, np.nan)
            s[tt["permno"].map(j_de).to_numpy()] = tt["ridge"].to_numpy()
            m = mt & ~np.isnan(s)
            sn = PF.neutraliser_signal(s, c, styles=True)
            lignes.append({"periode": periode, "quoi": n, "mois_cible": mc, "univers": univ[n].get(mc, np.nan),
                           "tradables": correlation_rang(s[m], r[m]), "neutralise": correlation_rang(sn[m], r[m]),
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
    """Une ligne d'une période dans un processus à part : préparation, simulation F03, mesures, séries gardées."""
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
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/reaction_resultats/<période>.csv."""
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


# --- 7. Différence mensuelle, regroupement, choix --------------------------------------------------------------------

def rendements_mensuels(jour: pd.DataFrame) -> pd.Series:
    """Rendement net composé de chaque mois civil."""
    return (1.0 + jour["r_net"]).groupby(jour.index.to_period("M")).prod() - 1.0


def t_difference(jour_v: pd.DataFrame, jour_ref: pd.DataFrame) -> dict:
    """Différence des rendements nets mensuels (variante - F03) : moyenne, t de Student, nombre de mois.

    La référence T-bill + 4 % est la même pour les deux lignes : c'est aussi la différence des rendements actifs.
    """
    a, b = rendements_mensuels(jour_v), rendements_mensuels(jour_ref)
    d = (a - b).dropna()
    n = len(d)
    t = float(d.mean() / d.std(ddof=1) * np.sqrt(n)) if n > 2 and d.std(ddof=1) > 0 else np.nan
    return {"diff_mensuelle_%": 100 * float(d.mean()), "t_diff": t, "mois_diff": int(n)}


def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    """2017-2020 : séries des deux périodes jointes (mise en œuvre de 14:38, point 1)."""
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
    """Colonnes de la différence mensuelle avec F03 pour chaque ligne d'une table."""
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for k, x in t_difference(jours[n], jours[REFERENCE]).items():
                t.loc[i, k] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 15:37 : filtres de 14:35, marge de 0,10 d'IR net et t >= 1,5 ; le meilleur IR net des éligibles."""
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
    """2017-2018 et 2019-2020 simulés, regroupés, différence mensuelle, choix sur 2017-2020 (choix.json)."""
    pit = controle_point_dans_le_temps()          # contrôle (iii) avant toute simulation
    trace(f"contrôle (iii) : {pit}")
    tables = lancer([(p, n) for p in VALIDATION for n in LIGNES])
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
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; EAR lus à temps."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    if (CACHE / "variables.parquet").exists() and (CACHE / "sue_bpa.parquet").exists():
        ch["controle_iii_recalcule"] = controle_point_dans_le_temps("2018-03-31")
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
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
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
    a.add_argument("etape", choices=["variables", "predire", "ic", "valider", "test"])
    e = a.parse_args().etape
    if e == "variables":
        v = construire_variables()
        SORTIE.mkdir(parents=True, exist_ok=True)
        O.ecrire_atomique(resume_variables(v), SORTIE / "couverture_variables.csv")
    elif e == "predire":
        predire("validation")
    elif e == "ic":
        ic("validation")
    elif e == "valider":
        valider()
    else:
        test()
