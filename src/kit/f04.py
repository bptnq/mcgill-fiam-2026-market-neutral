"""Assemblage de F04 (règle du 24/10, 23:19, dans JOURNAL.md, commit 2607bfc).

    PYTHONPATH=src uv run python -m kit.f04 controles   # moteur corrigé = backtest.simuler, R = branche dividendes
    PYTHONPATH=src uv run python -m kit.f04 valider     # R, F03 d'origine, f-051, f-110 sur 2017-2018 et 2019-2020
    PYTHONPATH=src uv run python -m kit.f04 balayer     # refuse sans choix.json committé ; N de 200 à 500 sur 2019-2020
    PYTHONPATH=src uv run python -m kit.f04 information # hors règle : F04 sur 2017-2018 et 2017-2020, avant le test
    PYTHONPATH=src uv run python -m kit.f04 test        # refuse sans choix.json et choix_n.json committés ; lecture unique

Référence R : F03 (sorties/retenue.json) simulée avec le moteur corrigé de la branche `dividendes` (rendement total).
Candidats : `f-051_etale3` (lot_construction.Etale, trois tranches) et `f-110_etale3_equilibre` (« f-051b ») :
chaque tranche fait le même pas que f-051 sur chaque ligne, puis le livre intermédiaire est ramené aux expositions
nulles (bêta ex ante et quatre styles du contexte de la formation) par des moindres carrés bornés, comme la
correction de F03 ; le code refuse une tranche hors de la tolérance de 0,05.
Les étapes `controles`, `valider` et `balayer` ne lisent ni rendement ni cible postérieurs à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from . import backtest as B
from . import config as C
from . import controles as K
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import rapport as RP
from . import rythmes as RY

SORTIE = C.SORTIES / "f04"
CACHE = C.CACHE / "f04"
PERIODES = {"v1718": ("2017-01-01", "2018-12-31"), "v1920": ("2019-01-01", "2020-12-31"),
            "test": (C.DEBUT_OOS, C.FIN_OOS)}
VALIDATION = ("v1718", "v1920")
REGLE = "JOURNAL.md, règle concrète d'assemblage de F04, 24/10 23:19 (commit 2607bfc) ; règles de 13:31, 13:50, 14:35, 15:32"
REFERENCE = "R"
TRANCHES = 3
T_MIN = 1.5
MARGE_IR = 0.10
BORNE_BETA = 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
N_MIN, N_MAX = C.MANDAT.n_min, C.MANDAT.n_max      # balayage A, 200 à 500
FENETRE_LISSAGE = 21
EGALITE_IR = 0.01
BLOC_BOOTSTRAP = 63            # séances, environ 3 mois
TIRAGES = 20_000
GRAINE = 20261028

# ligne -> (famille, rendement total)
LIGNES = {REFERENCE: ("f03", True), "F03_prix": ("f03", False), "f-051_etale3": ("etale", True),
          "f-110_etale3_equilibre": ("equilibre", True)}
INFORMATION = ("F03_prix",)
CANDIDATS = ["f-051_etale3", "f-110_etale3_equilibre"]
FAMILLE_BALAYAGE = "f-111"
F04 = "F04"

# sensibilité aux coûts de F04 (règle de 23:19) : nom -> (coefficient d'impact, écarts multipliés par, emprunt prudent)
SENSIBILITE = {"impact 0,3": (0.3, 1.0, False), "impact 0,5 (F04)": (0.5, 1.0, False), "impact 1,0": (1.0, 1.0, False),
               "écarts achat-vente doublés": (0.5, 2.0, False), "impact 0,5 + emprunt prudent": (0.5, 1.0, True),
               "impact 1,0 + emprunt prudent": (1.0, 1.0, True)}

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Prévisions, préparation, paramètres ----------------------------------------------------------------------------

def predictions(periode: str) -> pd.DataFrame:
    """Prévisions mensuelles : Ridge de 14:38 recalculé pour 2017-2018 (cache f04), kit pour 2019-2020 et le test."""
    if periode == "v1920":
        return pd.read_parquet(C.SORTIES / "predictions_validation.parquet")[["permno", "eom", "ridge"]]
    if periode == "test":
        return pd.read_parquet(C.SORTIES / "predictions.parquet")[["permno", "eom", "ridge"]]
    f = CACHE / "predictions_2017_2018.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from . import modele as M
    from . import validation_2017_2018 as V
    cles, X, _ = M.rangs_mensuels()
    alpha = V.penalite()
    p = pd.concat([V.ridge_annee(cles, X, a, alpha)[0] for a in (2017, 2018)], ignore_index=True)[
        ["permno", "eom", "ridge"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    p.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    return p


def preparer(periode: str) -> dict:
    """backtest.preparer sur la période : contextes mensuels de F03, rendements de prix et rendements totaux."""
    return B.preparer(predictions(periode), "ridge", debut=PERIODES[periode][0])


def bornes(dates: pd.DatetimeIndex, periode: str) -> tuple[int, int]:
    """Première et dernière séance (incluse) de la période."""
    debut, fin = PERIODES[periode]
    return (int(np.searchsorted(dates, pd.Timestamp(debut))),
            int(np.searchsorted(dates, pd.Timestamp(fin), side="right")) - 1)


def params(n_total: int | None = None) -> C.ParamsPortefeuille:
    """F03 (sorties/retenue.json) ; avec n_total, le long prend la ligne en plus quand N est impair."""
    pp = O.params_f03()
    if n_total is None:
        return pp
    return replace(pp, n_long=(n_total + 1) // 2, n_short=n_total // 2)


# --- 2. Tranches équilibrées ----------------------------------------------------------------------------------------------

def matrice_expositions(ctx: dict) -> np.ndarray:
    """Lignes : bêta ex ante (inconnu = 1) et quatre styles du contexte, comme controles.expositions_livre."""
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    return np.vstack([b, np.nan_to_num(ctx["styles"]).T])


def plafond_lignes(ctx: dict, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT) -> np.ndarray:
    """Plafond de F03 : 5 % et max_jours_adv jours de volume moyen."""
    adv = np.nan_to_num(ctx["adv"], nan=0.0)
    return np.minimum(m.poids_max, pp.max_jours_adv * adv / nav)


def equilibrer(w: np.ndarray, fixes: np.ndarray, A: np.ndarray, plafond: np.ndarray, plancher: float = 0.25,
               poids_contrainte: float = 1e3, poids_max: float = C.MANDAT.poids_max,
               vise: np.ndarray | None = None) -> np.ndarray:
    """Poids les plus proches de w qui annulent A @ w, comme portefeuille.ajuster_facteurs.

    Les lignes fixes ne bougent pas et les autres compensent leur exposition ; une ligne nulle reste nulle ; une ligne
    libre garde son côté, entre `plancher` x son poids et son plafond (ou son poids s'il le dépasse, jamais plus de
    poids_max) ; le brut des lignes libres est gardé.
    `vise` (facultatif, kit.expositions_arcana) : A @ w vaut `vise` au lieu de zéro ; absent, rien ne change.
    """
    out = w.astype(np.float64).copy()
    i = np.flatnonzero((w != 0) & ~fixes)
    if not len(i):
        return out
    w0 = out[i]
    sens, a = np.sign(w0), np.abs(w0)
    haut_abs = np.maximum(np.minimum(np.maximum(plafond[i], a), poids_max), plancher * a)
    bas = np.where(sens > 0, plancher * a, -haut_abs)
    haut = np.where(sens > 0, haut_abs, -plancher * a)
    rhs = -(A[:, fixes] @ out[fixes]) if fixes.any() else np.zeros(A.shape[0])
    if vise is not None:
        rhs = rhs + np.asarray(vise, dtype=np.float64)
    M = np.vstack([np.eye(len(i)), poids_contrainte * A[:, i], poids_contrainte * sens[None, :]])
    d = np.concatenate([w0, poids_contrainte * rhs, [poids_contrainte * a.sum()]])
    out[i] = lsq_linear(M, d, bounds=(bas, haut), method="bvls").x
    return out


def pas_de_tranche(w: np.ndarray, cible: np.ndarray, n: int, k: int, ctx: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pas de f-051 (lot_construction.Etale) : 1/(n-k+1) de l'écart restant, shorts sous 500 M$ gelés ou rachetés."""
    wn = w + (cible - w) / (n - k + 1)
    gel = ((w < 0) | (cible < 0)) & LC.sous_plancher(ctx)
    reste_short = gel & (cible < 0)
    wn[reste_short] = w[reste_short]
    rachat = gel & (cible >= 0)
    wn[rachat] = np.maximum(wn[rachat], 0.0)
    return wn, reste_short


class EtaleEquilibre(LC.Etale):
    """f-110 : le pas de f-051, puis le livre intermédiaire ramené aux expositions nulles du contexte de f."""

    def __init__(self, n: int, cibler=PF.cibles, tol: float = C.TOLERANCE_NEUTRALITE):
        super().__init__(n, cibler)
        self.tol = tol
        self.corrections = []      # (séance, k, rotation de la correction, exposition avant correction)

    def regle(self, ctx, w, nav, pp):
        if ctx["formation"]:
            self.cible, _ = self.cibler(ctx, w, nav, pp)
            K.verifier_neutralite(self.cible, ctx, pp.neutralite, ctx["date"])
            self.k, self.ctx_f = 1, ctx
            self.cibles.append((ctx["seance"], self.cible.copy()))
        else:
            if self.cible is None or self.k >= self.n:
                return w, {"execution": False}
            self.k += 1
        wn, fixes = pas_de_tranche(w, self.cible, self.n, self.k, ctx)
        e0 = K.expositions_livre(wn, self.ctx_f)
        avant = max(abs(v) for c, v in e0.items() if c != "net")
        correction = 0.0
        if not np.allclose(wn, self.cible, rtol=0.0, atol=1e-12):
            wc = equilibrer(wn, fixes, matrice_expositions(self.ctx_f), plafond_lignes(ctx, nav, pp))
            correction = 0.5 * float(np.abs(wc - wn).sum())
            wn = wc
        if not (np.abs(wn - w) > 1e-12).any():
            return w, {"execution": False}
        e = K.verifier_neutralite(wn, self.ctx_f, pp.neutralite, ctx["date"], self.tol)
        expo = max(abs(v) for c, v in e.items() if c != "net")
        self.tranches.append((ctx["seance"], self.k, expo))
        self.corrections.append((ctx["seance"], self.k, correction, avant))
        return wn, {"execution": True, "partielle": self.k < self.n, "complete": False, "controle_neutralite": False,
                    "tranche": self.k, "expo_max": expo}


def avec_releve(regle, releve: list):
    """Relève, à chaque exécution, la capitalisation des shorts du livre décidé (tableau 9.1)."""
    def r(ctx, w, nav, pp):
        wn, info = regle(ctx, w, nav, pp)
        if info.get("execution", True):
            releve.append({"seance": ctx["seance"], "me_short": ctx["me_formation"][wn < 0].tolist()})
        return wn, info
    return r


# --- 3. Une ligne -------------------------------------------------------------------------------------------------------

def poches(famille: str, periode: str, prep: dict, releve: list | None = None) -> tuple[list[dict], object]:
    """Poche unique de la construction : F03 mensuelle, f-051 ou f-110."""
    s0, s1 = bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(prep)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    if famille == "f03":
        obj, regle, cal = None, RY.regle_f03, mensuel
    else:
        obj = LC.Etale(TRANCHES) if famille == "etale" else EtaleEquilibre(TRANCHES)
        regle, cal = obj.regle, RY.Calendrier(LC.seances_tranches(mensuel, TRANCHES, s1), leger)
    if releve is not None:
        regle = avec_releve(regle, releve)
    return [{"part": 1.0, "calendrier": cal, "regle": regle}], obj


def simuler(famille: str, total: bool, periode: str, prep: dict, pp: C.ParamsPortefeuille | None = None,
            pc: C.ParamsCouts | None = None, emprunt: dict | None = None, nom: str = "",
            lignes: list | None = None, releve: list | None = None) -> tuple[dict, object]:
    """Simule une construction sur une période avec le moteur à poches (rendement total si `total`)."""
    po, obj = poches(famille, periode, prep, releve)
    res = MR.simuler(prep, po, pp or params(), pc or C.ParamsCouts(), emprunt=emprunt, nom=nom,
                     fin=PERIODES[periode][1], rendement_total=total, lignes=lignes)
    res["dates"] = prep["dates"]
    return res, obj


def initiales(res: dict, obj) -> list:
    """Séances de la construction initiale (toutes les tranches de la première cible)."""
    return LC.seances_initiales("", res, obj)


def mesurer(res: dict, obj) -> dict:
    """Mesures de lot_construction (rotation hors construction initiale), plus la correction de f-110."""
    out = {**LC.mesurer(res, initiales(res, obj)), **LC.extra(obj, res)}
    if isinstance(obj, EtaleEquilibre):
        ans = len(res["jour"]) / 252
        co = pd.DataFrame(obj.corrections, columns=["seance", "k", "rotation", "avant"])
        out["rotation_correction_%/an"] = 100 * co["rotation"].sum() / ans
        inter = co[co["k"] < obj.n]
        out["expo_avant_correction_max"] = float(inter["avant"].max()) if len(inter) else np.nan
    return out


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_lot(periode: str, travaux: list[tuple[str, str, int | None]]) -> list[dict]:
    """Plusieurs lignes d'une même période dans un processus : une préparation, puis une simulation par ligne.

    travaux : [(nom, famille, N total ou None)] ; le rendement total vaut pour tout sauf F03_prix.
    """
    prep = preparer(periode)
    out = []
    for nom, famille, n_total in travaux:
        t0 = time.time()
        total = LIGNES[nom][1] if nom in LIGNES else True
        d = {"periode": periode, "ligne": nom, "n_total": n_total if n_total else params().n_long + params().n_short}
        try:
            res, obj = simuler(famille, total, periode, prep, pp=params(n_total), nom=nom)
            d.update(mesurer(res, obj), note="")
            ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                           "initiales": initiales(res, obj), "annuel": O.annuel(res).assign(ligne=nom, periode=periode)},
                          chemin_series(periode, nom))
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t0, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple[str, list]], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, travaux)] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer_lot, p, t) for p, t in lots]
        for fu in as_completed(futurs):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : IR net {d.get('IR_net', np.nan):.3f}, {d['note']} "
                      f"({d['secondes']} s)")
    return lignes


# --- 4. Regroupement, différence avec R, choix ---------------------------------------------------------------------------

def t_contre(jour: pd.DataFrame, jour_ref: pd.DataFrame) -> dict:
    """Moyenne et t de la différence des rendements nets mensuels (ligne - R)."""
    from .reaction_resultats import t_difference
    return t_difference(jour, jour_ref)


def regrouper(ligne: str) -> dict:
    """2017-2020 : les deux périodes bout à bout, rotation sans leurs constructions initiales."""
    a, b = (lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    return {"jour": pd.concat([a["jour"], b["jour"]]),
            "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """Colonnes diff_mensuelle_% et t_diff contre R."""
    t = table.copy()
    for c in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[c] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for c, x in t_contre(jours[n], jours[REFERENCE]).items():
                t.loc[i, c] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 23:19 : aucun refus, bêtas dans ±0,10, rotation < 400 %, +0,10 d'IR net sur R, t >= 1,5."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                     "t_diff", "diff_mensuelle_%", "expo_max_intermediaire")}
        dc["refuse"] = refuse
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["eligible"] = (not refuse) and dc["betas"] and dc["rotation"] and dc["marge"] and dc["t_suffisant"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    choix["famille"] = LIGNES[choix["ligne"]][0]
    return choix


def valider() -> dict:
    """R, F03 d'origine, f-051 et f-110 sur 2017-2018 et 2019-2020 ; regroupement ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    SORTIE.mkdir(parents=True, exist_ok=True)
    predictions("v1718")                       # une fois, avant les processus qui la lisent
    lots = [(p, [(n, LIGNES[n][0], None)]) for p in VALIDATION for n in LIGNES]
    tables = pd.DataFrame(lancer(lots))
    notes = {n: " ; ".join(x for x in tables.loc[tables["ligne"] == n, "note"] if isinstance(x, str) and x)
             for n in LIGNES}
    lignes, jours = [], {}
    for n in LIGNES:
        d = {"periode": "2017-2020", "ligne": n}
        if notes[n]:
            d["note"] = notes[n]
            jours[n] = None
        else:
            res = regrouper(n)
            d.update(LC.mesurer(res, res["initiales"]), note="")
            ex = tables.loc[tables["ligne"] == n, "expo_max_intermediaire"] if "expo_max_intermediaire" in tables \
                else pd.Series(dtype=float)
            d["expo_max_intermediaire"] = float(ex.max()) if ex.notna().any() else np.nan
            jours[n] = res["jour"]
        lignes.append(d)
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        tp = tables[tables["periode"] == p].copy()
        jp = {n: lire_pickle(chemin_series(p, n))["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        O.ecrire_atomique(ajouter_t(tp, jp), SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"), empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni décision ni simulation avant le commit de ce fichier",
                 config_py="inchangé ; F04 décrite dans sorties/f04/parametres.json")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        assert ch["ecrit_le"] < json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
    return ch


# --- 5. Nombre de lignes (balayage A, règle du 23/10) ------------------------------------------------------------------------

def lisser(d: pd.DataFrame, colonne: str) -> pd.Series:
    """Moyenne glissante centrée de 21 valeurs de N (au moins 11 aux bords), configurations refusées exclues."""
    s = d.set_index("n_total")[colonne].sort_index()
    return s.rolling(FENETRE_LISSAGE, center=True, min_periods=FENETRE_LISSAGE // 2 + 1).mean()


def choisir_n(bal: pd.DataFrame) -> dict:
    """N au maximum de l'IR net lissé ; à 0,01 près, la rotation lissée la plus basse ; un N refusé n'est pas choisi."""
    d = bal.sort_values("n_total").copy()
    refuse = d["note"].fillna("").astype(str).str.len() > 0
    d.loc[refuse, ["IR_net", "rotation_9.3_%/an"]] = np.nan
    ir, rot = lisser(d, "IR_net"), lisser(d, "rotation_9.3_%/an")
    valides = d.loc[~refuse, "n_total"].to_numpy()
    ir_v = ir.loc[valides]
    proches = ir_v[ir_v >= ir_v.max() - EGALITE_IR].index
    n = int(rot.loc[proches].idxmin())
    return {"n_total": n, "n_long": (n + 1) // 2, "n_short": n // 2, "IR_net_lisse": float(ir.loc[n]),
            "rotation_lissee_%/an": float(rot.loc[n]), "IR_net_brut": float(d.set_index("n_total").loc[n, "IR_net"]),
            "ex_aequo_a_0,01": [int(x) for x in proches], "refusees": int(refuse.sum())}


def choix_committe(nom: str) -> dict:
    """Le fichier de choix existe et est committé tel quel, sinon refus."""
    f = SORTIE / nom
    if not f.exists():
        raise SystemExit(f"pas de {nom} : étape refusée")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit(f"{nom} n'est pas committé : étape refusée")
    return json.loads(f.read_text(encoding="utf-8"))


def balayer(ouvriers: int = 8) -> dict:
    """N de 200 à 500 dans la construction désignée, validation 2019-2020 seulement ; choix_n.json."""
    choix = choix_committe("choix.json")
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    fam = choix["famille"]
    ns = list(range(N_MIN, N_MAX + 1))
    morceaux = [ns[i::ouvriers] for i in range(ouvriers)]
    lots = [("v1920", [(f"{FAMILLE_BALAYAGE}_N{n}", fam, n) for n in m]) for m in morceaux]
    bal = pd.DataFrame(lancer(lots, ouvriers)).sort_values("n_total")
    bal["IR_net_lisse"] = lisser(bal.assign(IR_net=bal["IR_net"].where(bal["note"].fillna("") == "")),
                                 "IR_net").reindex(bal["n_total"]).to_numpy()
    bal["rotation_lissee_%/an"] = lisser(bal.assign(**{"rotation_9.3_%/an": bal["rotation_9.3_%/an"].where(
        bal["note"].fillna("") == "")}), "rotation_9.3_%/an").reindex(bal["n_total"]).to_numpy()
    O.ecrire_atomique(bal, SORTIE / "balayage_n.csv")
    cn = choisir_n(bal)
    cn.update(construction=choix["ligne"], famille=fam, regle=REGLE + " ; balayage A du 23/10 (JOURNAL.md)",
              periode_de_choix="validation 2019-01 à 2020-12", ecrit_le=datetime.now().isoformat(timespec="seconds"),
              empreinte_balayage=O.empreinte(SORTIE / "balayage_n.csv"),
              test_2021_2026="ni décision ni simulation avant le commit de ce fichier")
    ecrire_json(SORTIE / "choix_n.json", cn)
    ecrire_json(SORTIE / "parametres.json", parametres_f04(choix, cn))
    tracer_balayage(bal, cn["n_total"])
    trace(f"N retenu : {cn['n_total']} ({cn['n_long']} longs, {cn['n_short']} shorts)")
    return cn


def verifier_choix_n() -> dict:
    """Le N recalculé sur balayage_n.csv redonne choix_n.json."""
    cn = json.loads((SORTIE / "choix_n.json").read_text(encoding="utf-8"))
    assert choisir_n(pd.read_csv(SORTIE / "balayage_n.csv"))["n_total"] == cn["n_total"]
    return cn


def tracer_balayage(bal: pd.DataFrame, n: int) -> None:
    """IR net de validation contre N, brut et lissé."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(bal["n_total"], bal["IR_net"], color=RP.BLEU, lw=0.7, alpha=0.45, label="2019-2020, brut")
    ax.plot(bal["n_total"], bal["IR_net_lisse"], color=RP.BLEU, lw=2.0, label="2019-2020, lissé sur 21 N")
    ax.axvline(n, color=RP.ENCRE2, lw=0.8, ls="--")
    ax.annotate(f"N retenu = {n}", (n, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
                color=RP.ENCRE2, fontsize=8)
    ax.set_xlabel("nombre total de lignes N (longs + shorts)")
    ax.set_ylabel("ratio d'information net")
    ax.set_title("F04 : IR net de validation contre le nombre de lignes")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(SORTIE / "ir_contre_n.png", dpi=150)
    plt.close(fig)


# --- 6. Paramètres de F04 (pour le basculement de config.py) ------------------------------------------------------------------

def parametres_f04(choix: dict, cn: dict) -> dict:
    pp = params(cn["n_total"])
    return {"nom": F04, "construction": choix["ligne"], "famille": choix["famille"],
            "tranches": TRANCHES if choix["famille"] != "f03" else 1,
            "tranches_equilibrees": choix["famille"] == "equilibre", "rendement_total": True,
            "portefeuille": asdict(pp), "couts": asdict(C.ParamsCouts()), "regle": REGLE,
            "choix": "sorties/f04/choix.json", "choix_n": "sorties/f04/choix_n.json"}


def charger_parametres(chemin=None) -> tuple[C.ParamsPortefeuille, dict]:
    """(paramètres du portefeuille, options d'exécution) de F04, lus dans sorties/f04/parametres.json."""
    d = json.loads((chemin or SORTIE / "parametres.json").read_text(encoding="utf-8"))
    pp = replace(C.ParamsPortefeuille(), **d["portefeuille"])
    opts = {k: d[k] for k in ("construction", "famille", "tranches", "tranches_equilibrees", "rendement_total")}
    return pp, opts


def simuler_f04(periode: str, prep: dict | None = None, pc: C.ParamsCouts | None = None, emprunt: dict | None = None,
                lignes: list | None = None, releve: list | None = None) -> tuple[dict, object]:
    """F04 telle que parametres.json la décrit, sur une période."""
    pp, opts = charger_parametres()
    return simuler(opts["famille"], opts["rendement_total"], periode, prep or preparer(periode), pp=pp, pc=pc,
                   emprunt=emprunt, nom=F04, lignes=lignes, releve=releve)


def information_2017_2020() -> pd.DataFrame:
    """Hors règle, après choix_n.json et avant le test : F04 sur 2017-2018, 2019-2020 et regroupés, contre R."""
    choix_committe("choix_n.json")
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("à calculer avant le test")
    lignes = []
    for p in VALIDATION:
        prep = preparer(p)
        res, obj = simuler_f04(p, prep)
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                       "initiales": initiales(res, obj), "annuel": O.annuel(res).assign(ligne=F04, periode=p)},
                      chemin_series(p, F04))
        lignes.append({"periode": p, "ligne": F04, **mesurer(res, obj),
                       "lignes_max": int(res["jour"]["n"].max()), "note": ""})
    res = regrouper(F04)
    lignes.append({"periode": "2017-2020", "ligne": F04, **LC.mesurer(res, res["initiales"]),
                   "lignes_max": int(res["jour"]["n"].max()), "note": ""})
    t = pd.DataFrame(lignes)
    for i, r in t.iterrows():
        ref = regrouper(REFERENCE)["jour"] if r["periode"] == "2017-2020" else \
            lire_pickle(chemin_series(r["periode"], REFERENCE))["jour"]
        jv = res["jour"] if r["periode"] == "2017-2020" else lire_pickle(chemin_series(r["periode"], F04))["jour"]
        for c, x in t_contre(jv, ref).items():
            t.loc[i, c] = x
    O.ecrire_atomique(t, SORTIE / "f04_2017_2020.csv")
    an = [lire_pickle(chemin_series(p, F04))["annuel"] for p in VALIDATION]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "f04_annuel_2017_2020.csv")
    return t


# --- 7. Test : lecture unique ------------------------------------------------------------------------------------------------

def bootstrap_ir(jour: pd.DataFrame, bloc: int = BLOC_BOOTSTRAP, tirages: int = TIRAGES, graine: int = GRAINE) -> dict:
    """IR annualisé des rendements actifs nets, blocs circulaires de `bloc` séances ; centiles 5 et 95."""
    x = (jour["r_net"] - jour["bench"]).to_numpy(dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(graine)
    nb = int(np.ceil(n / bloc))
    xx = np.concatenate([x, x[:bloc]])
    irs = np.empty(tirages)
    pas = np.arange(bloc)
    for i in range(tirages):
        debuts = rng.integers(0, n, size=nb)
        s = xx[(debuts[:, None] + pas[None, :]).ravel()][:n]
        irs[i] = s.mean() / s.std() * np.sqrt(252)
    return {"IR": float(x.mean() / x.std() * np.sqrt(252)), "IR_p05": float(np.percentile(irs, 5)),
            "IR_p95": float(np.percentile(irs, 95)), "IR_moyenne_tirages": float(irs.mean()),
            "part_tirages_negatifs": float((irs < 0).mean()), "tirages": tirages, "bloc_seances": bloc, "graine": graine}


def cycles(rebal: pd.DataFrame, formations: list) -> pd.DataFrame:
    """Rééquilibrages regroupés par cycle (de la formation à la suivante) : rotation et frais des tranches sommés."""
    f = pd.DatetimeIndex(sorted(formations))
    rb = rebal.copy()
    prog = rb["motif"] == "programme"
    rb.loc[prog, "cycle"] = f[np.searchsorted(f, rb.loc[prog, "date"], side="right") - 1]
    agg = rb[prog].groupby("cycle").agg(rotation=("rotation", "sum"), cout_frac=("cout_frac", "sum"),
                                        n_ordres=("n_ordres", "sum")).reset_index().rename(columns={"cycle": "date"})
    agg["motif"] = "programme"
    return pd.concat([agg, rb.loc[~prog, ["date", "motif", "rotation", "cout_frac", "n_ordres"]]],
                     ignore_index=True).sort_values("date", ignore_index=True)


def tableau_9_1(res: dict, releve: list, res_prudent: dict, prep: dict) -> pd.DataFrame:
    """Tableau de la section 9.1 (rapport.tableau) ; rotation par rééquilibrage = par cycle de tranches."""
    forms = [prep["dates"][f] for f in prep["formations"]]
    r = {**res, "rebal": cycles(res["rebal"], forms), "formations": releve}
    return RP.tableau(r, res_prudent)


def livres_quotidiens(lignes: list, nJ: int) -> dict[int, np.ndarray]:
    """{séance t : livre tenu à la clôture de t}, d'après le relevé du moteur (livre de la veille à chaque séance)."""
    out = {}
    for t, idx, w, _ in lignes:
        v = np.zeros(nJ)
        v[idx] = w
        out[t - 1] = v
    return out


def positions_arcana(res: dict, prep: dict, livres: dict) -> pd.DataFrame:
    """Livre de fin de chaque cycle (dernière exécution avant la formation suivante), au format Arcana en dollars."""
    from . import donnees as D
    dates, permnos = prep["dates"], prep["permnos"]
    forms = pd.DatetimeIndex(sorted(dates[f] for f in prep["formations"]))
    rb = res["rebal"]
    ex = pd.DatetimeIndex(rb.loc[rb["motif"] == "programme", "date"])
    fins = pd.Series(ex, index=forms[np.searchsorted(forms, ex, side="right") - 1]).groupby(level=0).max()
    panel = D.panel()[["permno", "eom", "ticker", "company_name"]]
    morceaux = []
    for d in fins:
        t = int(np.searchsorted(dates, d))
        if t not in livres:
            continue
        w = livres[t]
        j = np.flatnonzero(w)
        mois = (d - pd.offsets.MonthEnd(1)).normalize()
        noms = panel[(panel["eom"] <= mois) & panel["permno"].isin(permnos[j])].dropna(subset=["ticker", "company_name"])
        noms = noms.sort_values("eom").groupby("permno").tail(1).set_index("permno")
        p = pd.DataFrame({"permno": permnos[j], "poids": w[j]})
        p["ticker"] = p["permno"].map(noms["ticker"]).fillna(p["permno"].astype(str))
        p["nom"] = p["permno"].map(noms["company_name"]).fillna("")
        nav = float(res["jour"].loc[d, "nav"])
        morceaux.append(pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "Ticker": p["ticker"], "Name": p["nom"],
                                      "Weight": p["poids"].round(8), "Market Value (USD)": (p["poids"] * nav).round(0)}))
    return pd.concat(morceaux, ignore_index=True)


def expo_veille_formation(prep: dict, livres: dict) -> pd.DataFrame:
    """Information hors règle : exposition du livre tenu la veille de chaque formation, mesurée au contexte de f."""
    out = []
    for f, ctx in sorted(prep["formations"].items()):
        if f - 1 not in livres or not (livres[f - 1] != 0).any():
            continue
        e = K.expositions_livre(livres[f - 1], ctx)
        out.append({"formation": prep["dates"][f], **e, "max_beta_styles": max(abs(v) for c, v in e.items() if c != "net")})
    return pd.DataFrame(out)


def ecrire_positions(pos: pd.DataFrame) -> None:
    """Positions Arcana : un fichier par année dans sorties/f04/ (moins de 1 Mo chacun), l'historique entier dans le cache."""
    for vieux in SORTIE.glob("positions_arcana_dollars*.csv"):
        vieux.unlink()
    for annee, g in pos.groupby(pos["Date"].str[:4]):
        g.to_csv(SORTIE / f"positions_arcana_dollars_{annee}.csv", index=False)
    pos[pos["Date"] == pos["Date"].max()].to_csv(SORTIE / "positions_arcana_derniere.csv", index=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    pos.to_csv(CACHE / "positions_arcana_dollars.csv", index=False)


def executer_test_ligne(nom: str) -> dict:
    """Une ligne du test (processus à part) : simulation, mesures, séries ; F04 et R gardent aussi le livre quotidien."""
    t0 = time.time()
    prep = preparer("test")
    lignes, releve = [], []
    d = {"periode": "test", "ligne": nom}
    try:
        if nom == F04:
            res, obj = simuler_f04("test", prep, lignes=lignes, releve=releve)
        else:
            fam, total = LIGNES[nom]
            res, obj = simuler(fam, total, "test", prep, nom=nom, lignes=lignes if nom == REFERENCE else None,
                               releve=releve)
        d.update(mesurer(res, obj), note="")
        garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                 "initiales": initiales(res, obj), "annuel": O.annuel(res).assign(ligne=nom, periode="test")}
        if nom in (F04, REFERENCE):
            livres = livres_quotidiens(lignes, len(prep["permnos"]))
            garde["veille"] = expo_veille_formation(prep, livres)
            garde["bootstrap"] = bootstrap_ir(res["jour"])
        if nom == F04:
            garde["positions"] = positions_arcana(res, prep, livres)
            garde["releve"] = releve
            garde["sejours"] = res["sejours"]
        ecrire_pickle(garde, chemin_series("test", nom))
    except K.Violation as e:
        d["note"] = f"refusé par les contrôles : {e}"
    d["secondes"] = round(time.time() - t0, 1)
    return d


def executer_sensibilite(hyp: str) -> dict:
    """F04 sur le test sous une hypothèse de coûts (même lot que la lecture unique)."""
    impact, ecarts, prudent = SENSIBILITE[hyp]
    pc = replace(C.ParamsCouts(), coef_impact=impact,
                 demi_spread={k: v * ecarts for k, v in C.ParamsCouts().demi_spread.items()})
    res, _ = simuler_f04("test", pc=pc, emprunt=C.EMPRUNT_PRUDENT if prudent else None)
    j = res["jour"]
    ans = len(j) / 252
    s = RP.stats_serie(j["r_net"], j)
    if prudent and impact == 0.5 and ecarts == 1.0:
        ecrire_pickle({"jour": j}, CACHE / "series" / "test_F04_emprunt_prudent.pkl")
    return {"hypothese": hyp, "IR_net": s["ir"], "IR_cash_net": s["sharpe"], "valeur_finale_Md$": s["fin"],
            "trading_%VL_an": 100 * j["cout_trading"].sum() / ans, "emprunt_%VL_an": 100 * j["emprunt"].sum() / ans}


def test() -> pd.DataFrame:
    """Lecture unique du test : R, F03 d'origine, f-051, f-110, F04 ; puis tableau 9.1, coûts, bootstrap, positions."""
    choix_committe("choix.json")
    choix_committe("choix_n.json")
    choix_committe("parametres.json")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    noms = list(LIGNES) + [F04]
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as ex:
        fl = {ex.submit(executer_test_ligne, n): n for n in noms}
        fs = {ex.submit(executer_sensibilite, k): k for k in SENSIBILITE}
        lignes = [fu.result() for fu in fl]
        sens = [fu.result() for fu in fs]
    jours = {n: lire_pickle(chemin_series("test", n))["jour"] if chemin_series("test", n).exists() else None
             for n in noms}
    t = ajouter_t(pd.DataFrame(lignes), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_pickle(chemin_series("test", n))["annuel"] for n in noms if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    O.ecrire_atomique(pd.DataFrame(sens), SORTIE / "sensibilite_couts.csv")
    g, gr = lire_pickle(chemin_series("test", F04)), lire_pickle(chemin_series("test", REFERENCE))
    ecrire_json(SORTIE / "bootstrap_ir.json", {F04: g["bootstrap"], REFERENCE: gr["bootstrap"]})
    pd.concat([g["veille"].assign(ligne=F04), gr["veille"].assign(ligne=REFERENCE)]).to_csv(
        SORTIE / "expo_veille_formation.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    ecrire_positions(g["positions"])
    prep = preparer("test")
    prudent = lire_pickle(CACHE / "series" / "test_F04_emprunt_prudent.pkl")
    tab = tableau_9_1({"jour": g["jour"], "rebal": g["rebal"], "sejours": g["sejours"]}, g["releve"], prudent, prep)
    tab.to_csv(SORTIE / "tableau_9_1.csv", index=False)
    (SORTIE / "tableau_9_1.md").write_text(RP.en_markdown(tab), encoding="utf-8")
    g["jour"].to_csv(SORTIE / "serie_quotidienne.csv", date_format="%Y-%m-%d", float_format="%.8g")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


# --- 8. Contrôles avant la validation -----------------------------------------------------------------------------------------

def controle_moteur() -> dict:
    """2019-2020 : R au moteur à poches = backtest.simuler au rendement total, et retombe sur la branche dividendes."""
    prep = preparer("v1920")
    pp, pc = params(), C.ParamsCouts()
    ref = B.simuler(prep, pp, pc, fin=PERIODES["v1920"][1], rendement_total=True)
    res, _ = simuler("f03", True, "v1920", prep)
    ecart = float(np.max(np.abs(res["jour"]["nav"].to_numpy() / ref["jour"]["nav"].to_numpy() - 1)))
    j = res["jour"]
    ir = RP.stats_serie(j["r_net"], j)["ir"]
    ir_av = RP.stats_serie(j["r_brut"], j)["ir"]
    div = pd.read_csv(C.SORTIES / "dividendes" / "F03_validation.csv").set_index("mode").loc["total"]
    return {"ecart_relatif_VL_max": ecart, "IR_net": ir, "IR_avant_frais": ir_av,
            "IR_net_dividendes": float(div["ir_apres_frais"]), "IR_avant_frais_dividendes": float(div["ir_avant_frais"]),
            "ok": bool(ecart <= 1e-9 and abs(ir - div["ir_apres_frais"]) <= 1e-6
                       and abs(ir_av - div["ir_avant_frais"]) <= 1e-6)}


def controles() -> dict:
    SORTIE.mkdir(parents=True, exist_ok=True)
    res = {"moteur_v1920": controle_moteur(), "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    trace(f"moteur : {res['moteur_v1920']}")
    ecrire_json(SORTIE / "controles.json", res)
    if not res["moteur_v1920"]["ok"]:
        raise SystemExit("contrôle du moteur échoué")
    return res


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "balayer", "information", "test"])
    e = a.parse_args().etape
    {"controles": controles, "valider": valider, "balayer": balayer, "information": information_2017_2020,
     "test": test}[e]()
