"""Seconde validation sur 2017-2018 (règle du 24/10, 14:35, et choix de mise en œuvre de 14:38, dans JOURNAL.md,
écrits avant tout calcul).

    PYTHONPATH=src uv run python -m kit.validation_2017_2018 predire    # Ridge de 2017 et de 2018
    PYTHONPATH=src uv run python -m kit.validation_2017_2018 calculer   # 2017-2018, 2019-2020, regroupement, choix.json

Candidats figés par la règle : F03, f-015 à κ = 2, 4 et 8, f-016 à κ = 8. Le choix se fait sur 2017-2020 regroupés.
Ce module ne lit ni les prévisions ni les rendements de la période de test 2021-2026.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import modele as M
from . import optimisation as O
from . import optimisation_brut as OB

SORTIE = C.SORTIES / "validation_2017_2018"
CACHE = C.CACHE / "validation_2017_2018"
ANNEES = (2017, 2018)
ANNEE_PENALITE = 2021
PERIODES = {"v1718": ("2017-01-01", "2018-12-31"), "v1920": ("2019-01-01", "2020-12-31")}
CANDIDATS = {"f-015_mv190_k2": (2.0, False), "f-015_mv190_k4": (4.0, False), "f-015_mv190_k8": (8.0, False),
             "f-016_mv190_b60_k8": (8.0, True)}
LIGNES = {O.REFERENCE: (None, False), **CANDIDATS}
TOL_REPRISE = 0.005          # écart toléré sur l'IR net de 2019-2020 recalculé (choix de 14:38, point 1)
REPRISE = C.SORTIES / "optimisation_brut" / "validation.csv"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Ridge de 2017 et de 2018 -------------------------------------------------------------------------------------

def penalite(journal=None) -> float:
    """Pénalité du Ridge retenue pour l'année de test 2021, lue dans sorties/modele_journal.json."""
    j = journal if journal is not None else json.loads((C.SORTIES / "modele_journal.json").read_text(encoding="utf-8"))
    return float(next(x["alpha_ridge"] for x in j if int(x["annee_test"]) == ANNEE_PENALITE))


def ridge_annee(cles: pd.DataFrame, X: np.ndarray, annee: int, alpha: float) -> tuple[pd.DataFrame, dict]:
    """Ridge entraîné sur les mois cibles 2015-02 à (annee-1)-12 ; prévisions de toutes les lignes ciblant `annee`."""
    mois_cible = (cles["eom"] + pd.offsets.MonthEnd(1)).to_numpy()
    cible = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    fin_train = np.datetime64(f"{annee - 1}-12-31")
    tr = (mois_cible >= np.datetime64(C.PREMIER_MOIS_CIBLE)) & (mois_cible <= fin_train) & ~np.isnan(cible)
    pr = (mois_cible >= np.datetime64(f"{annee}-01-01")) & (mois_cible <= np.datetime64(f"{annee}-12-31"))
    if not tr.any() or not pr.any():
        raise ValueError(f"{annee} : aucune ligne d'entraînement ou de prévision")
    if mois_cible[tr].max() >= cles["eom"].to_numpy()[pr].min() + np.timedelta64(1, "D"):
        raise K.Violation(f"{annee} : une cible d'entraînement est réalisée après la première prévision")
    mu = X[tr].mean(axis=0, dtype=np.float64)
    sd = X[tr].std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xtr = ((X[tr] - mu) / sd).astype(np.float32)
    Xpr = ((X[pr] - mu) / sd).astype(np.float32)
    ytr = cible[tr]
    ymoy = ytr.mean()
    G, Xy = M._gram(Xtr, ytr - ymoy)
    vp, V = np.linalg.eigh(G)
    b = V @ ((V.T @ Xy) / (vp + alpha))
    out = cles.loc[pr, ["permno", "eom", "date", "ret_exc_lead1m"]].copy()
    out["mois_cible"] = mois_cible[pr]
    out["ridge"] = Xpr @ b.astype(np.float32) + ymoy
    info = {"annee": annee, "alpha_ridge": alpha, "n_train": int(tr.sum()), "n_prevision": int(pr.sum()),
            "derniere_cible_train": str(pd.Timestamp(mois_cible[tr].max()).date()),
            "premier_eom_prevision": str(pd.Timestamp(cles["eom"].to_numpy()[pr].min()).date())}
    return out, info


def ic_rang(pred: pd.DataFrame) -> dict:
    """IC de rang moyen par mois cible (rendements réalisés de l'année prévue), et sa statistique t."""
    p = pred.dropna(subset=["ret_exc_lead1m"])
    ic = p.groupby("mois_cible")[["ridge", "ret_exc_lead1m"]].apply(
        lambda g: g["ridge"].rank().corr(g["ret_exc_lead1m"].rank()))
    return {"ic_rang_moyen": float(ic.mean()), "ic_t": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
            "mois": int(len(ic))}


def chemin_predictions():
    return CACHE / "predictions_2017_2018.parquet"


def predire() -> pd.DataFrame:
    """Prévisions 2017 et 2018 (cache, hors git) et journal du modèle dans sorties/validation_2017_2018/modele.json."""
    f = chemin_predictions()
    if f.exists():
        return pd.read_parquet(f)
    cles, X, _ = M.rangs_mensuels()
    alpha = penalite()
    morceaux, journal = [], []
    for annee in ANNEES:
        t0 = time.time()
        p, info = ridge_annee(cles, X, annee, alpha)
        info.update(ic_rang(p), secondes=round(time.time() - t0, 1))
        morceaux.append(p)
        journal.append(info)
        trace(f"Ridge {annee} : {info['n_train']:,} lignes d'entraînement, IC de rang {info['ic_rang_moyen']:.4f}")
    pred = pd.concat(morceaux, ignore_index=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    pred.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    SORTIE.mkdir(parents=True, exist_ok=True)
    ecrire_json(SORTIE / "modele.json", journal)
    return pred


# --- 2. Préparation, modèle de risque, bêta de 60 mois ----------------------------------------------------------------

def prep_periode(periode: str) -> dict:
    if periode == "v1920":
        return O.prep_periode("validation")
    pred = pd.read_parquet(chemin_predictions())[["permno", "eom", "ridge"]]
    return B.preparer(pred, "ridge", debut=PERIODES[periode][0])


def chemin_cache(periode: str, quoi: str):
    return CACHE / f"{quoi}_{periode}.pkl"


def ecrire_pickle(obj, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, chemin)


def lire_pickle(chemin):
    return pickle.loads(chemin.read_bytes())


def ecrire_json(chemin, obj) -> None:
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, chemin)


def preparer_periode(periode: str) -> None:
    """Modèle de risque et λ de chaque formation (code de 14:10), bêta de 60 mois (code de 14:24)."""
    f_a, f_b = chemin_cache(periode, "annotation"), chemin_cache(periode, "beta60")
    if f_a.exists() and f_b.exists():
        return
    t0 = time.time()
    prep = prep_periode(periode)
    ann = O.annoter(prep, O.params_f03(), C.ParamsCouts())
    ecrire_pickle(ann, f_a)
    ecrire_pickle(OB.betas_60m(prep), f_b)
    lam = [a["lambda"] for a in ann.values()]
    trace(f"{periode} : modèle de risque et λ de {len(ann)} formations en {time.time() - t0:.0f} s "
          f"(λ médian {np.median(lam):.3g}, de {min(lam):.3g} à {max(lam):.3g})")


# --- 3. Simulation d'une ligne ---------------------------------------------------------------------------------------

CHAMPS_FORMATION = ("date", "n", "passe", "lambda", "initiale", "vol_ex_ante", "vol_historique", "beta60_livre")


def executer_ligne(periode: str, ligne: str, kappa: float | None, avec_b60: bool) -> dict:
    """Une ligne d'une période, dans un processus à part, comme optimisation_brut.executer_ligne ; séries gardées."""
    t0 = time.time()
    prep = prep_periode(periode)
    ann, b60 = lire_pickle(chemin_cache(periode, "annotation")), lire_pickle(chemin_cache(periode, "beta60"))
    pp, pc = O.params_f03(), C.ParamsCouts()
    forms = {}
    for f, ctx in prep["formations"].items():
        c = {**ctx, "risque": ann[f]}
        if kappa is not None:
            def cible(ctx_, w_, nav_, pp_, m_, _k=kappa, _b=b60[f] if avec_b60 else None):
                return OB.cibles_brut190(ctx_, w_, nav_, pp_, m_, kappa=_k, b60=_b, pc=pc)
            c["cibles"] = cible
        forms[f] = c
    prep = {**prep, "formations": forms}
    out = {"periode": periode, "ligne": ligne, "kappa": kappa, "beta60": avec_b60,
           "statut": "référence" if kappa is None else "candidat"}
    try:
        res = B.simuler(prep, pp, pc, nom=ligne, fin=PERIODES[periode][1])
        OB.annoter_livres(res, prep, ann, b60)
        out.update(OB.mesurer(res, ligne), note="")
        series = {"jour": res["jour"], "rebal": res["rebal"],
                  "formations": [{k: x.get(k) for k in CHAMPS_FORMATION if k in x} for x in res["formations"]],
                  "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}
        ecrire_pickle(series, CACHE / "series" / f"{periode}_{ligne}.pkl")
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 5) -> pd.DataFrame:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/…/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in PERIODES}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    with ProcessPoolExecutor(max_workers=min(ouvriers, max(1, len(a_faire))), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer_ligne, p, n, *LIGNES[n]) for p, n in a_faire]
        for fu in futurs:
            r = fu.result()
            p = r["periode"]
            tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
            O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
            trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                  f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


# --- 4. Regroupement 2017-2020, reprise de 2019-2020, choix ----------------------------------------------------------

def regrouper_series(a: dict, b: dict) -> dict:
    """Séries de deux périodes bout à bout : rebal sans la construction initiale de la seconde, formations jointes."""
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    return {"jour": pd.concat([a["jour"], b["jour"]]),
            "rebal": pd.concat([a["rebal"], b["rebal"].iloc[1:]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"])}


def mesurer_regroupe(ligne: str, notes: dict) -> dict:
    out = {"periode": "2017-2020", "ligne": ligne, "kappa": LIGNES[ligne][0], "beta60": LIGNES[ligne][1],
           "statut": "référence" if LIGNES[ligne][0] is None else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out
    a, b = (lire_pickle(CACHE / "series" / f"{p}_{ligne}.pkl") for p in PERIODES)
    res = regrouper_series(a, b)
    out.update(OB.mesurer(res, ligne), note="")
    out["formations"] = len(res["formations"])
    return out


def verifier_reprise(v1920: pd.DataFrame) -> dict:
    """2019-2020 recalculé redonne l'IR net de sorties/optimisation_brut/validation.csv à TOL_REPRISE près."""
    ref = pd.read_csv(REPRISE).set_index("ligne")
    t = v1920.set_index("ligne")
    ecarts = {n: float(t.loc[n, "IR_net"] - ref.loc[n, "IR_net"]) for n in LIGNES}
    pire = max(abs(x) for x in ecarts.values())
    if not pire <= TOL_REPRISE:
        raise SystemExit(f"2019-2020 recalculé s'écarte de {pire:.4f} d'IR net de la validation de 14:24 : arrêt")
    return ecarts


def calculer() -> dict:
    if not chemin_predictions().exists():
        predire()
    for p in PERIODES:
        preparer_periode(p)
    tables = lancer([(p, n) for p in PERIODES for n in LIGNES])
    ecarts = verifier_reprise(tables["v1920"])
    trace(f"reprise 2019-2020 : écarts d'IR net {ecarts}")
    notes = {n: {p: tables[p].set_index("ligne").loc[n, "note"] for p in PERIODES} for n in LIGNES}
    reg = pd.DataFrame([mesurer_regroupe(n, notes[n]) for n in LIGNES])
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(CACHE / "series" / f"{p}_{n}.pkl")["annuel"] for p in PERIODES for n in LIGNES
          if (CACHE / "series" / f"{p}_{n}.pkl").exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel.csv")
    choix = O.choisir(reg, list(CANDIDATS))
    choix.update(
        regle="JOURNAL.md, règle d'une seconde validation, 24/10 14:35 ; mise en œuvre 24/10 14:38",
        periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, séries jointes)",
        ecrit_le=datetime.now().isoformat(timespec="seconds"), empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
        reprise_2019_2020_ecarts_IR_net=ecarts, test_2021_2026="ni recalculé ni relu",
        config_py="inchangé ; si une ligne est retenue, elle devient F04 candidat et le branchement revient à la "
                  "coordination")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur candidat éligible : {choix['meilleur_candidat']})")
    return choix


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["predire", "calculer"])
    e = a.parse_args().etape
    {"predire": predire, "calculer": calculer}[e]()
