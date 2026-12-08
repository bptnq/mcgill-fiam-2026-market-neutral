"""Optimisation moyenne-variance à brut imposé de 190 % (règle du 24/10, 14:24, dans JOURNAL.md, écrite et committée
avant tout calcul).

    PYTHONPATH=src uv run python -m kit.optimisation_brut validation   # F03 et huit lignes ; choix.json
    PYTHONPATH=src uv run python -m kit.optimisation_brut test         # refuse sans choix.json ; une seule lecture
    PYTHONPATH=src uv run python -m kit.optimisation_brut glissante    # information hors règle, après le test

Le problème de `kit.optimisation` (règle de 14:10) avec deux changements : brut = 190 % (égalité) au lieu de ≤ 190 %
(f-015), et en plus un bêta de 60 mois du livre nul (f-016). La volatilité ex ante historique (252 séances jusqu'à la
formation) est mesurée à côté de celle du modèle ; elle ne touche pas aux poids.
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
from . import optimisation as O
from . import portefeuille as PF
from .attribution import CLIP_RENDEMENT

SORTIE = C.SORTIES / "optimisation_brut"
CACHE = C.CACHE / "optimisation_brut"
KAPPAS = (1.0, 2.0, 4.0, 8.0)
FAMILLES = {"f-015_mv190": False, "f-016_mv190_b60": True}
REFERENCE = O.REFERENCE


def nom_ligne(famille: str, k: float) -> str:
    return f"{famille}_k{k:g}"


LIGNES = {nom_ligne(f, k): (k, b60) for f, b60 in FAMILLES.items() for k in KAPPAS}


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Bêta de 60 mois, connu à la formation ------------------------------------------------------------------------

def betas_60m(prep: dict) -> dict:
    """{formation: bêta de 60 mois rétréci vers 1 (2/3 b + 1/3)} ; manquant : bêta ex ante de 252 séances, puis 1."""
    dates, permnos = prep["dates"], prep["permnos"]
    j_de = {int(x): i for i, x in enumerate(permnos)}
    p = D.panel()[["permno", "eom", "date", "beta_60m"]]
    p = p[p["permno"].isin(j_de)]
    out = {}
    for eom, g in p.groupby("eom"):
        f = int(np.searchsorted(dates, eom, side="right"))
        if f not in prep["formations"]:
            continue
        K.verifier_information(g["date"], dates[f], f"beta_60m {eom:%Y-%m}")
        b = np.full(len(permnos), np.nan)
        b[g["permno"].map(j_de).to_numpy()] = g["beta_60m"].to_numpy()
        b = 2.0 / 3.0 * b + 1.0 / 3.0
        repli = np.nan_to_num(prep["formations"][f]["beta_ex_ante"], nan=1.0)
        out[f] = np.where(np.isnan(b), repli, b)
    manque = set(prep["formations"]) - set(out)
    if manque:
        raise ValueError(f"beta_60m absent pour {len(manque)} formations")
    return out


def chemin_b60(periode: str):
    return CACHE / f"beta60_{periode}.pkl"


def preparer_b60(periode: str) -> None:
    f_b = chemin_b60(periode)
    if f_b.exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    out = betas_60m(O.prep_periode(periode))
    tmp = f_b.with_name(f_b.name + ".tmp")
    tmp.write_bytes(pickle.dumps(out))
    os.replace(tmp, f_b)


# --- 2. Cibles --------------------------------------------------------------------------------------------------------

def cibles_brut190(ctx, w_actuel, nav, pp, m=C.MANDAT, *, kappa: float, b60: np.ndarray | None,
                   pc: C.ParamsCouts):
    """Poids cibles à brut = 190 % ; b60 donné : bêta de 60 mois du livre nul en plus ; passe 3 : cible de F03."""
    rm = ctx["risque"]
    s = O.signal_neutre(ctx)
    el, es = O.eligibles(ctx, s, nav, pp, m)
    longs, shorts = O.preselection(s, el, es, w_actuel)
    d = O.donnees_probleme(ctx, s, rm, O.alpha(ctx, s, rm), longs, shorts, nav, w_actuel, pc, m)
    if b60 is not None:
        d["A"] = np.vstack([d["A"], b60[d["idx"]]])
    initiale = not (w_actuel != 0).any()          # complément de 14:11 : construction initiale à κ = 0
    x, passe = O.resoudre(d, 0.0 if initiale else kappa, None, rm["lambda"], brut_egal=True)
    if x is None:
        sans = {k: v for k, v in ctx.items() if k != "cibles"}
        w, info = PF.cibles(sans, w_actuel, nav, pp, m)
    else:
        x = d["sens"] * np.clip(d["sens"] * x, 0.0, d["cap"])
        x[np.abs(x) < O.SEUIL_ZERO] = 0.0
        w = np.zeros(len(s))
        w[d["idx"]] = x
        b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
        info = {"n_elig_long": int(el.sum()), "n_elig_short": int(es.sum()),
                "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
                "jambe_long": float(w[w > 0].sum()), "jambe_short": float(-w[w < 0].sum()),
                "beta_ex_ante_livre": float(w @ b)}
    info.update({"passe": passe, "lambda": rm["lambda"], "initiale": initiale})
    return w, info


# --- 3. Mesures sur les livres de chaque formation -------------------------------------------------------------------

def vol_historique(w: np.ndarray, R: np.ndarray, f: int) -> float:
    """Écart type annualisé du rendement du livre w sur les séances f-251 à f (écrêté à ±30 %, absent = 0)."""
    tenu = np.flatnonzero(w)
    a = max(0, f - O.FENETRE + 1)
    r = np.clip(np.nan_to_num(R[a:f + 1][:, tenu].astype(np.float64)), -CLIP_RENDEMENT, CLIP_RENDEMENT)
    return float(np.std(r @ w[tenu], ddof=1) * np.sqrt(252))


def annoter_livres(res: dict, prep: dict, ann: dict, b60: dict) -> None:
    """Ajoute à chaque formation la volatilité du modèle, la volatilité historique et le bêta de 60 mois du livre."""
    pos = res["positions"]
    f_de = {prep["dates"][f]: f for f in prep["formations"]}
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    for x in res["formations"]:
        f = f_de[x["date"]]
        p = pos[pos["date"] == x["date"]]
        w = np.zeros(len(prep["permnos"]))
        w[p["permno"].map(j_de).to_numpy()] = p["poids"].to_numpy()
        x["vol_ex_ante"] = O.vol_ex_ante(w, ann[f])
        x["vol_historique"] = vol_historique(w, prep["R"], f)
        x["beta60_livre"] = float(w @ b60[f])


def mesurer(res: dict, nom: str) -> dict:
    out = O.mesurer(res, nom)
    fs = res["formations"]
    out.pop("part_vol_mord", None)
    out["vol_historique_moy_%"] = 100 * float(np.mean([x["vol_historique"] for x in fs]))
    out["beta60_livre_moy"] = float(np.mean([x["beta60_livre"] for x in fs]))
    out["realisee_sur_modele"] = out["vol_livre_%"] / out["vol_ex_ante_moy_%"]
    out["realisee_sur_historique"] = out["vol_livre_%"] / out["vol_historique_moy_%"]
    return out


def garder_series(res: dict, periode: str, ligne: str) -> None:
    d = CACHE / "series"
    d.mkdir(parents=True, exist_ok=True)
    res["jour"][["r_net", "r_brut", "rf", "bench", "spx", "cout_trading", "emprunt", "nav", "brut", "n"]].to_parquet(
        d / f"jour_{periode}_{ligne}.parquet")
    res["rebal"].to_parquet(d / f"rebal_{periode}_{ligne}.parquet", index=False)


def executer_ligne(periode: str, ligne: str, kappa: float | None, avec_b60: bool) -> tuple[dict, list]:
    """Une ligne d'une période, dans un processus à part : simulation, mesures, séries, année par année."""
    t0 = time.time()
    prep = O.prep_periode(periode)
    ann = pickle.loads(O.chemin_annotation(periode).read_bytes())
    b60 = pickle.loads(chemin_b60(periode).read_bytes())
    pp, pc = O.params_f03(), C.ParamsCouts()
    forms = {}
    for f, ctx in prep["formations"].items():
        c = {**ctx, "risque": ann[f]}
        if kappa is not None:
            def cible(ctx_, w_, nav_, pp_, m_, _k=kappa, _b=b60[f] if avec_b60 else None):
                return cibles_brut190(ctx_, w_, nav_, pp_, m_, kappa=_k, b60=_b, pc=pc)
            c["cibles"] = cible
        forms[f] = c
    prep = {**prep, "formations": forms}
    ligne_out = {"periode": periode, "ligne": ligne, "kappa": kappa, "beta60": avec_b60,
                 "statut": "référence" if kappa is None else "candidat"}
    an = []
    try:
        res = B.simuler(prep, pp, pc, nom=ligne, fin=O.PERIODES[periode][1])
        annoter_livres(res, prep, ann, b60)
        ligne_out.update(mesurer(res, ligne), note="")
        garder_series(res, periode, ligne)
        if periode == "test":
            an = O.annuel(res).assign(ligne=ligne).to_dict("records")
    except K.Violation as e:
        ligne_out["note"] = f"refusé par les contrôles : {e}"
    ligne_out["secondes"] = round(time.time() - t0, 1)
    return ligne_out, an


def lancer(periode: str, lignes: dict) -> pd.DataFrame:
    """Lignes {nom: (κ, avec_b60)} en parallèle ; chaque ligne finie est ajoutée au CSV de la période."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    O.preparer_annotation(periode)
    preparer_b60(periode)
    ann = pickle.loads(O.chemin_annotation(periode).read_bytes())
    trace(f"{periode} : λ médian {np.median([a['lambda'] for a in ann.values()]):.3g} sur {len(ann)} formations")
    chemin = SORTIE / f"{periode}.csv"
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame(columns=["periode", "ligne"])
    a_faire = {n: v for n, v in lignes.items() if not (t["ligne"] == n).any()}
    f_an = SORTIE / "test_annuel.csv"
    an = pd.read_csv(f_an) if f_an.exists() else pd.DataFrame()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    with ProcessPoolExecutor(max_workers=min(9, max(1, len(a_faire))), mp_context=get_context("spawn")) as ex:
        futurs = {ex.submit(executer_ligne, periode, n, k, b): n for n, (k, b) in a_faire.items()}
        for fu in futurs:
            ligne, lignes_an = fu.result()
            t = pd.concat([t, pd.DataFrame([ligne])], ignore_index=True)
            O.ecrire_atomique(t, chemin)
            if lignes_an:
                an = pd.concat([an, pd.DataFrame(lignes_an)], ignore_index=True)
                O.ecrire_atomique(an, f_an)
            trace(f"{periode} {ligne['ligne']} : IR net {ligne.get('IR_net', np.nan):.3f}, rotation "
                  f"{ligne.get('rotation_9.3_%/an', np.nan):.0f} %, {ligne['note']} ({ligne['secondes']} s)")
    return t


def toutes_les_lignes() -> dict:
    return {REFERENCE: (None, False), **LIGNES}


# --- 4. Choix, test, glissante ---------------------------------------------------------------------------------------

def choisir(v: pd.DataFrame) -> dict:
    """Meilleure IR nette parmi les huit lignes qui passent ; elle remplace F03 si elle la bat d'au moins 0,10."""
    choix = O.choisir(v, list(LIGNES))
    t = v.set_index("ligne")
    par_famille = {}
    for fam in FAMILLES:
        passent = [n for n in LIGNES if n.startswith(fam + "_k") and n in t.index and O.passe_filtres(t.loc[n])]
        par_famille[fam] = max(passent, key=lambda n: float(t.loc[n, "IR_net"])) if passent else None
    choix["meilleur_par_famille"] = par_famille
    return choix


def validation() -> dict:
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    v = lancer("validation", toutes_les_lignes())
    choix = choisir(v)
    choix.update(regle="JOURNAL.md, optimisation à brut imposé de 190 %, 24/10 14:24",
                 periode_de_choix="validation 2019-01 à 2020-12", ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_validation=O.empreinte(SORTIE / "validation.csv"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def verifier_choix() -> dict:
    """choix.json suit la règle recalculée sur validation.csv, qui n'a pas changé, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != O.empreinte(SORTIE / "validation.csv"):
        raise AssertionError("validation.csv a changé depuis le choix")
    if choisir(pd.read_csv(SORTIE / "validation.csv"))["ligne"] != choix["ligne"]:
        raise AssertionError("la règle recalculée ne donne pas la ligne de choix.json")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
        if not (h["lu_le"] >= choix["ecrit_le"] and h["choix_ecrit_le"] == choix["ecrit_le"]):
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


def test() -> pd.DataFrame:
    if not (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json absent : la validation d'abord")
    choix = verifier_choix()
    O.preparer_annotation("test")
    preparer_b60("test")
    f_h = SORTIE / "test_horodatage.json"
    if not f_h.exists():
        f_h.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                   "choix_ecrit_le": choix["ecrit_le"], "ligne_choisie": choix["ligne"]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    return lancer("test", toutes_les_lignes())


def glissante() -> dict:
    return O.glissante(sortie=SORTIE, cache=CACHE)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["validation", "test", "glissante"])
    e = a.parse_args().etape
    {"validation": validation, "test": test, "glissante": glissante}[e]()
