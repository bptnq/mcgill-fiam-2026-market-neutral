"""Resimulation des variantes du 24/10 dont la série quotidienne n'a pas été gardée (règle JOURNAL.md 24/10 23:42).

    PYTHONPATH=src uv run python -m kit.part_propre_resim lancer --periodes v1718 v1920 [--familles ...]

Le code de chaque branche (déjà dans main) est appelé tel quel, réglages inchangés. Pour n'écrire que dans
`cache/part_propre/`, ce module redirige à l'import les chemins de `config` (sorties, caches, données externes) vers
un bac à sable `cache/part_propre/env/`, où les entrées en lecture (prévisions, panel, tables EDGAR...) sont des liens
symboliques fichier par fichier. Les séries vont dans `cache/part_propre/series/<période>_<ligne>.pkl`.

Les variantes ont été jugées au rendement de prix, avant la fusion des dividendes : le bac à sable remet
`C.RENDEMENT_TOTAL` à False avant d'importer les moteurs, pour retrouver les IR du registre.
"""
from __future__ import annotations

import os
import pickle
import time
from datetime import datetime
from pathlib import Path

from . import config as C

# --- 1. Bac à sable : à installer avant tout autre import du kit ----------------------------------------------------

PROPRE = C.CACHE / "part_propre"
SERIES = PROPRE / "series"
ENV = PROPRE / "env"
MAIN = C.CACHE.resolve().parent                     # dépôt principal : le lien `cache` du worktree y mène
SORTIES_MAIN, CACHE_MAIN, EXTERNES_MAIN = MAIN / "sorties", MAIN / "cache", MAIN / "donnees_externes"

ENTREES_SORTIES = ["predictions.parquet", "predictions_validation.parquet", "modele_journal.json", "retenue.json",
                   "reglage_retenu.json", "rythmes/variables_recalculees.csv", "validation_2017_2018/modele.json"]
ENTREES_CACHE = ["panel.parquet", "dsf.parquet", "matrice_quotidienne.npz", "rangs.npz", "rangs_cles.parquet",
                 "depots_202.parquet", "validation_2017_2018/predictions_2017_2018.parquet", "rythmes/modeles.pkl"]
ENTREES_EXTERNES = ["edgar/derives", "edgar/submissions.zip", "edgar/companyfacts.zip", "form4/derives",
                    "historique", "arcana"]


def lier(source: Path, cible: Path) -> None:
    """Lien symbolique d'un fichier ; un dossier est recréé et ses fichiers liés un par un (aucune écriture ne
    traverse donc un lien de dossier vers le dépôt principal)."""
    if source.is_dir():
        for f in source.rglob("*"):
            if f.is_file():
                lier(f, cible / f.relative_to(source))
        return
    if not source.exists() or cible.exists() or cible.is_symlink():
        return
    cible.parent.mkdir(parents=True, exist_ok=True)
    cible.symlink_to(source)


def installer() -> None:
    for f in ENTREES_SORTIES:
        lier(SORTIES_MAIN / f, ENV / "sorties" / f)
    for f in ENTREES_CACHE:
        lier(CACHE_MAIN / f, ENV / "cache" / f)
    for f in ENTREES_EXTERNES:
        lier(EXTERNES_MAIN / f, ENV / "externes" / f)
    for f in ("TB3MS.csv", "SPY_daily.csv"):
        lier(C.EXTERNES / f, ENV / "externes" / f)
    C.SORTIES, C.CACHE, C.EXTERNES = ENV / "sorties", ENV / "cache", ENV / "externes"
    C.RENDEMENT_TOTAL = False


installer()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dataclasses import replace  # noqa: E402

from . import backtest as B  # noqa: E402
from . import controles as K  # noqa: E402
from . import optimisation as O  # noqa: E402
from . import validation_2017_2018 as V  # noqa: E402
from .secteur_risque import params_retenue  # noqa: E402

FIN = {"v1718": "2018-12-31", "v1920": "2020-12-31", "test": C.FIN_OOS}
DEBUT = {"v1718": "2017-01-01", "v1920": "2019-01-01", "test": C.DEBUT_OOS}


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def ecrire_pickle(obj, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, chemin)


def chemin_serie(periode: str, ligne: str) -> Path:
    return SERIES / f"{periode}_{ligne}.pkl"


def prep_f03(periode: str) -> dict:
    """Prévisions du kit (2019-2026) ou Ridge de 14:38 (2017-2018), préparées pour `backtest.simuler`."""
    if periode == "v1718":
        return V.prep_periode("v1718")
    return O.prep_periode("validation" if periode == "v1920" else "test")


# --- 2. Familles ----------------------------------------------------------------------------------------------------
# Chaque famille donne (préparation des périodes, simulation d'une ligne, lignes, périodes possibles). La préparation
# (modèle de risque, prévisions, variables) tourne une fois avant les lignes ; tout ce qu'elle écrit va dans le bac.

def couts(ligne: str, periode: str) -> dict:
    """Plafond de volume (session principale, 23:25) : F03 avec `max_jours_adv` à 0,15 ou 0,10, rien d'autre."""
    adv = {"F03": None, "f-140_adv015": 0.15, "f-141_adv010": 0.10}[ligne]
    pp = params_retenue() if adv is None else replace(params_retenue(), max_jours_adv=adv)
    return B.simuler(prep_f03(periode), pp, C.ParamsCouts(), nom=ligne, fin=FIN[periode])


def paquet(ligne: str, periode: str) -> dict:
    """Brut à 200 %, poids par conviction, paquet de 162 variables (branche `paquet-signaux`)."""
    from . import paquet_signaux as PS
    if ligne == "f-003_paquet":
        sig = PS.signaux("validation" if periode == "v1920" else "test")
        prep = B.preparer(sig[["permno", "eom", "paquet"]], "paquet", debut=DEBUT[periode])
    else:
        prep = prep_f03(periode)
    if PS.LIGNES[ligne]["conviction"]:
        prep = {**prep, "formations": {f: {**ctx, "poids_depart": PS.poids_conviction}
                                       for f, ctx in prep["formations"].items()}}
    return B.simuler(prep, PS.params(ligne), C.ParamsCouts(), nom=ligne, fin=FIN[periode])


def preparer_paquet(periode: str) -> None:
    """Surprises EDGAR mensuelles (branche `surprise-edgar`), puis le Ridge à 162 variables du paquet."""
    from . import paquet_signaux as PS
    from . import surprise_edgar as SE
    if not (PS.CACHE / "paquet_test.parquet").exists():
        SE.construire()
        PS.previsions()


def chemin_prep(quoi: str, periode: str) -> Path:
    return PROPRE / "preparation" / f"{quoi}_{periode}.pkl"


def lire_prep(quoi: str, periode: str):
    return pickle.loads(chemin_prep(quoi, periode).read_bytes())


def preparer_optim(periode: str) -> None:
    """Modèle de risque à 17 facteurs et λ de chaque formation (code de 14:10), bêta de 60 mois (code de 14:24)."""
    from . import optimisation_brut as OB
    if chemin_prep("annotation", periode).exists() and chemin_prep("beta60", periode).exists():
        return
    t0 = time.time()
    prep = prep_f03(periode)
    ecrire_pickle(O.annoter(prep, O.params_f03(), C.ParamsCouts()), chemin_prep("annotation", periode))
    ecrire_pickle(OB.betas_60m(prep), chemin_prep("beta60", periode))
    trace(f"optimisation {periode} : modèle de risque de {len(prep['formations'])} formations en "
          f"{time.time() - t0:.0f} s")


LIGNES_OPTIM = {"f-012_mv": ("O", 0.0, None), **{O.nom_kappa(k): ("O", k, None) for k in O.KAPPAS},
                "f-014_mv_vol12": ("O", 8.0, O.VOL_MAX),
                **{f"f-015_mv190_k{k:g}": ("OB", k, False) for k in (1.0, 2.0, 4.0, 8.0)},
                **{f"f-016_mv190_b60_k{k:g}": ("OB", k, True) for k in (1.0, 2.0, 4.0, 8.0)}}


def optim(ligne: str, periode: str) -> dict:
    """f-012 à f-014 (`optimisation-poids`) et f-015, f-016 (`optimisation-brut190`), réglages de leurs branches."""
    from . import optimisation_brut as OB
    code, kappa, opt = LIGNES_OPTIM[ligne]
    prep = prep_f03(periode)
    ann, b60 = lire_prep("annotation", periode), lire_prep("beta60", periode)
    pp, pc = O.params_f03(), C.ParamsCouts()
    forms = {}
    for f, ctx in prep["formations"].items():
        c = {**ctx, "risque": ann[f]}
        if code == "O":
            def cible(ctx_, w_, nav_, pp_, m_, _k=kappa, _v=opt):
                return O.cibles_optimisees(ctx_, w_, nav_, pp_, m_, kappa=_k, vol_max=_v, pc=pc)
        else:
            def cible(ctx_, w_, nav_, pp_, m_, _k=kappa, _b=b60[f] if opt else None):
                return OB.cibles_brut190(ctx_, w_, nav_, pp_, m_, kappa=_k, b60=_b, pc=pc)
        c["cibles"] = cible
        forms[f] = c
    return B.simuler({**prep, "formations": forms}, pp, pc, nom=ligne, fin=FIN[periode])


def preparer_v2(periode: str) -> None:
    """Annotation de la branche (17 facteurs, modèle statistique, λ), puis les entrées de l'étage 2 : F03 et f-015."""
    from . import optimisation_v2 as OV2
    OV2.annoter(periode, ouvriers=6)
    for b in LIGNES_V2_ETAGE1:
        if not OV2.chemin_series(periode, b).exists():
            r = OV2.executer_ligne(periode, b)
            trace(f"optimisation v2 {periode} : entrée {b} {r.get('note') or 'ok'} ({r['secondes']} s)")


LIGNES_V2_ETAGE1 = ["F03", "f-015_mv190_k2", "f-015_mv190_k4", "f-015_mv190_k8"]


def v2(ligne: str, periode: str) -> dict:
    """f-017 à f-020 (`optimisation-v2`) : le code de la branche simule et garde ses séries dans le bac."""
    from . import optimisation_v2 as OV2
    r = OV2.executer_ligne(periode, ligne)
    if r.get("note"):
        raise K.Violation(r["note"])
    return pickle.loads(OV2.chemin_series(periode, ligne).read_bytes())


def preparer_ridge(periode: str) -> None:
    from . import variantes_ridge as VR
    VR.predire("test" if periode == "test" else "validation")


def ridge(ligne: str, periode: str) -> dict:
    """f-021 à f-027 (`variantes-ridge`) : prévisions de la ligne, construction F03."""
    from . import variantes_ridge as VR
    pred = pd.read_parquet(VR.chemin_pred(periode, ligne))[["permno", "eom", "ridge"]]
    prep = B.preparer(pred, "ridge", debut=VR.PERIODES[periode][0])
    return B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=VR.PERIODES[periode][1])


def preparer_ear(periode: str) -> None:
    from . import reaction_resultats as RR
    RR.construire_variables()
    RR.predire("test" if periode == "test" else "validation")


def ear(ligne: str, periode: str) -> dict:
    """f-028 à f-030 (`reaction-resultats`)."""
    from . import reaction_resultats as RR
    prep = B.preparer(RR.signal(periode, ligne), "ridge", debut=RR.PERIODES[periode][0])
    if RR.LIGNES[ligne] == "departage":
        prep = RR.avec_departage(prep)
    return B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=RR.PERIODES[periode][1])


def preparer_rythmes(periode: str) -> None:
    from . import rythmes as RY
    RY.scores_periode(periode, ouvriers=6)


def rythmes(ligne: str, periode: str) -> dict:
    """f-040 à f-045 (`rythmes-rebalancement`), moteur à poches au rendement de prix."""
    from . import moteur_rythmes as MR
    from . import rythmes as RY
    bs = RY.base()
    prep = RY.preparer_periode(periode, bs)
    scores = RY.lire_pickle(RY.chemin_scores(periode)) if RY.LIGNES[ligne][0] != "f03" else None
    poches = RY.poches_ligne(ligne, periode, bs, prep, scores)
    return MR.simuler(prep, poches, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=RY.PERIODES[periode][1],
                      rendement_total=False)


def form4(ligne: str, periode: str) -> dict:
    """f-001 et f-002 (`inities-form4`) ; 2019-2020 et test seulement (pas de formulaires 4 avant 2017)."""
    from . import form4 as F4
    prep = prep_f03(periode)
    F4.annoter(prep, F4.transactions(), params_retenue())
    return F4.simuler(prep, ligne, FIN[periode])


TOUTES = ("v1718", "v1920", "test")
FAMILLES = {
    "couts": (None, couts, ["F03", "f-140_adv015", "f-141_adv010"], TOUTES),
    "paquet": (None, paquet, ["f-004_brut200", "f-005_conviction"], TOUTES),
    "paquet3": (preparer_paquet, paquet, ["f-003_paquet"], ("v1920", "test")),
    "optim": (preparer_optim, optim, list(LIGNES_OPTIM), TOUTES),
    "v2": (preparer_v2, v2, [f"f-017_stat{n}_k{k}" for n in (10, 20) for k in (2, 4, 8)]
           + [f"f-018_melange_k{k}" for k in (2, 4, 8)]
           + [f"f-019_ancre{a}_k{k}" for a in (25, 50, 75) for k in (2, 8)]
           + [f"f-020_rang_k{k}" for k in (2, 4, 8)], TOUTES),
    "ridge": (preparer_ridge, ridge, ["f-021_cible_rang", "f-022_poids_cap", "f-023_fenetre5", "f-024_mensuel",
                                      "f-025_8k", "f-026_secteur_ajout", "f-026_secteur_seul", "f-027_rang_cap"],
              TOUTES),
    "ear": (preparer_ear, ear, ["f-028_ear_ridge", "f-029_ear_departage", "f-030_ear_rang25"], TOUTES),
    "rythmes": (preparer_rythmes, rythmes, ["f-040_hebdo", "f-041_bihebdo", "f-042_mimois", "f-043_bande25",
                                            "f-043_bande50", "f-043_bande100", "f-044_evenements",
                                            "f-045_deux_demi"], TOUTES),
    "form4": (None, form4, ["f-001_departage", "f-002_score"], ("v1920", "test")),
}


# --- 3. Exécution ---------------------------------------------------------------------------------------------------

def executer(famille: str, ligne: str, periode: str) -> dict:
    """Une ligne d'une période : simulation, série gardée (jour, rebal, formations) ; un refus du code est noté."""
    t0 = time.time()
    f = chemin_serie(periode, ligne)
    if f.exists():
        return {"famille": famille, "ligne": ligne, "periode": periode, "note": "déjà en cache", "secondes": 0.0}
    fn = FAMILLES[famille][1]
    out = {"famille": famille, "ligne": ligne, "periode": periode, "note": ""}
    try:
        res = fn(ligne, periode)
        fs = [{k: v for k, v in x.items() if np.isscalar(v) or isinstance(v, (str, pd.Timestamp))}
              for x in res.get("formations", [])]
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": fs,
                       "famille": famille, "ligne": ligne, "periode": periode}, f)
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
        ecrire_pickle({"refus": str(e), "famille": famille, "ligne": ligne, "periode": periode}, f)
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(familles: list[str], periodes: list[str], ouvriers: int) -> None:
    """Préparation de chaque période d'une famille, puis ses lignes en parallèle (processus « spawn » : chacun
    réinstalle le bac à sable en important ce module)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    travaux = []
    for fa in familles:
        prep_fn, _, lignes, possibles = FAMILLES[fa]
        pers = [p for p in periodes if p in possibles]
        a_faire = [(fa, li, pe) for pe in pers for li in lignes if not chemin_serie(pe, li).exists()]
        if prep_fn is not None:
            for pe in sorted({pe for _, _, pe in a_faire}):
                t0 = time.time()
                prep_fn(pe)
                trace(f"{fa} {pe} : préparation en {time.time() - t0:.0f} s")
        travaux += a_faire
    trace(f"{len(travaux)} simulations, {ouvriers} processus")
    if not travaux:
        return
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(travaux)), mp_context=get_context("spawn")) as ex:
        futurs = {ex.submit(executer, *t): t for t in travaux}
        for fu in as_completed(futurs):
            try:
                r = fu.result()
                trace(f"{r['periode']} {r['ligne']} : {r['note'] or 'ok'} ({r['secondes']} s)")
            except Exception as e:  # une ligne en échec ne doit pas arrêter les autres
                trace(f"{futurs[fu]} : ÉCHEC {type(e).__name__} : {e}")


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["lancer"])
    a.add_argument("--familles", nargs="+", default=list(FAMILLES))
    a.add_argument("--periodes", nargs="+", default=["v1718", "v1920"])
    a.add_argument("--ouvriers", type=int, default=6)
    x = a.parse_args()
    lancer(x.familles, x.periodes, x.ouvriers)
