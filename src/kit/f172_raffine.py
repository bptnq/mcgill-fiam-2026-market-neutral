"""Rotation de f-172 : trois variantes (règle du 25/10, 01:40, JOURNAL.md, commit 2e30736).

    PYTHONPATH=src uv run python -m kit.f172_raffine controles             # point dans le temps des colonnes lissées
    PYTHONPATH=src uv run python -m kit.f172_raffine valider               # F04, f-172, puis f-180 à f-182, 2017-2020
    PYTHONPATH=src uv run python -m kit.f172_raffine test --lecture Txx    # refuse sans choix.json committé

f-180 : expositions estimées de f-172 lissées sur les séances f, f - 21 et f - 42 (poids 4/7, 2/7, 1/7 sur les dates
où le titre a 63 séances, renormalisés ; zéro sans 63 séances à f). f-181 : visée des colonnes Arcana aux trois quarts
de l'exposition du livre pondéré comme F04 (part neutralisée 0,25). f-182 : Quality et Growth seuls, à moitié.
Le reste est la construction de f-172 (kit.expositions_arcana, inchangé). f-172 est recalculée comme ligne de
comparaison et n'est pas candidate. Les étapes `controles` et `valider` ne lisent ni rendement ni cible postérieurs
à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import config as C
from . import controles as K
from . import expositions_arcana as EA
from . import f04 as F4
from . import f04_neutralite as FN
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import rythmes as RY

SORTIE = C.SORTIES / "f172_raffine"
CACHE = C.CACHE / "f172_raffine"
PERIODES, VALIDATION = F4.PERIODES, F4.VALIDATION
REGLE = "JOURNAL.md, rotation de f-172, 25/10 01:40 (commit 2e30736)"
REFERENCE = "F04"
COMPARAISON = "f-172_arcana_moitie"
DECALAGES = (0, 21, 42)                 # séances avant la formation
POIDS_LISSAGE = (4.0, 2.0, 1.0)         # moyenne exponentielle de demi-poids, trois termes
TOL_REPRISE = 1e-4
# ligne -> (colonnes Arcana, part neutralisée, lissage)
VARIANTES = {"f-180_arcana_lisse": (EA.QUATRE, 0.5, True),
             "f-181_arcana_trois_quarts": (EA.QUATRE, 0.25, False),
             "f-182_arcana_qg_moitie": (("Quality", "Growth"), 0.5, False)}
CANDIDATS = list(VARIANTES)
LIGNES = [REFERENCE, COMPARAISON] + CANDIDATS
T57 = {REFERENCE: 0.215724, COMPARAISON: 0.190184}     # sorties/expositions_arcana/test.csv

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Expositions lissées -----------------------------------------------------------------------------------------

def lisser(Bs: list, ns: list, noms) -> np.ndarray:
    """Coefficients rétrécis des facteurs `noms`, moyenne 4/7, 2/7, 1/7 sur les dates à 63 séances, renormalisée ;
    zéro sans 63 séances à la première date (la formation)."""
    idx = [EA.FACTEURS.index(x) for x in noms]
    num = np.zeros((Bs[0].shape[0], len(idx)))
    den = np.zeros(Bs[0].shape[0])
    for B, n, p in zip(Bs, ns, POIDS_LISSAGE):
        num += p * EA.retrecir(B[:, idx], n)          # déjà nul sous 63 séances
        den += p * (n >= EA.MINIMUM)
    out = np.where(den[:, None] > 0, num / np.maximum(den, 1e-12)[:, None], 0.0)
    out[ns[0] < EA.MINIMUM] = 0.0
    return out


def colonnes_depuis(shr: np.ndarray, n: np.ndarray, univers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """expositions_arcana.colonnes à partir de coefficients déjà rétrécis : écrêtage 1-99 et écart type de la coupe."""
    ok = univers & (n >= EA.MINIMUM)
    if ok.sum() < 20:
        raise ValueError("moins de 20 titres avec une exposition estimée")
    cols, brut, ech = np.zeros_like(shr), np.zeros_like(shr), np.zeros(shr.shape[1])
    for k in range(shr.shape[1]):
        lo, hi = np.percentile(shr[ok, k], EA.CENTILES)
        x = np.clip(shr[:, k], lo, hi)
        ech[k] = x[ok].std()
        brut[:, k] = np.where(ok, x, 0.0)
        cols[:, k] = np.where(ok, x / ech[k], 0.0)
    return cols, ech, brut


def colonnes_formation(R: np.ndarray, rf: np.ndarray, F: np.ndarray, f: int, univers: np.ndarray,
                       noms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Colonnes lissées de la formation f calculées directement (séances f - 294 à f - 1)."""
    est = [EA.estimer(R, rf, F, f - d) for d in DECALAGES]
    shr = lisser([b for b, _ in est], [n for _, n in est], noms)
    return colonnes_depuis(shr, est[0][1], univers)


def estimations_base(periode: str, prep: dict) -> dict:
    """Estimations à la formation de kit.expositions_arcana (lues dans son cache, jamais réécrites)."""
    ch = EA.chemin_estimations(periode)
    if ch.exists():
        return lire_pickle(ch)
    propre = CACHE / f"estimations_{periode}.pkl"
    if propre.exists():
        return lire_pickle(propre)
    F = EA.aligner(prep["dates"], EA.facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    est = {}
    for f in sorted(prep["formations"]):
        B, n = EA.estimer(prep["R"], rf, F, f)
        est[f] = (B.astype(np.float32), n.astype(np.int16))
    ecrire_pickle(est, propre)
    return est


def estimations_decalees(periode: str, prep: dict) -> dict:
    """{formation : {décalage : (coefficients float32, séances valides)}} pour 21 et 42 séances, gardés en cache."""
    ch = CACHE / f"estimations_decalees_{periode}.pkl"
    if ch.exists():
        return lire_pickle(ch)
    F = EA.aligner(prep["dates"], EA.facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    out = {}
    for f in sorted(prep["formations"]):
        out[f] = {}
        for d in DECALAGES[1:]:
            B, n = EA.estimer(prep["R"], rf, F, f - d)
            out[f][d] = (B.astype(np.float32), n.astype(np.int16))
    ecrire_pickle(out, ch)
    return out


# --- 2. Contextes et simulation ---------------------------------------------------------------------------------------

def enrichir(prep: dict, ligne: str, est: dict, dec: dict | None) -> dict:
    """Colonnes Arcana de la variante ajoutées aux styles de chaque formation, construction partielle de f-172."""
    noms, part, lisse = VARIANTES[ligne]
    formations = {}
    for f, ctx in prep["formations"].items():
        B, n = est[f]
        B, n = B.astype(np.float64), n.astype(np.int64)
        if lisse:
            Bs = [B] + [dec[f][d][0].astype(np.float64) for d in DECALAGES[1:]]
            ns = [n] + [dec[f][d][1].astype(np.int64) for d in DECALAGES[1:]]
            cols, ech, _ = colonnes_depuis(lisser(Bs, ns, noms), n, ctx["univers"])
        else:
            cols, ech, _ = EA.colonnes(B, n, ctx["univers"], noms)
        c = dict(ctx)
        c["styles_f04"] = ctx["styles"]
        c["styles"] = np.column_stack([ctx["styles"], cols])
        c["arcana"], c["arcana_ech"] = cols, ech
        c["cibles"] = partial(EA.cibles_partielles, part=part)
        formations[f] = c
    return {**prep, "formations": formations}


def simuler(ligne: str, periode: str, prep: dict, est: dict, dec: dict | None = None,
            lignes: list | None = None) -> tuple[dict, object]:
    """F04 et f-172 par kit.expositions_arcana ; une variante : contextes enrichis, tranches ramenées à la visée."""
    if ligne in (REFERENCE, COMPARAISON):
        return EA.simuler(ligne, periode, prep, est, lignes=lignes)
    p = enrichir(prep, ligne, est, dec)
    _, s1 = F4.bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(p)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(p, mensuel, f)
    obj = EA.EtaleVise(F4.TRANCHES)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    po = [{"part": 1.0, "calendrier": cal, "regle": obj.regle}]
    res = MR.simuler(p, po, F4.params(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1], rendement_total=True,
                     lignes=lignes)
    res["dates"] = prep["dates"]
    return res, obj


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_lot(periode: str, noms: list[str], exporter: str | None = None) -> list[dict]:
    """Lignes d'une période dans un processus : une préparation, une simulation par ligne, séries gardées."""
    prep = F4.preparer(periode)
    est = estimations_base(periode, prep)
    dec = estimations_decalees(periode, prep) if any(VARIANTES.get(n, (0, 0, False))[2] for n in noms) else None
    out = []
    for nom in noms:
        t0 = time.time()
        d = {"periode": periode, "ligne": nom}
        releve = [] if nom == exporter else None
        try:
            res, obj = simuler(nom, periode, prep, est, dec, lignes=releve)
            ini = EA.initiales(res, obj)
            ex = EA.expo_ex_ante(obj, prep, est)
            d.update(EA.mesurer(res, obj, ini, ex, avec_industries=periode == "test"), note="")
            garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"], "initiales": ini,
                     "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
                     "expo_elargie": getattr(obj, "expo_elargie", None), "ex_ante": ex}
            if releve is not None:
                garde["positions"] = F4.positions_arcana(res, prep, F4.livres_quotidiens(releve, len(prep["permnos"])))
            ecrire_pickle(garde, chemin_series(periode, nom))
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t0, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, noms[, ligne à exporter])] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer_lot, *lot) for lot in lots]
        for fu in as_completed(futurs):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : IR net {d.get('IR_net', np.nan):.3f}, "
                      f"rotation {d.get('rotation_9.3_%/an', np.nan):.0f} %, {d['note']} ({d['secondes']} s)")
    return lignes


# --- 3. Regroupement et choix -----------------------------------------------------------------------------------------

def regrouper(ligne: str) -> dict:
    """2017-2020 : les deux périodes bout à bout, rotation sans leurs constructions initiales (comme f04.regrouper)."""
    a, b = (lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    expo = [e for x in (a, b) for e in (x["expo_elargie"] or [])]
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"]),
            "expo_elargie_max": max((e for _, _, e in expo), default=np.nan),
            "ex_ante": pd.concat([a["ex_ante"], b["ex_ante"]], ignore_index=True)}


def mesures_regroupees(n: str) -> tuple[dict, pd.DataFrame]:
    res = regrouper(n)
    d = {"periode": "2017-2020", "ligne": n, **LC.mesurer(res, res["initiales"]), "note": ""}
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    d["lignes_max"] = int(res["jour"]["n"].max())
    d["expo_elargie_max"] = res["expo_elargie_max"]
    d.update({f"{c}_14": v for c, v in EA.regression(res["jour"], FN.facteurs_arcana(False)).items()})
    d.update(EA.resumer_ex_ante(res["ex_ante"]))
    return d, res["jour"]


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """t de la différence des rendements nets mensuels avec F04 (choix) et avec f-172 (information)."""
    t = table.copy()
    for c in ("diff_mensuelle_%", "t_diff", "mois_diff", "diff_f172_%", "t_diff_f172"):
        t[c] = np.nan
    for i, n in t["ligne"].items():
        if jours.get(n) is None:
            continue
        if n != REFERENCE and jours.get(REFERENCE) is not None:
            for c, x in F4.t_contre(jours[n], jours[REFERENCE]).items():
                t.loc[i, c] = x
        if n not in (REFERENCE, COMPARAISON) and jours.get(COMPARAISON) is not None:
            r = F4.t_contre(jours[n], jours[COMPARAISON])
            t.loc[i, "diff_f172_%"], t.loc[i, "t_diff_f172"] = r["diff_mensuelle_%"], r["t_diff"]
    return t


def drapeaux(r: pd.Series, ir_f: float, r2_f: float) -> dict:
    """Critères (a) et (b) de la règle de 01:40 pour une ligne, contre F04."""
    refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
    dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                 "t_diff", "R2_%_14", "part_propre_%/an_14", "expo_elargie_max")}
    dc["refuse"] = refuse
    dc["betas"] = bool(abs(dc["beta_quotidien"]) <= EA.BORNE_BETA and abs(dc["beta_mensuel"]) <= EA.BORNE_BETA)
    dc["rotation"] = bool(dc["rotation_9.3_%/an"] < EA.ROTATION_MAX)
    dc["a_marge"] = bool(dc["IR_net"] >= ir_f + EA.MARGE_IR)
    dc["a_t"] = bool(dc["t_diff"] >= EA.T_MIN)
    dc["b_baisse_R2"] = bool(dc["R2_%_14"] <= r2_f - EA.BAISSE_R2)
    dc["b_IR"] = bool(dc["IR_net"] >= ir_f - EA.PERTE_IR_B)
    base = (not refuse) and dc["betas"] and dc["rotation"]
    dc["critere_a"] = bool(base and dc["a_marge"] and dc["a_t"])
    dc["critere_b"] = bool(base and dc["b_baisse_R2"] and dc["b_IR"])
    return dc


def choisir(reg: pd.DataFrame) -> dict:
    """(a) d'abord (meilleur IR net), sinon (b) (plus forte baisse du R²), sinon F04 ; f-172 en comparaison seulement ;
    positions exportées : la désignée, sinon aucune."""
    t = reg.set_index("ligne")
    f = t.loc[REFERENCE]
    ir_f, r2_f = float(f["IR_net"]), float(f["R2_%_14"])
    choix = {"ligne": REFERENCE, "statut": "F04 reste", "IR_net_F04": ir_f, "R2_%_14_F04": r2_f, "candidats": {},
             "comparaison": {}}
    if COMPARAISON in t.index:
        choix["comparaison"][COMPARAISON] = drapeaux(t.loc[COMPARAISON], ir_f, r2_f)
    for c in CANDIDATS:
        if c in t.index:
            choix["candidats"][c] = drapeaux(t.loc[c], ir_f, r2_f)
    cd = choix["candidats"]
    num = lambda c: int(c.split("_")[0].split("-")[1])
    a = [c for c in cd if cd[c]["critere_a"]]
    b = [c for c in cd if cd[c]["critere_b"]]
    if a:
        choix.update(ligne=min(a, key=lambda c: (-cd[c]["IR_net"], num(c))), statut="désignée, critère (a)")
    elif b:
        choix.update(ligne=min(b, key=lambda c: (cd[c]["R2_%_14"], -cd[c]["IR_net"], num(c))),
                     statut="candidate produit, critère (b)")
    choix["export"] = choix["ligne"] if choix["ligne"] != REFERENCE else None
    choix["passent_a"], choix["passent_b"] = a, b
    return choix


def verifier_reprise(tables: dict) -> dict:
    """F04 et f-172 recalculées redonnent l'IR net de sorties/expositions_arcana/ à TOL_REPRISE près, sinon arrêt."""
    ecarts = {}
    for p, t in tables.items():
        ref = pd.read_csv(EA.SORTIE / f"{p}.csv").set_index("ligne")["IR_net"]
        mien = t.set_index("ligne")["IR_net"]
        for n in (REFERENCE, COMPARAISON):
            ecarts[f"{p} {n}"] = float(mien.loc[n] - ref.loc[n])
    if max(abs(x) for x in ecarts.values()) > TOL_REPRISE:
        raise SystemExit(f"F04 ou f-172 recalculée s'écarte de sorties/expositions_arcana/ : {ecarts}")
    return ecarts


def valider() -> dict:
    """F04 et f-172 (reprise contrôlée), puis f-180 à f-182 sur 2017-2018 et 2019-2020 ; regroupement ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    SORTIE.mkdir(parents=True, exist_ok=True)
    for p in VALIDATION:                       # estimations une fois, avant les processus qui les lisent
        prep = F4.preparer(p)
        estimations_base(p, prep)
        estimations_decalees(p, prep)
    t_ref = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in (REFERENCE, COMPARAISON)]))
    ecarts = verifier_reprise({p: t_ref[t_ref["periode"] == p] for p in VALIDATION})
    trace(f"reprise de F04 et f-172 : écarts d'IR net {ecarts}")
    t_var = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CANDIDATS]))
    tables = pd.concat([t_ref, t_var], ignore_index=True)
    lignes, jours = [], {}
    for n in LIGNES:
        notes = " ; ".join(x for x in tables.loc[tables["ligne"] == n, "note"] if isinstance(x, str) and x)
        if notes:
            lignes.append({"periode": "2017-2020", "ligne": n, "note": notes})
            jours[n] = None
        else:
            d, jours[n] = mesures_regroupees(n)
            lignes.append(d)
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        tp = tables[tables["periode"] == p].copy()
        jp = {n: lire_pickle(chemin_series(p, n))["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        tp = tp.set_index("ligne").loc[[n for n in LIGNES if n in set(tp["ligne"])]].reset_index()
        O.ecrire_atomique(ajouter_t(tp, jp), SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 reprise=ecarts, ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni décision ni simulation avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} ({choix['statut']}), export {choix['export']}")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert (ref["ligne"], ref["statut"], ref["export"]) == (ch["ligne"], ch["statut"], ch["export"]), (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        assert ch["ecrit_le"] < json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
    return ch


# --- 4. Test : lecture unique -----------------------------------------------------------------------------------------

def choix_committe() -> dict:
    """choix.json existe et est committé tel quel, sinon refus."""
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : test refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def ecrire_positions(pos: pd.DataFrame, ligne: str) -> list[str]:
    """Positions Arcana : un fichier par année si l'historique dépasse 1 Mo, sinon un seul ; dernière date à part."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tout = CACHE / f"positions_arcana_{ligne}.csv"
    pos.to_csv(tout, index=False)
    if tout.stat().st_size <= 1_000_000:
        noms = [f"positions_arcana_{ligne}.csv"]
        pos.to_csv(SORTIE / noms[0], index=False)
    else:
        noms = []
        for annee, g in pos.groupby(pos["Date"].str[:4]):
            noms.append(f"positions_arcana_{ligne}_{annee}.csv")
            g.to_csv(SORTIE / noms[-1], index=False)
    pos[pos["Date"] == pos["Date"].max()].to_csv(SORTIE / f"positions_arcana_{ligne}_derniere.csv", index=False)
    return noms


def test(lecture: str) -> pd.DataFrame:
    """Lecture unique du test : F04, f-172 et les trois variantes ; positions de la désignée s'il y en a une."""
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    prep = F4.preparer("test")
    estimations_base("test", prep)
    estimations_decalees("test", prep)
    exporter = choix["export"]
    t = pd.DataFrame(lancer([("test", [n], exporter if n == exporter else None) for n in LIGNES], ouvriers=5))
    t = t.set_index("ligne").loc[LIGNES].reset_index()
    jours = {n: lire_pickle(chemin_series("test", n))["jour"] if chemin_series("test", n).exists() else None
             for n in LIGNES}
    t = ajouter_t(t, jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_pickle(chemin_series("test", n))["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    if exporter and chemin_series("test", exporter).exists():
        h["positions"] = ecrire_positions(lire_pickle(chemin_series("test", exporter))["positions"], exporter)
    ir = t.set_index("ligne")["IR_net"]
    h["reprise_T57"] = {n: float(ir.loc[n] - v) for n, v in T57.items()}
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


# --- 5. Contrôles avant la validation ---------------------------------------------------------------------------------

def controle_point_dans_le_temps(periode: str, rangs: tuple[int, ...], graine: int = 20261025) -> list[dict]:
    """Colonnes lissées d'une formation identiques quand rendements des titres, facteurs et taux sans risque sont
    remplacés par du bruit à partir de la séance de formation ; première séance lue f - 294, dernière f - 1 ; les
    estimations décalées du cache retombent sur le calcul direct."""
    prep = F4.preparer(periode)
    F = EA.aligner(prep["dates"], EA.facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    fs = sorted(prep["formations"])
    premier = int(np.flatnonzero(~np.isnan(F).any(axis=1))[0])
    rng = np.random.default_rng(graine)
    out = []
    for i in rangs:
        f = fs[i]
        U = prep["formations"][f]["univers"]
        cols, ech, _ = colonnes_formation(prep["R"], rf, F, f, U, EA.QUATRE)
        R2, F2, rf2 = prep["R"].copy(), F.copy(), rf.copy()
        R2[f:] = rng.normal(0, 0.05, R2[f:].shape).astype(R2.dtype)
        F2[f:] = rng.normal(0, 0.01, F2[f:].shape)
        rf2[f:] = 0.5
        cols2, ech2, _ = colonnes_formation(R2, rf2, F2, f, U, EA.QUATRE)
        if not (np.array_equal(cols, cols2) and np.array_equal(ech, ech2)):
            raise K.Violation(f"point dans le temps rompu à la formation du {prep['dates'][f]:%Y-%m-%d}")
        a = f - DECALAGES[-1] - EA.FENETRE
        if a < premier:
            raise K.Violation("fenêtre lissée avant le premier jour de facteurs")
        out.append({"formation": f"{prep['dates'][f]:%Y-%m-%d}", "premiere_seance_lue": f"{prep['dates'][a]:%Y-%m-%d}",
                    "derniere_seance_lue": f"{prep['dates'][f - 1]:%Y-%m-%d}",
                    "marge_avant_premier_facteur": int(a - premier),
                    **{f"ecart_type_{x}": float(ech[k]) for k, x in enumerate(EA.QUATRE)}})
    return out


def controle_cache(periode: str, rang: int) -> float:
    """Écart maximal entre les colonnes lissées tirées des caches (float32) et le calcul direct, une formation."""
    prep = F4.preparer(periode)
    f = sorted(prep["formations"])[rang]
    est, dec = estimations_base(periode, prep), estimations_decalees(periode, prep)
    p = enrichir({"formations": {f: prep["formations"][f]}}, "f-180_arcana_lisse", est, dec)
    F = EA.aligner(prep["dates"], EA.facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    cols, _, _ = colonnes_formation(prep["R"], rf, F, f, prep["formations"][f]["univers"], EA.QUATRE)
    return float(np.abs(p["formations"][f]["arcana"] - cols).max())


def controles() -> dict:
    SORTIE.mkdir(parents=True, exist_ok=True)
    pit = controle_point_dans_le_temps("v1718", (0, 11, 23)) + controle_point_dans_le_temps("v1920", (0,))
    ecart = max(controle_cache(p, 0) for p in VALIDATION)
    if ecart > 1e-3:
        raise K.Violation(f"colonnes lissées du cache à {ecart:.2e} du calcul direct")
    res = {"point_dans_le_temps": pit, "ecart_cache_calcul_direct": ecart,
           "facteurs": {"premier_jour": str(EA.facteurs().index.min().date()),
                        "dernier_jour": str(EA.facteurs().index.max().date())},
           "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(SORTIE / "controles.json", res)
    trace(f"contrôles : {res}")
    return res


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test":
        if not x.lecture:
            raise SystemExit("--lecture Txx obligatoire")
        test(x.lecture)
    else:
        {"controles": controles, "valider": valider}[x.etape]()
