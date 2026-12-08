"""Consensus des estimations de f-132 pour la jambe courte (règle du 25/10, JOURNAL.md, commit b08f03d).

    PYTHONPATH=src uv run python -m kit.shorts_consensus previsions   # prévisions par estimation, contrôles (a) à (c)
    PYTHONPATH=src uv run python -m kit.shorts_consensus controles    # contrôle (d) : seuil à 100 % = f-132, VL identique
    PYTHONPATH=src uv run python -m kit.shorts_consensus valider      # f-250 à f-252 sur 2017-2018 et 2019-2020, choix.json
    PYTHONPATH=src uv run python -m kit.shorts_consensus test --lecture T70   # lecture unique, choix committé avant

f-132 moyenne les prévisions de trois estimations annuelles du Ridge (une en 2017, deux en 2018). Ce module garde la
prévision de chaque estimation à part. f-250 réserve la jambe courte aux titres que chaque estimation classe dans le
tiers inférieur des vendables ; f-251 fait de même sur les deux jambes (tiers supérieur pour les longs) ; f-252 classe
les shorts par la moyenne des rangs de vente moins la moitié de leur écart type entre estimations. Le score reste celui
de f-132 et tout le reste est la construction de F04 à 271 lignes (`kit.f04`, famille « equilibre »), par le crochet
`ctx["choix_jambes"]` de `portefeuille.cibles`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import attribution as AT
from . import backtest as B
from . import config as C
from . import controles as K
from . import f04 as F4
from . import lot_construction as LC
from . import modele as M
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import ridge_moyenne as RM
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "shorts_consensus"
CACHE = C.CACHE / "shorts_consensus"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, consensus des estimations pour la jambe courte, 25/10 (commit b08f03d, 06:48:22)"
REFERENCE = "f-132"
LIGNE_F132 = "f-132_estimations"
T_MIN = 1.5
MARGE_IR = 0.10
BORNE_BETA = 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
NOMS_EST = ("est_0", "est_1", "est_2")            # estimations des années Y, Y - 1 et Y - 2
TIERS = (1, 3)                                    # fraction exacte : rang <= ceil(n x 1 / 3)
CENT = (1, 1)
COEF = 0.5
TOL_MOYENNE = 1e-10


@dataclass(frozen=True)
class Regle:
    """Filtre des longs et des shorts (fraction gardée, None = pas de filtre) ; coef : score court de f-252."""
    filtre_long: tuple | None = None
    filtre_court: tuple | None = None
    coef: float | None = None


VARIANTES = {"f-250_shorts_consensus": Regle(filtre_court=TIERS),
             "f-251_deux_consensus": Regle(filtre_long=TIERS, filtre_court=TIERS),
             "f-252_shorts_desaccord": Regle(coef=COEF)}
CANDIDATS = list(VARIANTES)
# contrôle (d) : filtres présents mais à 100 % ; doivent redonner la série gardée de f-132
CONTROLES = {"f-250_seuil100": Regle(filtre_court=CENT), "f-251_seuil100": Regle(filtre_long=CENT, filtre_court=CENT)}
REGLES = {**VARIANTES, **CONTROLES}
ARCHIVES = {"F04": "F04", REFERENCE: LIGNE_F132}  # séries gardées de kit.ridge_moyenne
CONTEXTE = ("F04", REFERENCE)
CONTROLE_TEST = "f-251_seuil100"                  # f-132 resimulée par le module au test, réussite comprise

trace, ecrire_json, ecrire_pickle, lire_pickle = F4.trace, F4.ecrire_json, F4.ecrire_pickle, F4.lire_pickle


# --- 1. Prévisions par estimation ---------------------------------------------------------------------------------------

def estimations_annee(annee: int) -> list[int]:
    """Années des estimations que f-132 moyenne pour l'année prédite, de la plus récente à la plus ancienne."""
    return list(range(annee, max(2017, annee - 2) - 1, -1))


def chemin_estimations(periode: str):
    return CACHE / "previsions" / f"{periode}.parquet"


def fin_cibles(periode: str) -> str:
    """Comme ridge_moyenne.previsions : cibles masquées après 2020-12 en validation."""
    return "2020-12" if periode != "test" else "2026-08"


def calculer_estimations(periode: str, cles: pd.DataFrame, Z: np.ndarray, mc: np.ndarray, S: VR.Sommes,
                         annees=None) -> tuple[pd.DataFrame, list]:
    """Prévision de chaque estimation, lignes de f-132 ; calendrier vérifié (contrôle b)."""
    eom = VR.mois(cles["eom"])
    modeles, morceaux, cal = {}, [], []
    for annee in annees or RM.ANNEES[periode]:
        idx = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            idx = idx[eom[idx] <= VR.m("2026-07")]
        out = cles.loc[idx, ["permno", "eom"]].copy()
        out["annee"] = annee
        ests = estimations_annee(annee)
        for k, a in enumerate(ests):
            if a not in modeles:
                modeles[a] = RM.apprendre(S, a)
            fin, dv, fv = RM.calendrier(a)
            assert fin < dv <= fv < mc[idx].min(), (annee, a, fv, mc[idx].min())
            cal.append({"annee_predite": annee, "estimation": a, "fin_entrainement": str(fin),
                        "fin_validation": str(fv), "premier_mois_cible": str(mc[idx].min()),
                        "alpha": float(modeles[a]["alpha"])})
            out[NOMS_EST[k]] = VR.prevoir(Z, idx, modeles[a])
        for k in range(len(ests), len(NOMS_EST)):
            out[NOMS_EST[k]] = np.nan
        out["n_estimations"] = len(ests)
        morceaux.append(out)
    return pd.concat(morceaux, ignore_index=True), cal


def moyenne_estimations(est: pd.DataFrame) -> np.ndarray:
    return est[list(NOMS_EST)].mean(axis=1, skipna=True).to_numpy()


def previsions_estimations(periode: str, force: bool = False) -> pd.DataFrame:
    """Prévisions par estimation gardées dans le cache (calculées une fois)."""
    f = chemin_estimations(periode)
    if f.exists() and not force:
        return pd.read_parquet(f)
    cles, Z, mc, S = RM.contexte(fin_cibles(periode))
    est, _ = calculer_estimations(periode, cles, Z, mc, S)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    est.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    return est


def controle_moyenne(periode: str) -> dict:
    """Contrôle (a) : la moyenne des estimations redonne la prévision gardée de f-132."""
    est = previsions_estimations(periode)
    ref = RM.previsions(periode, LIGNE_F132)
    m = est.merge(ref, on=["permno", "eom"], how="outer", validate="one_to_one", indicator=True)
    lignes_egales = bool((m["_merge"] == "both").all())
    ecart = float(np.max(np.abs(moyenne_estimations(m) - m["ridge"].to_numpy())))
    n_est = est.groupby("annee")["n_estimations"].first().to_dict()
    return {"lignes": int(len(est)), "lignes_egales": lignes_egales, "ecart_max": ecart,
            "estimations_par_annee": {int(k): int(v) for k, v in n_est.items()},
            "ok": bool(lignes_egales and ecart <= TOL_MOYENNE)}


def controle_point_dans_le_temps(annees=(2017, 2018, 2019, 2020, 2021), graine: int = 20261025) -> dict:
    """Contrôle (c) : cibles des mois cibles à partir de janvier Y remplacées par du bruit, prévisions de Y identiques
    (pour 2021, la première formation, fin 2020-12)."""
    cles, Z, _ = M.rangs_mensuels()
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64).copy()
    rng = np.random.default_rng(graine)
    out = {}
    for annee in annees:
        periode = "test" if annee >= 2021 else ("v1718" if annee <= 2018 else "v1920")
        yb = y.copy()
        futur = mc >= VR.m(f"{annee}-01")
        yb[futur] = rng.normal(0.0, 0.1, int(futur.sum()))
        Sb = VR.Sommes(Z, yb, np.ones(len(yb)), mc)
        pb, _ = calculer_estimations(periode, cles, Z, mc, Sb, annees=[annee])
        ref = previsions_estimations(periode)
        ref = ref[ref["annee"] == annee]
        if annee >= 2021:
            premiere = ref["eom"].min()
            pb, ref = pb[pb["eom"] == premiere], ref[ref["eom"] == premiere]
        a = pb.sort_values(["permno", "eom"])[list(NOMS_EST)].to_numpy()
        b = ref.sort_values(["permno", "eom"])[list(NOMS_EST)].to_numpy()
        egal = bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))
        out[str(annee)] = {"lignes": int(len(pb)), "identiques": egal}
    out["ok"] = bool(all(v["identiques"] for v in out.values()))
    return out


# --- 2. Consensus et score court ---------------------------------------------------------------------------------------

def colonnes(E: np.ndarray) -> list[int]:
    """Estimations disponibles à cette formation (une colonne absente est toute en NaN)."""
    return [k for k in range(E.shape[1]) if np.isfinite(E[:, k]).any()]


def nombre_garde(n: int, q: tuple) -> int:
    """ceil(n x q), en entiers : q = (1, 3) donne le tiers arrondi au-dessus, (1, 1) donne n."""
    return -(-n * q[0] // q[1])


def consensus(E: np.ndarray, masque: np.ndarray, q: tuple, bas: bool) -> np.ndarray:
    """Titres de `masque` dans la fraction q extrême (les plus basses si `bas`) pour chaque estimation disponible."""
    idx = np.flatnonzero(masque)
    garde = np.zeros(len(masque), dtype=bool)
    if not len(idx):
        return garde
    garde[idx] = True
    n = nombre_garde(len(idx), q)
    for k in colonnes(E):
        x = E[idx, k]
        assert np.isfinite(x).all(), "estimation manquante sur un titre du masque"
        ordre = idx[np.argsort(x if bas else -x, kind="stable")]
        dedans = np.zeros(len(masque), dtype=bool)
        dedans[ordre[:n]] = True
        garde &= dedans
    return garde


def score_court(E: np.ndarray, masque: np.ndarray, coef: float) -> np.ndarray:
    """f-252 : moyenne des rangs de vente v = (n - r + 1) / n moins coef x leur écart type (ddof 0) entre estimations."""
    idx = np.flatnonzero(masque)
    out = np.full(len(masque), np.nan)
    n = len(idx)
    if not n:
        return out
    V = []
    for k in colonnes(E):
        r = np.empty(n)
        r[np.argsort(E[idx, k], kind="stable")] = np.arange(1, n + 1)
        V.append((n - r + 1) / n)
    V = np.asarray(V)
    out[idx] = V.mean(axis=0) - coef * V.std(axis=0)
    return out


def choisir_jambes(regle: Regle, journal: list, s, elig_long, elig_short, w_actuel, ctx, pp):
    """Crochet de portefeuille.cibles : longs puis shorts selon la règle ; retire les longs de elig_short comme cibles."""
    E = ctx["estimations_neutres"]
    vendables = elig_short.copy()
    el = elig_long
    if regle.filtre_long is not None:
        el = elig_long & consensus(E, elig_long, regle.filtre_long, bas=False)
    longs = PF.choisir_jambe(s, el, w_actuel > 0, pp.n_long, pp.tampon, +1)
    longs_hab = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts_hab = PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    if regle.coef is not None:
        sc = score_court(E, vendables, regle.coef)
        shorts = PF.choisir_jambe(sc, elig_short, w_actuel < 0, pp.n_short, pp.tampon, +1)
        candidats = int(elig_short.sum())
    else:
        es = elig_short
        if regle.filtre_court is not None:
            es = elig_short & consensus(E, vendables, regle.filtre_court, bas=True)
        shorts = PF.choisir_jambe(s, es, w_actuel < 0, pp.n_short, pp.tampon, -1)
        candidats = int(es.sum())
    journal.append({"date": ctx["date"], "n_estimations": len(colonnes(E)), "vendables": int(vendables.sum()),
                    "eligibles_longs": int(elig_long.sum()), "candidats_longs": int(el.sum()),
                    "candidats_courts": candidats, "longs": len(longs), "shorts": len(shorts),
                    "shorts_habituels_exclus": int(len(np.setdiff1d(shorts_hab, shorts))),
                    "longs_habituels_exclus": int(len(np.setdiff1d(longs_hab, longs)))})
    return longs, shorts


# --- 3. Contextes et simulation ----------------------------------------------------------------------------------------

def parametres():
    pp, opts = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert opts["famille"] == "equilibre" and opts["rendement_total"]
    assert pp.neutralite == "facteurs" and not pp.neutre_secteur, "le crochet suppose la neutralité facteurs sans secteurs"
    return pp


def ajouter_estimations(prep: dict, est: pd.DataFrame) -> dict:
    """Prévisions par estimation neutralisées comme le score, rangées dans chaque contexte de formation."""
    dates, permnos = prep["dates"], prep["permnos"]
    j_de = {int(x): i for i, x in enumerate(permnos)}
    nJ = len(permnos)
    vus = 0
    for eom, g in est.groupby("eom"):
        f = int(np.searchsorted(dates, eom, side="right"))
        if f not in prep["formations"]:
            continue
        ctx = prep["formations"][f]
        gp = g[g["permno"].isin(j_de)]
        jj = gp["permno"].map(j_de).to_numpy()
        E = np.full((nJ, len(NOMS_EST)), np.nan)
        for k, c in enumerate(NOMS_EST):
            E[jj, k] = gp[c].to_numpy()
        assert np.array_equal(np.isfinite(E[:, 0]), np.isfinite(ctx["signal"])), f"lignes différentes en {eom}"
        N = np.full_like(E, np.nan)
        for k in colonnes(E):
            N[:, k] = PF.neutraliser_signal(E[:, k], ctx, styles=True)
        ctx["estimations_neutres"] = N
        vus += 1
    assert vus == len(prep["formations"]), (vus, len(prep["formations"]))
    return prep


def preparer(periode: str) -> dict:
    """Contextes de f-132 (score gardé de ridge_moyenne) avec les estimations neutralisées."""
    pred = RM.previsions(periode, LIGNE_F132)[["permno", "eom", "ridge"]]
    prep = B.preparer(pred, "ridge", debut=PERIODES[periode][0])
    return ajouter_estimations(prep, previsions_estimations(periode))


def avec_regle(prep: dict, regle: Regle, journal: list) -> dict:
    """Copie légère du prep dont chaque formation porte le crochet de la règle."""
    fn = lambda *a: choisir_jambes(regle, journal, *a)
    return {**prep, "formations": {f: {**ctx, "choix_jambes": fn} for f, ctx in prep["formations"].items()}}


def simuler(nom: str, periode: str, prep: dict, lignes: list | None = None, fin: str | None = None):
    """Une ligne (variante ou contrôle) sur une période, moteur de F04 à 271 lignes."""
    journal = []
    p = avec_regle(prep, REGLES[nom], journal)
    po, obj = F4.poches("equilibre", periode, p)
    res = MR.simuler(p, po, parametres(), C.ParamsCouts(), nom=nom, fin=fin or PERIODES[periode][1],
                     rendement_total=True, lignes=lignes)
    res["dates"] = p["dates"]
    return res, obj, pd.DataFrame(journal), p


def chemin_serie(periode: str, nom: str):
    return CACHE / "series" / f"{periode}_{nom}.pkl"


def lignes_mois(prep: dict, lignes: list) -> pd.DataFrame:
    """Contribution de chaque ligne-mois (formation k, titre j) : w de départ et somme de w x r, comme attribution."""
    jours_f = sorted(prep["formations"])
    k, morceaux = -1, []
    for t, idx, w, r in lignes:
        while k + 1 < len(jours_f) and jours_f[k + 1] < t:
            k += 1
        if k < 0 or len(idx) == 0:
            continue
        morceaux.append(pd.DataFrame({"t": t, "k": k, "j": idx, "w": w, "c": w * r}))
    d = pd.concat(morceaux, ignore_index=True).sort_values(["k", "j", "t"])
    return d.groupby(["k", "j"]).agg(w=("w", "first"), c=("c", "sum")).reset_index()


def taux(lm: pd.DataFrame) -> dict:
    """Réussite et gain/perte des lignes-mois longues et courtes."""
    out = {}
    for jambe, sous in (("long", lm[lm["w"] > 0]), ("short", lm[lm["w"] < 0])):
        gain = sous["c"] > 0
        out[f"reussite_{jambe}_%"] = 100 * float(gain.mean())
        out[f"gain_perte_{jambe}"] = float(sous.loc[gain, "c"].mean() / -sous.loc[~gain, "c"].mean())
        out[f"lignes_mois_{jambe}"] = int(len(sous))
    return out


def reussite(res: dict, prep: dict, lignes: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tableau de réussite de attribution.attribuer (rendement total, comme kit.jury) et table des lignes-mois ;
    les deux définitions doivent donner les mêmes taux."""
    att = AT.attribuer({**res, "lignes": lignes}, {**prep, "R": prep["R_total"]})["reussite"]
    lm = lignes_mois(prep, lignes)
    t = taux(lm)
    for jambe in ("long", "short"):
        a = att[(att["base"] == "ligne-mois") & (att["jambe"] == jambe)].iloc[0]
        assert abs(100 * a["taux_reussite"] - t[f"reussite_{jambe}_%"]) < 1e-9, (jambe, a, t)
        assert abs(a["gain_sur_perte"] - t[f"gain_perte_{jambe}"]) < 1e-9, (jambe, a, t)
    return att, lm


def executer_lot(periode: str, noms: list[str]) -> list[dict]:
    """Plusieurs lignes d'une même période dans un processus : une préparation, une simulation par ligne."""
    prep = preparer(periode)
    out = []
    for nom in noms:
        t0 = time.time()
        d = {"periode": periode, "ligne": nom}
        lignes = []
        try:
            res, obj, journal, p = simuler(nom, periode, prep, lignes=lignes)
            att, lm = reussite(res, p, lignes)
            ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                           "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
                           "journal": journal, "reussite": att, "lignes_mois": lm}, chemin_serie(periode, nom))
            d["note"] = ""
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t0, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple[str, list]], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, noms)] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        for fu in as_completed([ex.submit(executer_lot, p, n) for p, n in lots]):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : {d['note'] or 'fait'} ({d['secondes']} s)")
    return lignes


# --- 4. Mesures, tables, choix -------------------------------------------------------------------------------------------

def serie(periode: str, nom: str) -> dict:
    """Série d'une ligne : archives de ridge_moyenne pour F04 et f-132, cache de ce module sinon."""
    if nom in ARCHIVES:
        return RM.lire_serie(periode, ARCHIVES[nom])
    return lire_pickle(chemin_serie(periode, nom))


def joindre(series: list[dict]) -> dict:
    a, b = series
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    out = {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
           "formations": list(a["formations"]) + list(b["formations"]),
           "initiales": list(a["initiales"]) + list(b["initiales"])}
    for k in ("journal",):
        if k in a and k in b:
            out[k] = pd.concat([a[k], b[k]], ignore_index=True)
    return out


def lire(periode: str, nom: str) -> dict:
    return joindre([serie(p, nom) for p in VALIDATION]) if periode == "2017-2020" else serie(periode, nom)


def reussite_jambes(periode: str, nom: str) -> dict:
    """Réussite et gain/perte des lignes-mois (blocs 2017-2018 et 2019-2020 réunis pour 2017-2020).

    f-132 : sa resimulation par le module (contrôle à 100 %, VL identique à la série gardée) ; F04 : non mesurée."""
    n_r = CONTROLE_TEST if nom == REFERENCE else nom
    blocs = VALIDATION if periode == "2017-2020" else (periode,)
    if not all(chemin_serie(b, n_r).exists() for b in blocs):
        return {}
    return taux(pd.concat([lire_pickle(chemin_serie(b, n_r))["lignes_mois"].assign(bloc=b) for b in blocs],
                          ignore_index=True))


def mesurer_serie(s: dict) -> dict:
    d = LC.mesurer(s, s["initiales"])
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    j = s.get("journal")
    if j is not None and len(j):
        d["candidats_courts_moyen"] = float(j["candidats_courts"].mean())
        d["vendables_moyen"] = float(j["vendables"].mean())
        d["candidats_longs_moyen"] = float(j["candidats_longs"].mean())
        d["part_shorts_habituels_exclus_%"] = 100 * float(j["shorts_habituels_exclus"].sum() / j["shorts"].sum())
        d["part_longs_habituels_exclus_%"] = 100 * float(j["longs_habituels_exclus"].sum() / j["longs"].sum())
        d["shorts_min"] = int(j["shorts"].min())
    return d


def table(periode: str, noms: list[str], notes: dict | None = None) -> pd.DataFrame:
    """Mesures de chaque ligne sur une période ('2017-2020' = blocs joints) et t contre f-132."""
    notes = notes or {}
    ref = lire(periode, REFERENCE)["jour"]
    out = []
    for n in noms:
        d = {"periode": periode, "ligne": n, "statut": "candidate" if n in CANDIDATS else "contexte"}
        if notes.get(n):
            d["note"] = notes[n]
            out.append(d)
            continue
        s = lire(periode, n)
        d.update(mesurer_serie(s), note="")
        if n != REFERENCE:
            d.update(F4.t_contre(s["jour"], ref))
        d.update(reussite_jambes(periode, n))
        out.append(d)
    return pd.DataFrame(out)


def choisir(reg: pd.DataFrame) -> dict:
    """Règle : aucun refus, t >= 1,5 face à f-132, bêtas dans ±0,10, rotation < 400 %, IR net >= f-132 + 0,10 ;
    meilleur IR net, puis frais les plus bas, puis numéro le plus bas ; sinon f-132."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    cand = {}
    for c in CANDIDATS:
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "t_diff", "beta_quotidien", "beta_mensuel",
                                                     "rotation_9.3_%/an", "frais_%VL/an")}
        dc["refuse"] = bool(refuse)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["eligible"] = bool(not refuse and dc["t_suffisant"] and dc["betas"] and dc["rotation"] and dc["marge"])
        cand[c] = dc
    admis = sorted((c for c in cand if cand[c]["eligible"]),
                   key=lambda c: (-cand[c]["IR_net"], cand[c]["frais_%VL/an"], c))
    return {"ligne": admis[0] if admis else REFERENCE, "IR_net_f132": ref, "eligibles": admis, "candidats": cand}


# --- 5. Contrôles --------------------------------------------------------------------------------------------------------

def ecart_vl(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if not a.index.equals(b.index):
        return np.inf
    return float(np.max(np.abs(a["nav"].to_numpy() / b["nav"].to_numpy() - 1.0)))


def previsions_et_controles() -> dict:
    """Prévisions par estimation des trois périodes, puis contrôles (a), (b) et (c), sans aucun rendement."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = {"regle": REGLE}
    cal, ctxs = [], {}
    for p in PERIODES:
        fc = fin_cibles(p)
        if fc not in ctxs:
            ctxs[fc] = RM.contexte(fc)
        cles, Z, mc, S = ctxs[fc]
        est, c = calculer_estimations(p, cles, Z, mc, S)
        f = chemin_estimations(p)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        est.to_parquet(tmp, index=False)
        os.replace(tmp, f)
        cal += [{"periode": p, **x} for x in c]
        out[f"moyenne_{p}"] = controle_moyenne(p)
        trace(f"{p} : {out[f'moyenne_{p}']}")
    del ctxs
    pd.DataFrame(cal).to_csv(SORTIE / "calendrier_estimations.csv", index=False)
    out["calendrier"] = {"ok": True, "fichier": "sorties/shorts_consensus/calendrier_estimations.csv",
                         "regle": "fin d'entraînement < début de validation <= fin de validation < premier mois cible"}
    out["point_dans_le_temps"] = controle_point_dans_le_temps()
    trace(f"point dans le temps : {out['point_dans_le_temps']}")
    out["correlations_rang_moyennes"] = correlations_estimations()
    out["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    out["ok"] = bool(all(out[f"moyenne_{p}"]["ok"] for p in PERIODES) and out["point_dans_le_temps"]["ok"])
    ecrire_json(SORTIE / "controles_previsions.json", out)
    if not out["ok"]:
        raise SystemExit("contrôles des prévisions échoués")
    return out


def correlations_estimations() -> dict:
    """Corrélation de rang mensuelle moyenne entre estimations, par période (descriptif, sans cible)."""
    out = {}
    for p in PERIODES:
        est = previsions_estimations(p)
        paires = {}
        for a, b in (("est_0", "est_1"), ("est_0", "est_2"), ("est_1", "est_2")):
            g = est.dropna(subset=[a, b]).groupby("eom")
            if not len(g):
                continue
            rho = g.apply(lambda x: x[a].corr(x[b], method="spearman"), include_groups=False)
            paires[f"{a}_{b}"] = float(rho.mean())
        out[p] = paires
    return out


def controles() -> dict:
    """Contrôle (d) : f-250 et f-251 à 100 % redonnent la série gardée de f-132, écart de VL nul, sur 2017-2020."""
    ctl = json.loads((SORTIE / "controles_previsions.json").read_text(encoding="utf-8"))
    if not ctl.get("ok"):
        raise SystemExit("contrôles des prévisions absents ou échoués")
    t = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CONTROLES]))
    out = {"regle": REGLE}
    for p in VALIDATION:
        arch = serie(p, REFERENCE)["jour"]
        for n in CONTROLES:
            note = t.loc[(t["periode"] == p) & (t["ligne"] == n), "note"].iloc[0]
            e = ecart_vl(serie(p, n)["jour"], arch) if not note else np.inf
            out[f"{p}_{n}"] = {"ecart_relatif_VL_max": e, "note": note, "ok": bool(e == 0.0)}
            trace(f"{p} {n} : écart de VL {e}")
    out["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    out["ok"] = bool(all(v["ok"] for k, v in out.items() if isinstance(v, dict)))
    ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit("contrôle du filtre inactif échoué : aucune variante ne sera simulée")
    return out


# --- 6. Validation et choix ----------------------------------------------------------------------------------------------

def annuel(periodes, noms, notes) -> pd.DataFrame:
    an = [serie(p, n)["annuel"].assign(ligne=n, periode=p) for p in periodes for n in noms if not notes.get(n)]
    return pd.concat(an, ignore_index=True)


def valider() -> dict:
    """f-250 à f-252 sur 2017-2018 et 2019-2020 ; F04 et f-132 en contexte (archives) ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8")) if (SORTIE / "controles.json").exists() \
        else {}
    if not ctl.get("ok"):
        raise SystemExit("contrôles absents ou échoués")
    t = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CANDIDATS]))
    O.ecrire_atomique(t, SORTIE / "simulations_validation.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x) for n in CANDIDATS}
    noms = list(CONTEXTE) + CANDIDATS
    for p in VALIDATION:
        O.ecrire_atomique(table(p, noms, notes), SORTIE / f"{p}.csv")
    reg = table("2017-2020", noms, notes)
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    O.ecrire_atomique(annuel(VALIDATION, noms, notes), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes), face à f-132",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni simulation ni lecture avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (éligibles : {choix['eligibles']})")
    return choix


# --- 7. Test : lecture unique --------------------------------------------------------------------------------------------

def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : test refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test(lecture: str) -> pd.DataFrame:
    """Lecture unique du test : f-250 à f-252 et f-132 resimulée (contrôle) ; F04 et f-132 lus dans leurs archives."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    t = pd.DataFrame(lancer([("test", [n]) for n in CANDIDATS + [CONTROLE_TEST]]))
    O.ecrire_atomique(t, SORTIE / "simulations_test.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x)
             for n in CANDIDATS + [CONTROLE_TEST]}
    ctl = {"ecart_relatif_VL_max_f132": ecart_vl(serie("test", CONTROLE_TEST)["jour"], serie("test", REFERENCE)["jour"])
           if not notes[CONTROLE_TEST] else np.inf}
    noms = list(CONTEXTE) + CANDIDATS
    tab = table("test", noms, notes)
    O.ecrire_atomique(tab, SORTIE / "test.csv")
    O.ecrire_atomique(annuel(("test",), noms, notes), SORTIE / "test_annuel.csv")
    h.update(fin_lecture=datetime.now().isoformat(timespec="seconds"), controle=ctl, lignes=noms,
             archives="cache/ridge_moyenne/series/ (F04, f-132_estimations)")
    ecrire_json(f_h, h)
    trace(f"contrôle f-132 resimulée sur le test : {ctl}")
    return tab


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["previsions", "controles", "valider", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test" and not x.lecture:
        raise SystemExit("--lecture obligatoire (numéro vérifié juste avant)")
    {"previsions": previsions_et_controles, "controles": controles, "valider": valider,
     "test": lambda: test(x.lecture)}[x.etape]()
