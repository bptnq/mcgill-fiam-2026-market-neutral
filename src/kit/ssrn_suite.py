"""Trois pistes SSRN sur f-271, suivant la règle préalable du 25/10 à 09:00."""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from . import backtest as B
from . import bande_poids as BP
from . import config as C
from . import controles as K
from . import f04 as F4
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import ridge_moyenne as RM
from . import skfolio_f132 as SK
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "ssrn_suite"
CACHE = C.CACHE / "ssrn_suite"
F310, F311, F312 = "f-310_classification", "f-311_cible_visee", "f-312_familles"
VARIANTES = (F310, F311, F312)
BASE = SK.BUDGET
CONTEXTES = ("F04", "f-132", BASE)
PERIODES = ("v1718", "v1920", "test")
PENALITES_LOGIT = (0.01, 0.1, 1.0, 10.0)
POIDS_PRECEDENT = 0.5

# Priorité fixée dans JOURNAL.md : chaque nom va dans la première famille qui le reconnaît.
MOTIFS = {
    "liquidite": ("liq", "ami_", "bidask", "dolvol", "turnover", "zero_trades", "at_turnover", "prc"),
    "risque": ("beta", "ivol", "rvol", "iskew", "coskew", "rskew", "rmax", "corr_", "ni_ivol",
               "earnings_variability", "kz_index", "z_score", "o_score", "qmj_safety"),
    "momentum": ("ret_", "resff3", "seas_", "mispricing_perf", "prc_highprc"),
    "investissement": ("gr1", "gr3", "capex", "capx", "inv_", "ppeinv", "emp_", "chcsho", "dbnetis",
                       "netis", "eqnetis", "eqnpo", "eqpo", "fnl_", "lti_", "sti_", "sale_emp",
                       "sale_gr", "saleq_gr", "rd5_"),
    "rentabilite": ("gp_", "op_", "ope_", "ebit", "cop_", "ocf_", "ni_", "niq_", "saleq_su",
                    "qmj_prof", "pi_nix", "f_score", "dgp_dsale"),
    "valeur": ("be_", "at_be", "at_me", "bev_", "debt_me", "div12m", "ebitda_mev", "eq_dur",
               "fcf_me", "intrinsic_value", "market_equity", "netdebt_me", "ni_me", "ocf_me",
               "rd_me", "sale_bev", "sale_me", "tangibility"),
}


def familles(noms: list[str]) -> dict[str, np.ndarray]:
    """Affecte chaque caractéristique à une famille selon la priorité gelée."""
    out = {k: [] for k in (*MOTIFS, "qualite")}
    for i, nom in enumerate(noms):
        fam = next((k for k, motifs in MOTIFS.items() if any(x in nom for x in motifs)), "qualite")
        out[fam].append(i)
    assert len(noms) == 147 and all(out.values()) and sum(map(len, out.values())) == len(noms)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


def cible_decile(cles: pd.DataFrame, borne: np.datetime64) -> np.ndarray:
    """Décile bas par mois cible ; les cibles postérieures à la borne restent inconnues."""
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    z = np.full(len(y), np.nan)
    for mois in np.unique(mc[mc <= borne]):
        idx = np.flatnonzero((mc == mois) & np.isfinite(y))
        if len(idx):
            z[idx] = (y[idx] <= np.quantile(y[idx], 0.1)).astype(np.float64)
    return z


def entrainer_logit(X: np.ndarray, z: np.ndarray, mc: np.ndarray, annee: int) -> dict:
    """Calibre la pénalité par log-vraisemblance sur les mois de validation de f-132."""
    fin, dv, fv = RM.calendrier(annee)
    tr = (mc >= VR.DEBUT_TRAIN) & (mc <= fin) & np.isfinite(z)
    va = (mc >= dv) & (mc <= fv) & np.isfinite(z)
    assert fv < VR.m(f"{annee}-01") and tr.any() and va.any()
    scaler = StandardScaler().fit(X[tr])
    xt, xv = scaler.transform(X[tr]), scaler.transform(X[va])
    fits = []
    for c in PENALITES_LOGIT:
        mod = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=150, tol=1e-4)
        mod.fit(xt, z[tr])
        perte = log_loss(z[va], mod.predict_proba(xv)[:, 1], labels=[0, 1])
        fits.append((perte, c, mod))
    perte, c, mod = min(fits, key=lambda x: (x[0], x[1]))
    return {"scaler": scaler, "modele": mod, "penalite": c, "log_loss": perte, "fin_validation": fv}


def predire_logit(X: np.ndarray, indices: np.ndarray, modeles: list[dict]) -> np.ndarray:
    """Moyenne des probabilités des trois dernières estimations."""
    return np.mean([d["modele"].predict_proba(d["scaler"].transform(X[indices]))[:, 1]
                    for d in modeles], axis=0)


def previsions_logit(periode: str) -> pd.DataFrame:
    """Probabilités point dans le temps de f-310, indexées par titre et fin de mois."""
    chemin = CACHE / "previsions" / f"{periode}_{F310}.parquet"
    if chemin.exists():
        return pd.read_parquet(chemin)
    cles, X, _ = M.rangs_mensuels()
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    eom = VR.mois(cles["eom"])
    borne = VR.m("2020-12" if periode != "test" else "2026-08")
    z = cible_decile(cles, borne)
    anciens, morceaux = {}, []
    for annee in RM.ANNEES[periode]:
        idx = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            idx = idx[eom[idx] <= VR.m("2026-07")]
        mods = []
        for a in range(max(2017, annee - 2), annee + 1):
            if a not in anciens:
                anciens[a] = entrainer_logit(X, z, mc, a)
            assert anciens[a]["fin_validation"] < mc[idx].min()
            mods.append(anciens[a])
        out = cles.loc[idx, ["permno", "eom"]].copy()
        out["proba_perdant"] = predire_logit(X, idx, mods)
        morceaux.append(out)
    pred = pd.concat(morceaux, ignore_index=True)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(chemin, index=False)
    return pred


def previsions_familles(periode: str, groupes: dict[str, np.ndarray] | None = None,
                         rangs: bool = True) -> pd.DataFrame:
    """Ridge par famille, pénalité annuelle et trois estimations, puis moyenne des rangs."""
    chemin = CACHE / "previsions" / f"{periode}_{F312}.parquet"
    if groupes is None and rangs and chemin.exists():
        return pd.read_parquet(chemin)
    cles, X, noms = M.rangs_mensuels()
    groupes = groupes or familles(noms)
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    eom = VR.mois(cles["eom"])
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64).copy()
    y[mc > VR.m("2020-12" if periode != "test" else "2026-08")] = np.nan
    sommes = {fam: VR.Sommes(X[:, cols], y, np.ones(len(y)), mc) for fam, cols in groupes.items()}
    anciens = {fam: {} for fam in groupes}
    morceaux = []
    for annee in RM.ANNEES[periode]:
        idx = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            idx = idx[eom[idx] <= VR.m("2026-07")]
        pred = []
        for fam, cols in groupes.items():
            mods = []
            for a in range(max(2017, annee - 2), annee + 1):
                if a not in anciens[fam]:
                    anciens[fam][a] = RM.apprendre(sommes[fam], a)
                assert RM.calendrier(a)[2] < mc[idx].min()
                mods.append(anciens[fam][a])
            x = RM.moyenne_previsions(X[:, cols], idx, mods)
            if rangs:
                for mois in np.unique(eom[idx]):
                    j = eom[idx] == mois
                    x[j] = 2 * (rankdata(x[j], method="average") - 1) / max(j.sum() - 1, 1) - 1
            pred.append(x)
        out = cles.loc[idx, ["permno", "eom"]].copy()
        out["ridge"] = np.mean(pred, axis=0)
        morceaux.append(out)
    resultat = pd.concat(morceaux, ignore_index=True)
    if groupes is not None and len(groupes) == 7 and rangs:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        resultat.to_parquet(chemin, index=False)
    return resultat


def choisir_shorts(s, elig_long, elig_short, w_actuel, ctx, pp, actif: bool = True):
    """Filtre médian sur les probabilités, puis classement f-132 et complément si besoin."""
    if not actif:
        longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
        elig_short = elig_short.copy()
        elig_short[longs] = False
        shorts = PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
        return longs, shorts
    proba = ctx["proba_perdant"]
    vendables = elig_short & np.isfinite(proba)
    seuil = np.median(proba[vendables]) if vendables.any() else np.inf
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short = elig_short.copy()
    elig_short[longs] = False
    filtres = elig_short & vendables & (proba > seuil)
    if filtres.sum() >= pp.n_short:
        shorts = PF.choisir_jambe(s, filtres, w_actuel < 0, pp.n_short, pp.tampon, -1)
    else:
        ordre = PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
        shorts = np.concatenate([PF.choisir_jambe(s, filtres, w_actuel < 0, pp.n_short,
                                                  pp.tampon, -1),
                                 [j for j in ordre if not filtres[j]]])[:pp.n_short]
    return longs, shorts


def cible_visee(courante: np.ndarray, precedente: np.ndarray | None, ctx: dict, nav: float, pp,
                coefficient: float = POIDS_PRECEDENT) -> np.ndarray:
    """Moyenne des cibles, nombres de lignes, brut et neutralité réappliqués."""
    if coefficient == 0 or precedente is None:
        return courante.copy()
    w = (1 - coefficient) * courante + coefficient * precedente
    plafond = F4.plafond_lignes(ctx, nav, pp)
    admissible = (ctx["cote"] & np.isfinite(ctx["adv"]) & (ctx["adv"] > 0))
    vendable = admissible & (ctx["me_formation"] >= C.MANDAT.plancher_short_me) & (ctx["me_eom"] >= C.MANDAT.plancher_short_me)
    w[~admissible] = 0
    w[(w < 0) & ~vendable] = 0
    il = np.flatnonzero(w > 0)
    ic = np.flatnonzero(w < 0)
    il = il[np.argsort(-w[il], kind="stable")[:pp.n_long]]
    ic = ic[np.argsort(w[ic], kind="stable")[:pp.n_short]]
    cible = np.zeros_like(w)
    cible[il] = w[il]
    cible[ic] = w[ic]
    for ids, brut in ((il, courante[courante > 0].sum()), (ic, -courante[courante < 0].sum())):
        if len(ids):
            cible[ids] *= brut / abs(cible[ids].sum())
    ids = np.flatnonzero(cible)
    if len(ids):
        A = F4.matrice_expositions(ctx)[:, ids]
        cible[ids] = PF.ajuster_facteurs(cible[ids], A, plafond[ids], np.abs(cible[ids]).sum())
    return cible


def cibler_vise(journal: list, coefficient: float = POIDS_PRECEDENT):
    """Cible mensuelle lissée avant la bande de f-271."""
    precedent = None
    def cibler(ctx, w, nav, pp):
        nonlocal precedent
        brut, _ = PF.cibles(ctx, w, nav, replace(pp, bande=""))
        vise = cible_visee(brut, precedent, ctx, nav, pp, coefficient)
        precedent = brut.copy()
        plafond = F4.plafond_lignes(ctx, nav, pp)
        cible, info = BP.appliquer(vise, w, ctx, plafond, pp)
        K.verifier_neutralite(cible, ctx, pp.neutralite, ctx["date"])
        K.verifier_livre(cible, np.where(cible < 0, ctx["me_formation"], np.inf), ctx["date"])
        journal.append({"date": ctx["date"], "repli_formation": 0})
        return cible, info
    return cibler


def preparer(periode: str, nom: str) -> dict:
    """Contextes f-271 ; f-310 ajoute des probabilités, f-312 remplace le score."""
    if nom == F312:
        pred = previsions_familles(periode)
        return B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    prep = SK.preparer(periode)
    if nom == F310:
        proba = previsions_logit(periode)
        j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
        dates = prep["dates"]
        for eom, g in proba.groupby("eom"):
            f = int(np.searchsorted(dates, eom, side="right"))
            if f not in prep["formations"]:
                continue
            v = np.full(len(j_de), np.nan)
            gg = g[g["permno"].isin(j_de)]
            v[gg["permno"].map(j_de).to_numpy()] = gg["proba_perdant"].to_numpy()
            prep["formations"][f]["proba_perdant"] = v
            prep["formations"][f]["choix_jambes"] = choisir_shorts
    return prep


def chemin_serie(periode: str, nom: str):
    return CACHE / "series" / f"{periode}_{nom}.pkl"


def serie(periode: str, nom: str) -> dict:
    """Lit la série locale ou les archives de contexte déjà calculées."""
    if nom == "F04":
        return RM.lire_serie(periode, "F04")
    if nom == "f-132":
        return RM.lire_serie(periode, RM.LIGNE_F132 if hasattr(RM, "LIGNE_F132") else RM.LIGNES[-1])
    if nom == BASE:
        return SK.serie(periode, BASE)
    return pickle.loads(chemin_serie(periode, nom).read_bytes())


def simuler(periode: str, nom: str) -> dict:
    """Une variante dans le moteur f-271, sans repli accepté."""
    prep = preparer(periode, nom)
    pp = SK.parametres()
    jambes, formations = [], []
    p = SK.avec_crochet(prep, BASE, pp, jambes)
    cibleur = cibler_vise(formations) if nom == F311 else SK.cibler_avec_repli(formations)
    poches, obj = SK.poches(periode, p, cibleur)
    from . import moteur_rythmes as MR
    lignes = [] if nom == F310 else None
    res = MR.simuler(p, poches, pp, C.ParamsCouts(), nom=nom, fin=F4.PERIODES[periode][1], rendement_total=True,
                     lignes=lignes)
    res["dates"] = p["dates"]
    garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
             "initiales": F4.initiales(res, obj), "jambes": pd.DataFrame(jambes),
             "journal_formations": pd.DataFrame(formations),
             "annuel": O.annuel(res).assign(ligne=nom, periode=periode)}
    if nom == F310:
        garde["lignes"] = lignes
        garde["dates"] = p["dates"]
    chemin = chemin_serie(periode, nom)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(pickle.dumps(garde))
    return garde


def controles() -> dict:
    """Reproduit f-271 avec les trois leviers neutralisés avant toute validation."""
    import hashlib
    from . import moteur_rythmes as MR
    SORTIE.mkdir(parents=True, exist_ok=True)
    noms = M.rangs_mensuels()[2]
    groupes = familles(noms)
    affectation = {fam: [noms[i] for i in ids] for fam, ids in groupes.items()}
    texte = json.dumps(affectation, ensure_ascii=False, sort_keys=True)
    resultat = {"familles_sha256": hashlib.sha256(texte.encode()).hexdigest(),
                "familles_tailles": {k: len(v) for k, v in affectation.items()}}
    for periode in ("v1718", "v1920"):
        pp = SK.parametres()
        prep = SK.preparer(periode)
        ref = SK.serie(periode, BASE)["jour"]
        p = SK.avec_crochet(prep, BASE, pp, [])
        poches, _ = SK.poches(periode, p, cibler_vise([], coefficient=0.0))
        res = MR.simuler(p, poches, pp, C.ParamsCouts(), nom="controle_cible_nulle",
                         fin=F4.PERIODES[periode][1], rendement_total=True)
        resultat[f"cible_nulle_{periode}"] = SK.ecart_vl(res["jour"], ref)
        prep_filtre = SK.preparer(periode)
        for ctx in prep_filtre["formations"].values():
            ctx["choix_jambes"] = lambda s, el, es, w, c, p: choisir_shorts(s, el, es, w, c, p, actif=False)
        res2, _, _, _ = SK.simuler(BASE, periode, prep_filtre)
        resultat[f"filtre_inactif_{periode}"] = SK.ecart_vl(res2["jour"], ref)
        pred = previsions_familles(periode, {"unique": np.arange(len(noms))}, rangs=False)
        base = RM.previsions(periode, RM.LIGNES[-1])
        assert pred[["permno", "eom"]].equals(base[["permno", "eom"]])
        resultat[f"famille_unique_{periode}"] = float(np.max(np.abs(pred["ridge"] - base["ridge"])))
    assert all(v == 0.0 for k, v in resultat.items() if k.startswith(("cible_nulle_", "filtre_inactif_", "famille_unique_")))
    (SORTIE / "controles.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2))
    (SORTIE / "familles.json").write_text(json.dumps(affectation, ensure_ascii=False, indent=2))
    return resultat


def lire(periode: str, nom: str) -> dict:
    return SK.joindre([serie(p, nom) for p in ("v1718", "v1920")]) if periode == "2017-2020" else serie(periode, nom)


def table(periode: str) -> pd.DataFrame:
    """Table des mesures et t apparié contre f-271."""
    ref = lire(periode, BASE)["jour"]
    lignes = []
    for nom in CONTEXTES + VARIANTES:
        s = lire(periode, nom)
        d = {"periode": periode, "ligne": nom, **SK.mesurer_serie(s), "note": ""}
        if nom != BASE:
            d.update(F4.t_contre(s["jour"], ref))
        lignes.append(d)
    return pd.DataFrame(lignes)


def choisir(t: pd.DataFrame) -> dict:
    """Choix durci sur 2017-2020 regroupés, avant le test."""
    r = t.set_index("ligne")
    base = float(r.loc[BASE, "IR_net"])
    candidats = {}
    for nom in VARIANTES:
        x = r.loc[nom]
        ok = (x["t_diff"] >= 1.5 and abs(x["beta_quotidien"]) <= 0.10
              and abs(x["beta_mensuel"]) <= 0.10 and x["rotation_9.3_%/an"] < 400
              and x["IR_net"] >= base + 0.10 and not x.get("replis_formation", 0)
              and not x.get("replis_jambe", 0) and not x.get("note", ""))
        candidats[nom] = {"eligible": bool(ok), "IR_net": float(x["IR_net"]), "t": float(x["t_diff"])}
    admis = [n for n in VARIANTES if candidats[n]["eligible"]]
    admis.sort(key=lambda n: (-r.loc[n, "IR_net"], r.loc[n, "frais_%VL/an"], n))
    return {"ligne": admis[0] if admis else BASE, "base": base, "candidats": candidats}


def reussite_shorts(s: dict) -> dict:
    """Réussite et gain/perte des shorts, chaque ligne comptée une fois par mois."""
    morceaux = []
    dates = s["dates"]
    for t, idx, w, r in s["lignes"]:
        court = w < 0
        if court.any():
            morceaux.append(pd.DataFrame({"mois": dates[t].to_period("M"), "j": idx[court],
                                          "contribution": w[court] * r[court]}))
    d = pd.concat(morceaux, ignore_index=True).groupby(["mois", "j"])["contribution"].sum()
    gagne = d > 0
    return {"lignes_mois": int(len(d)), "taux_reussite": float(gagne.mean()),
            "gain_sur_perte": float(d[gagne].mean() / -d[~gagne].mean())}


def valider() -> dict:
    """Calcule les deux blocs de validation et écrit le choix, sans accès au test."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    noms = M.rangs_mensuels()[2]
    groupes = familles(noms)
    affectation = {fam: [noms[i] for i in ids] for fam, ids in groupes.items()}
    (SORTIE / "familles.json").write_text(json.dumps(affectation, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in ("v1718", "v1920"):
        for nom in VARIANTES:
            simuler(p, nom)
        table(p).to_csv(SORTIE / f"{p}.csv", index=False)
    t = table("2017-2020")
    t.to_csv(SORTIE / "regroupe.csv", index=False)
    ch = choisir(t)
    (SORTIE / "choix.json").write_text(json.dumps(ch, ensure_ascii=False, indent=2), encoding="utf-8")
    return ch


def test(lecture: str) -> None:
    """Lecture groupée unique du test, après choix committé."""
    ch = SORTIE / "choix.json"
    suivi = subprocess.run(["git", "status", "--porcelain", "--", str(ch)], capture_output=True, text=True)
    assert ch.exists() and not suivi.stdout.strip()
    assert subprocess.run(["git", "ls-files", "--error-unmatch", str(ch)], capture_output=True).returncode == 0
    horodatage = SORTIE / "test_horodatage.json"
    assert not horodatage.exists()
    h = {"lecture": lecture, "debut": datetime.now().isoformat(timespec="seconds"),
         "choix": json.loads(ch.read_text())["ligne"]}
    horodatage.write_text(json.dumps(h, ensure_ascii=False, indent=2))
    for nom in VARIANTES:
        simuler("test", nom)
    table("test").to_csv(SORTIE / "test.csv", index=False)
    (SORTIE / "reussite_shorts_f310.json").write_text(json.dumps(reussite_shorts(serie("test", F310)), indent=2))
    an = pd.concat([serie("test", nom)["annuel"] for nom in CONTEXTES + VARIANTES], ignore_index=True)
    an.to_csv(SORTIE / "test_annuel.csv", index=False)
    h["fin"] = datetime.now().isoformat(timespec="seconds")
    horodatage.write_text(json.dumps(h, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("controles", "valider", "test"))
    a.add_argument("--lecture", default="")
    args = a.parse_args()
    print(controles() if args.etape == "controles" else valider() if args.etape == "valider" else test(args.lecture))
