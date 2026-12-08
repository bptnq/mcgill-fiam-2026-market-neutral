"""Trois variantes Ridge de f-271, règle préalable du JOURNAL.md du 25/10 à 08:36."""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import f04 as F4
from . import optimisation as O
from . import ridge_moyenne as RM
from . import skfolio_f132 as SK
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "ssrn_pistes"
CACHE = C.CACHE / "ssrn_pistes"
VARIANTES = ("f-300_persistance", "f-301_racine_cap", "f-302_combinaison")
BASE = SK.BUDGET
CONTEXTES = ("F04", "f-132", BASE)
PERIODES = ("v1718", "v1920", "test")


def penalite_rho(X: np.ndarray, permno: np.ndarray, eom: np.ndarray, mois_cible: np.ndarray,
                 debut: np.datetime64, fin: np.datetime64) -> np.ndarray:
    """Corrélation des rangs de deux mois successifs, les deux mois cibles dans l'entraînement."""
    paires_a, paires_b = [], []
    mois = np.unique(eom[(mois_cible >= debut) & (mois_cible <= fin)])
    for m in mois[1:]:
        avant = m - np.timedelta64(1, "M")
        if avant not in mois:
            continue
        ia = np.flatnonzero(eom == avant)
        ib = np.flatnonzero(eom == m)
        commun, a, b = np.intersect1d(permno[ia], permno[ib], return_indices=True)
        if len(commun):
            paires_a.append(ia[a]); paires_b.append(ib[b])
    if not paires_a:
        raise ValueError("aucune paire de mois dans l'entraînement")
    a = X[np.concatenate(paires_a)].astype(np.float64)
    b = X[np.concatenate(paires_b)].astype(np.float64)
    a -= a.mean(0); b -= b.mean(0)
    rho = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return 1 / np.maximum(0.2, np.nan_to_num(rho, nan=0.0))


def ajuster(tr: dict, va: dict, multiplicateur: np.ndarray | None = None) -> dict:
    """Même grille et même MSE de validation que le kit, diagonale Ridge par caractéristique."""
    if multiplicateur is None or np.array_equal(multiplicateur, np.ones(len(tr["sx"]))):
        return VR.ajuster(tr, va)
    n = tr["n"]
    mu = tr["sx"] / n
    sd = np.sqrt(np.maximum(np.diag(tr["sxx"]) / n - mu * mu, 0.0))
    sd[sd < 1e-12] = 1.0
    ym = tr["sy"] / n
    G = (tr["sxx"] - n * np.outer(mu, mu)) / np.outer(sd, sd)
    xy = (tr["sxy"] - n * mu * ym) / sd
    d = np.sqrt(multiplicateur)
    valeurs, vecteurs = np.linalg.eigh(G / np.outer(d, d))
    valeurs = np.maximum(valeurs, 0.0)
    z = vecteurs.T @ (xy / d)
    nv = va["n"]
    zz = (va["sxx"] - np.outer(va["sx"], mu) - np.outer(mu, va["sx"]) + nv * np.outer(mu, mu)) / np.outer(sd, sd)
    zy = (va["sxy"] - ym * va["sx"] - mu * va["sy"] + nv * mu * ym) / sd
    yy = va["syy"] - 2 * ym * va["sy"] + nv * ym * ym
    coefs = (vecteurs @ (z[:, None] / (valeurs[:, None] + VR.ALPHAS[None, :]))) / d[:, None]
    mse = (yy - 2 * zy @ coefs + np.sum(coefs * (zz @ coefs), axis=0)) / nv
    k = int(np.argmin(mse))
    return {"mu": mu, "sd": sd, "ym": ym, "b": coefs[:, k], "alpha": float(VR.ALPHAS[k]),
            "mse_val": float(mse[k]), "n_train": float(n), "rho_min": float((1 / multiplicateur).min())}


def donnees(periode: str):
    """Panel point dans le temps et sommes, cibles postérieures à 2020 masquées en validation."""
    cles, X, mc, se = RM.contexte("2020-12" if periode != "test" else "2026-08")
    me = VR.colonnes_panel(["me"])["me"].to_numpy(dtype=np.float64)
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64).copy()
    y[mc > VR.m("2020-12" if periode != "test" else "2026-08")] = np.nan
    eom = VR.mois(cles["eom"])
    poids = VR.poids_cap(me, eom, np.isfinite(y))
    sp = VR.Sommes(X, y, poids, mc)
    return cles, X, eom, mc, se, sp


def previsions(periode: str, nom: str) -> pd.DataFrame:
    """Moyenne des trois estimations annuelles, selon le calendrier exact de f-132."""
    chemin = CACHE / "previsions" / f"{periode}_{nom}.parquet"
    if chemin.exists():
        return pd.read_parquet(chemin)
    cles, X, eom, mc, se, sp = donnees(periode)
    permno = cles["permno"].to_numpy()
    pen = nom in (VARIANTES[0], VARIANTES[2])
    cap = nom in (VARIANTES[1], VARIANTES[2])
    morceaux, anciens = [], {}
    for annee in RM.ANNEES[periode]:
        indices = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            indices = indices[eom[indices] <= VR.m("2026-07")]
        modeles = []
        for a in range(max(2017, annee - 2), annee + 1):
            if a not in anciens:
                fin, dv, fv = RM.calendrier(a)
                debut = RM.debut_fenetre(fin, None)
                S = sp if cap else se
                multiplicateur = penalite_rho(X, permno, eom, mc, debut, fin) if pen else None
                anciens[a] = ajuster(S.total(debut, fin), S.total(dv, fv), multiplicateur)
                assert fv < mc[indices].min()
            modeles.append(anciens[a])
        out = cles.loc[indices, ["permno", "eom"]].copy()
        out["ridge"] = RM.moyenne_previsions(X, indices, modeles)
        morceaux.append(out)
    pred = pd.concat(morceaux, ignore_index=True)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(chemin, index=False)
    return pred


def chemin_serie(periode: str, nom: str):
    return CACHE / "series" / f"{periode}_{nom}.pkl"


def serie(periode: str, nom: str) -> dict:
    if nom == "F04":
        return RM.lire_serie(periode, "F04")
    if nom == "f-132":
        return RM.lire_serie(periode, RM.LIGNES[-1])
    if nom == BASE:
        return SK.serie(periode, BASE)
    return pickle.loads(chemin_serie(periode, nom).read_bytes())


def simuler(periode: str, nom: str) -> dict:
    """Moteur identique à f-271, seul le score est remplacé."""
    pred = previsions(periode, nom)
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    res, obj, jj, jf = SK.simuler(BASE, periode, prep)
    s = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
         "initiales": F4.initiales(res, obj), "jambes": jj, "journal_formations": jf,
         "annuel": O.annuel(res).assign(ligne=nom, periode=periode)}
    chemin = chemin_serie(periode, nom)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(pickle.dumps(s))
    return s


def lire(periode: str, nom: str) -> dict:
    return SK.joindre([serie(p, nom) for p in ("v1718", "v1920")]) if periode == "2017-2020" else serie(periode, nom)


def table(periode: str, noms=CONTEXTES + VARIANTES) -> pd.DataFrame:
    ref = lire(periode, BASE)["jour"]
    lignes = []
    for nom in noms:
        s = lire(periode, nom)
        d = {"periode": periode, "ligne": nom, **SK.mesurer_serie(s), "note": ""}
        if nom != BASE:
            d.update(F4.t_contre(s["jour"], ref))
        lignes.append(d)
    return pd.DataFrame(lignes)


def choisir(t: pd.DataFrame) -> dict:
    r = t.set_index("ligne")
    base = float(r.loc[BASE, "IR_net"])
    candidats = {}
    for nom in VARIANTES:
        x = r.loc[nom]
        ok = (x["t_diff"] >= 1.5 and abs(x["beta_quotidien"]) <= 0.10
              and abs(x["beta_mensuel"]) <= 0.10 and x["rotation_9.3_%/an"] < 400
              and x["IR_net"] >= base + 0.10 and not x.get("replis_formation", 0)
              and not x.get("replis_jambe", 0)
              and not (isinstance(x.get("note"), str) and bool(x["note"])))
        candidats[nom] = {"eligible": bool(ok), "IR_net": float(x["IR_net"]), "t": float(x["t_diff"])}
    admis = [n for n in VARIANTES if candidats[n]["eligible"]]
    admis.sort(key=lambda n: (-r.loc[n, "IR_net"], r.loc[n, "frais_%VL/an"], n))
    return {"ligne": admis[0] if admis else BASE, "base": base, "candidats": candidats}


def valider() -> dict:
    SORTIE.mkdir(parents=True, exist_ok=True)
    for p in ("v1718", "v1920"):
        for n in VARIANTES:
            simuler(p, n)
        table(p).to_csv(SORTIE / f"{p}.csv", index=False)
    t = table("2017-2020")
    t.to_csv(SORTIE / "regroupe.csv", index=False)
    ch = choisir(t)
    (SORTIE / "choix.json").write_text(json.dumps(ch, ensure_ascii=False, indent=2))
    return ch


def test(lecture: str) -> None:
    """Lecture groupée du test après commit du choix."""
    choix = SORTIE / "choix.json"
    assert choix.exists()
    for n in VARIANTES:
        simuler("test", n)
    table("test").to_csv(SORTIE / "test.csv", index=False)
    (SORTIE / "test_horodatage.json").write_text(json.dumps({"lecture": lecture, "choix": json.loads(choix.read_text())["ligne"]}))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("valider", "test"))
    a.add_argument("--lecture")
    x = a.parse_args()
    print(valider() if x.etape == "valider" else test(x.lecture))
