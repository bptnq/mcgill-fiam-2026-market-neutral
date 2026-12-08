"""Réglages isolés de f-271, choisis sur 2017-2020 face à f-132."""
from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from . import controles as K
from . import f04 as F4
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import skfolio_f132 as SK

SORTIE = C.SORTIES / "f271_reglages"
CACHE = C.CACHE / "f271_reglages"
ORIGINE = "f-271_budget_risque"
REFERENCE = "f-132"
VARIANTES = {"f-275_bande_tiers": (5.0, 1 / 3, 252),
            "f-276_tampon3": (3.0, 0.5, 252),
            "f-277_fenetre504": (5.0, 0.5, 504)}
REGLAGES = {ORIGINE: (5.0, 0.5, 252), **VARIANTES}
PERIODES = ("v1718", "v1920", "test")


def chemin(periode: str, nom: str):
    return CACHE / f"{periode}_{nom}.pkl"


def poids_depart(R: np.ndarray, pp, fenetre: int, journal: list):
    """Budget de risque de chaque jambe, à partir de la seule fenêtre antérieure à la formation."""
    if fenetre == 252:
        return SK.crochet(SK.BUDGET, R, pp, journal)

    def calcul(s, longs, shorts, ctx):
        iv = SK.inverse_vol(ctx, pp)
        out = iv.copy()
        for jambe, sens, nom in ((longs, 1.0, "long"), (shorts, -1.0, "short")):
            X, nobs = SK.fenetre(R, ctx["fin_info"], ctx["seance"], jambe, n=fenetre)
            d = {"date": ctx["date"], "seance": ctx["seance"], "jambe": nom,
                 "noms": len(jambe), "repli_jambe": 0}
            try:
                garde = nobs >= SK.MIN_OBS
                w = SK.poids_budget(X[:, garde])
                if not (np.isfinite(w).all() and w.sum() > 0 and (w >= 0).all()):
                    raise ValueError("poids de skfolio invalides")
                v = np.empty(len(jambe))
                v[garde] = w / w.sum()
                v[~garde] = np.median(v[garde])
                v = np.maximum(v / v.sum(), SK.PLANCHER_NUMERIQUE)
                w = v / v.sum()
                d.update(noms_courts=int((nobs < fenetre).sum()),
                         noms_sans_estimation=int((~garde).sum()), k=np.nan)
            except ImportError:
                raise
            except Exception as e:
                w = iv[jambe] / iv[jambe].sum()
                d.update(repli_jambe=1, erreur=f"{type(e).__name__}: {str(e)[:200]}")
            d["poids_max_depart"] = float(w.max())
            d["noms_effectifs"] = float(1 / np.sum(w ** 2))
            journal.append(d)
            out[jambe] = w
        return out
    return calcul


def simuler(periode: str, nom: str, prep: dict | None = None):
    """Simule une seule variante avec le moteur et les contrôles de f-271."""
    if nom not in REGLAGES:
        raise ValueError(nom)
    prep = prep if prep is not None else SK.preparer(periode)
    tampon, bande, fenetre = REGLAGES[nom]
    pp = replace(SK.parametres(), tampon=tampon, bande_valeur=bande)
    jj, jf = [], []
    crochet = poids_depart(prep["R"], pp, fenetre, jj)
    p = {**prep, "formations": {f: {**ctx, "poids_depart": crochet}
                                for f, ctx in prep["formations"].items()}}
    po, obj = SK.poches(periode, p, SK.cibler_avec_repli(jf))
    res = MR.simuler(p, po, pp, C.ParamsCouts(), nom=nom,
                     fin=SK.PERIODES[periode][1], rendement_total=True)
    res["dates"] = p["dates"]
    return {"jour": res["jour"], "rebal": res["rebal"],
            "formations": res["formations"], "initiales": F4.initiales(res, obj),
            "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
            "jambes": pd.DataFrame(jj), "journal_formations": pd.DataFrame(jf)}


def lire(periode: str, nom: str) -> dict:
    if periode == "2017-2020":
        return SK.joindre([lire(p, nom) for p in SK.VALIDATION])
    if nom in ("F04", REFERENCE):
        return SK.serie(periode, nom)
    if nom == ORIGINE and not chemin(periode, nom).exists():
        return SK.serie(periode, SK.BUDGET)
    return F4.lire_pickle(chemin(periode, nom))


def executer(periode: str, nom: str) -> dict:
    d = {"periode": periode, "ligne": nom, "note": ""}
    try:
        s = simuler(periode, nom)
        F4.ecrire_pickle(s, chemin(periode, nom))
    except K.Violation as e:
        d["note"] = f"refusé par les contrôles : {e}"
    return d


def table(periode: str, notes: dict | None = None) -> pd.DataFrame:
    notes = notes or {}
    ref = lire(periode, REFERENCE)["jour"]
    out = []
    for nom in ("F04", REFERENCE, *REGLAGES):
        d = {"periode": periode, "ligne": nom, "note": notes.get(nom, "")}
        if d["note"]:
            out.append(d)
            continue
        s = lire(periode, nom)
        d.update(SK.mesurer_serie(s))
        if nom != REFERENCE:
            d.update(F4.t_contre(s["jour"], ref))
        out.append(d)
    return pd.DataFrame(out)


def choisir(t: pd.DataFrame) -> dict:
    a = t.set_index("ligne")
    ir_ref = float(a.loc[REFERENCE, "IR_net"])
    bilan = {}
    for nom in VARIANTES:
        r = a.loc[nom]
        admis = bool(not r["note"] and r["t_diff"] >= 1.5
                     and abs(r["beta_quotidien"]) <= 0.10
                     and abs(r["beta_mensuel"]) <= 0.10
                     and r["rotation_9.3_%/an"] < 400
                     and r["IR_net"] >= ir_ref + 0.10)
        bilan[nom] = {"admissible": admis, "IR_net": float(r["IR_net"]),
                      "t_diff": float(r["t_diff"]), "note": r["note"]}
    eligibles = sorted((n for n in VARIANTES if bilan[n]["admissible"]),
                       key=lambda n: (-a.loc[n, "IR_net"], a.loc[n, "frais_%VL/an"], n))
    return {"ligne": eligibles[0] if eligibles else REFERENCE,
            "IR_net_f132": ir_ref, "candidats": bilan, "eligibles": eligibles}


def point_dans_le_temps(prep: dict, annee: int) -> dict:
    f = SK.premiere_formation(prep, annee)
    longs, shorts, s, ctx = SK.jambes_formation(prep, f, SK.parametres())
    R = prep["R"]
    autre = np.array(R, copy=True)
    autre[f:] = np.random.default_rng(20261025).normal(0, .05, autre[f:].shape)
    idx = np.concatenate([longs, shorts])
    out = {"seance": int(f), "fin_info": int(ctx["fin_info"]), "fenetres": {}}
    for n in (252, 504):
        a, obs = SK.fenetre(R, ctx["fin_info"], f, idx, n=n)
        b, _ = SK.fenetre(autre, ctx["fin_info"], f, idx, n=n)
        wa = poids_depart(R, SK.parametres(), n, [])(s, longs, shorts, ctx)
        wb = poids_depart(autre, SK.parametres(), n, [])(s, longs, shorts, ctx)
        out["fenetres"][str(n)] = {"identique": bool(np.array_equal(a, b) and np.array_equal(wa[idx], wb[idx])),
                                     "premiere_seance": int(ctx["fin_info"] - n + 1),
                                     "observations_min": int(obs.min())}
    try:
        SK.fenetre(R, f, f, idx, n=504)
        out["seance_decision_refusee"] = False
    except K.Violation:
        out["seance_decision_refusee"] = True
    out["ok"] = bool(out["fin_info"] < f and out["seance_decision_refusee"]
                     and all(v["identique"] for v in out["fenetres"].values()))
    return out


def controles() -> dict:
    SK.version_skfolio()
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = {}
    for p, annee in (("v1718", 2017), ("v1920", 2019)):
        prep = SK.preparer(p)
        out[f"point_{annee}"] = point_dans_le_temps(prep, annee)
        s = simuler(p, ORIGINE, prep)
        ecart = SK.ecart_vl(s["jour"], SK.serie(p, SK.BUDGET)["jour"])
        out[f"reprise_{p}"] = {"ecart_relatif_VL_max": ecart, "ok": bool(ecart == 0)}
        F4.ecrire_pickle(s, chemin(p, ORIGINE))
    out["ok"] = all(v["ok"] for v in out.values())
    F4.ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit(f"contrôles échoués : {out}")
    return out


def validation() -> dict:
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("test déjà lu")
    ctl = json.loads((SORTIE / "controles.json").read_text())
    if not ctl["ok"]:
        raise SystemExit("contrôles échoués")
    notes = {}
    for p in SK.VALIDATION:
        for n in VARIANTES:
            d = executer(p, n)
            notes[n] = (notes.get(n, "") + "; " + d["note"]).strip("; ")
    for p in (*SK.VALIDATION, "2017-2020"):
        t = table(p, notes)
        O.ecrire_atomique(t, SORTIE / f"{p}.csv")
    ch = choisir(t)
    ch.update(regle="JOURNAL.md, 25/10 08:23, commit 3a50985",
              periode_de_choix="2017-2020 regroupés face à f-132",
              ecrit_le=datetime.now().isoformat(timespec="seconds"),
              empreinte_regroupe=O.empreinte(SORTIE / "2017-2020.csv"))
    F4.ecrire_json(SORTIE / "choix.json", ch)
    return ch


def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("choix absent")
    if subprocess.run(["git", "status", "--porcelain", "--", str(f)],
                      capture_output=True, text=True).stdout.strip():
        raise SystemExit("choix non committé")
    if subprocess.run(["git", "ls-files", "--error-unmatch", str(f)],
                      capture_output=True).returncode:
        raise SystemExit("choix non suivi")
    return json.loads(f.read_text())


def test(lecture: str) -> pd.DataFrame:
    choix_committe()
    h = SORTIE / "test_horodatage.json"
    if h.exists():
        raise SystemExit("test déjà lu")
    F4.ecrire_json(h, {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")})
    prep = SK.preparer("test")
    pit = point_dans_le_temps(prep, 2021)
    if not pit["ok"]:
        raise SystemExit("point dans le temps échoué")
    notes = {}
    for n in REGLAGES:
        d = executer("test", n)
        notes[n] = d["note"]
        if n == ORIGINE and not d["note"]:
            ecart = SK.ecart_vl(lire("test", n)["jour"], SK.serie("test", SK.BUDGET)["jour"])
            if ecart != 0:
                raise SystemExit(f"reprise f-271 échouée : {ecart}")
    t = table("test", notes)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    annuel = pd.concat([lire("test", n)["annuel"].assign(ligne=n)
                        for n in ("F04", REFERENCE, *REGLAGES) if not notes.get(n)], ignore_index=True)
    O.ecrire_atomique(annuel, SORTIE / "test_annuel.csv")
    F4.ecrire_json(h, {"lecture": lecture, "debut_lecture": json.loads(h.read_text())["debut_lecture"],
                      "fin_lecture": datetime.now().isoformat(timespec="seconds"),
                      "point_dans_le_temps_2021": pit, "reprise_f271": 0.0})
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "validation", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test" and not x.lecture:
        raise SystemExit("--lecture obligatoire")
    print({"controles": controles, "validation": validation,
           "test": lambda: test(x.lecture)}[x.etape]())
