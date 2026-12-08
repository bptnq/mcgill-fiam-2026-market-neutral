"""Seuils de sortie par jambe et seuil d'entrée sur f-271."""
from __future__ import annotations

import argparse
import json
import subprocess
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

SORTIE = C.SORTIES / "tampon_asym"
CACHE = C.CACHE / "tampon_asym"
ORIGINE = "f-271_budget_risque"
VARIANTES = ("f-320_short8", "f-321_short3", "f-322_entree_moitie")
PARAMETRES = {ORIGINE: (5.0, 5.0, False), VARIANTES[0]: (5.0, 8.0, False),
              VARIANTES[1]: (5.0, 3.0, False), VARIANTES[2]: (5.0, 5.0, True)}
NOMS = ("F04", "f-132", ORIGINE, *VARIANTES)
REGLE = "JOURNAL.md, 25/10 09:22, commit 8ae3921"


def choisir_jambe(signal, eligible, deja, n, tampon, sens, entree_moitie=False, minimum=100):
    """Conserve les tenus dans le seuil de sortie, puis remplit par rang."""
    idx = np.flatnonzero(eligible)
    ordre = idx[np.argsort(-sens * signal[idx], kind="stable")]
    rang = {int(j): i for i, j in enumerate(ordre)}
    gardes = [int(j) for j in np.flatnonzero(deja) if int(j) in rang and rang[int(j)] < tampon * n]
    gardes.sort(key=rang.get)
    pris = set(gardes[:n])
    seuil = (n + 1) // 2 if entree_moitie and np.any(deja) else n
    for j in ordre[:seuil]:
        if len(pris) >= n:
            break
        pris.add(int(j))
    derogations = 0
    plancher = min(n, minimum) if entree_moitie and np.any(deja) else n
    if len(pris) < plancher:
        for j in ordre[seuil:]:
            if len(pris) >= plancher:
                break
            if int(j) not in pris:
                pris.add(int(j))
                derogations += int(entree_moitie)
    return np.array(sorted(pris, key=rang.get), dtype=np.int64), derogations


def crochet_noms(nom: str, journal: list):
    """Crochet de portefeuille.cibles, après neutralisation du signal."""
    tl, ts, entree = PARAMETRES[nom]

    def calcul(s, elig_long, elig_short, w, ctx, pp):
        longs, dl = choisir_jambe(s, elig_long, w > 0, pp.n_long, tl, 1, entree)
        elig_short[longs] = False
        shorts, ds = choisir_jambe(s, elig_short, w < 0, pp.n_short, ts, -1, entree)
        journal.append({"date": str(ctx["date"]), "seance": int(ctx["seance"]),
                        "derogations_long": dl, "derogations_short": ds})
        return longs, shorts
    return calcul


def chemin(periode: str, nom: str):
    """Archive d'une série hors dépôt."""
    return CACHE / f"{periode}_{nom}.pkl"


def simuler(periode: str, nom: str, prep: dict | None = None) -> dict:
    """Simule f-271 avec son seul crochet de noms modifié."""
    if nom not in PARAMETRES:
        raise ValueError(nom)
    prep = prep if prep is not None else SK.preparer(periode)
    pp = SK.parametres()
    jj, jf, jn = [], [], []
    poids = SK.crochet(SK.BUDGET, prep["R"], pp, jj)
    noms = crochet_noms(nom, jn)
    p = {**prep, "formations": {f: {**ctx, "poids_depart": poids, "choix_jambes": noms}
                                for f, ctx in prep["formations"].items()}}
    po, obj = SK.poches(periode, p, SK.cibler_avec_repli(jf))
    res = MR.simuler(p, po, pp, C.ParamsCouts(), nom=nom,
                     fin=SK.PERIODES[periode][1], rendement_total=True)
    res["dates"] = p["dates"]
    return {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
            "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
            "jambes": pd.DataFrame(jj), "journal_formations": pd.DataFrame(jf),
            "journal_noms": pd.DataFrame(jn)}


def lire(periode: str, nom: str) -> dict:
    """Joint les deux blocs de validation, chacun parti à livre vide."""
    if periode == "2017-2020":
        return SK.joindre([lire(p, nom) for p in SK.VALIDATION])
    if nom in ("F04", "f-132"):
        return SK.serie(periode, nom)
    return F4.lire_pickle(chemin(periode, nom))


def executer(periode: str, nom: str) -> str:
    """Archive la série, ou retourne le refus du mandat."""
    try:
        F4.ecrire_pickle(simuler(periode, nom), chemin(periode, nom))
        return ""
    except K.Violation as exc:
        return f"refusé par les contrôles : {exc}"


def table(periode: str, notes: dict | None = None) -> pd.DataFrame:
    """Mesures et différence active nette appariée face à f-271."""
    notes = notes or {}
    ref = lire(periode, ORIGINE)["jour"]
    lignes = []
    for nom in NOMS:
        d = {"periode": periode, "ligne": nom, "note": notes.get(nom, "")}
        if not d["note"]:
            s = lire(periode, nom)
            d.update(SK.mesurer_serie(s))
            if nom != ORIGINE:
                d.update(F4.t_contre(s["jour"], ref))
            if "journal_noms" in s and len(s["journal_noms"]):
                d["derogations_entree"] = int(s["journal_noms"][["derogations_long", "derogations_short"]].sum().sum())
        lignes.append(d)
    return pd.DataFrame(lignes)


def choisir(t: pd.DataFrame) -> dict:
    """Applique les seuils gelés aux 48 mois regroupés."""
    a = t.set_index("ligne")
    ir_ref = float(a.loc[ORIGINE, "IR_net"])
    bilan = {}
    for nom in VARIANTES:
        r = a.loc[nom]
        checks = {"t": bool(r["t_diff"] >= 1.5),
                  "betas": bool(abs(r["beta_quotidien"]) <= .10 and abs(r["beta_mensuel"]) <= .10),
                  "rotation": bool(r["rotation_9.3_%/an"] < 400),
                  "marge": bool(r["IR_net"] >= ir_ref + .10), "sans_refus": not bool(r["note"])}
        bilan[nom] = {"admissible": all(checks.values()), "criteres": checks,
                      "IR_net": float(r["IR_net"]), "t_diff": float(r["t_diff"]), "note": r["note"]}
    eligibles = sorted((n for n in VARIANTES if bilan[n]["admissible"]),
                       key=lambda n: (-a.loc[n, "IR_net"], a.loc[n, "frais_%VL/an"], n))
    return {"ligne": eligibles[0] if eligibles else ORIGINE, "IR_net_f271": ir_ref,
            "candidats": bilan, "eligibles": eligibles}


def point_dans_le_temps(prep: dict, annee: int) -> dict:
    """Bruit futur sans effet sur les noms ni le budget de risque."""
    f = SK.premiere_formation(prep, annee)
    pp = SK.parametres()
    longs, shorts, s, ctx = SK.jambes_formation(prep, f, pp)
    R = prep["R"]
    autre = np.array(R, copy=True)
    autre[f:] = np.random.default_rng(20261025).normal(0, .05, autre[f:].shape)
    noms = {}
    for nom in PARAMETRES:
        a = crochet_noms(nom, [])(s, np.ones(len(s), bool), np.ones(len(s), bool),
                                   np.zeros(len(s)), ctx, pp)
        b = crochet_noms(nom, [])(s, np.ones(len(s), bool), np.ones(len(s), bool),
                                   np.zeros(len(s)), ctx, pp)
        noms[nom] = all(np.array_equal(x, y) for x, y in zip(a, b))
    ia = SK.crochet(SK.BUDGET, R, pp, [])(s, longs, shorts, ctx)
    ib = SK.crochet(SK.BUDGET, autre, pp, [])(s, longs, shorts, ctx)
    idx = np.r_[longs, shorts]
    ok = bool(ctx["fin_info"] < f and np.array_equal(ia[idx], ib[idx]) and all(noms.values()))
    return {"seance": int(f), "fin_info": int(ctx["fin_info"]), "noms": noms,
            "poids_identiques": bool(np.array_equal(ia[idx], ib[idx])), "ok": ok}


def controles() -> dict:
    """Vérifie calendrier, sélection et reprise exacte de f-271."""
    SK.version_skfolio()
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = {}
    for p, annee in (("v1718", 2017), ("v1920", 2019)):
        prep = SK.preparer(p)
        out[f"point_{annee}"] = point_dans_le_temps(prep, annee)
        s = simuler(p, ORIGINE, prep)
        ecart = SK.ecart_vl(s["jour"], SK.serie(p, SK.BUDGET)["jour"])
        out[f"reprise_{p}"] = {"ecart_relatif_VL_max": ecart, "ok": bool(ecart == 0.0)}
        F4.ecrire_pickle(s, chemin(p, ORIGINE))
    out["ok"] = all(v["ok"] for v in out.values())
    F4.ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit(f"contrôles échoués : {out}")
    return out


def validation() -> dict:
    """Simule les variantes seulement après le contrôle et écrit le choix."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("test déjà lu")
    if not json.loads((SORTIE / "controles.json").read_text())["ok"]:
        raise SystemExit("contrôles absents ou échoués")
    notes = {}
    for p in SK.VALIDATION:
        for nom in VARIANTES:
            note = executer(p, nom)
            notes[nom] = "; ".join(x for x in (notes.get(nom, ""), note) if x)
    for p in (*SK.VALIDATION, "2017-2020"):
        t = table(p, notes)
        O.ecrire_atomique(t, SORTIE / f"{p}.csv")
    ch = choisir(t)
    ch.update(regle=REGLE, periode_de_choix="2017-2020 regroupés face à f-271",
              ecrit_le=datetime.now().isoformat(timespec="seconds"),
              empreinte_regroupe=O.empreinte(SORTIE / "2017-2020.csv"))
    F4.ecrire_json(SORTIE / "choix.json", ch)
    return ch


def choix_committe() -> dict:
    """Refuse le test tant que le choix n'est pas dans un commit."""
    f = SORTIE / "choix.json"
    if not f.exists() or subprocess.run(["git", "status", "--porcelain", "--", str(f)],
                                       capture_output=True, text=True).stdout.strip():
        raise SystemExit("choix non committé")
    if subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], capture_output=True).returncode:
        raise SystemExit("choix non suivi")
    return json.loads(f.read_text())


def test(lecture: str) -> pd.DataFrame:
    """Lecture groupée et unique des six lignes sur 2021-2026."""
    choix_committe()
    SK.version_skfolio()
    h = SORTIE / "test_horodatage.json"
    if h.exists():
        raise SystemExit("test déjà lu")
    debut = datetime.now().isoformat(timespec="seconds")
    F4.ecrire_json(h, {"lecture": lecture, "debut_lecture": debut})
    prep = SK.preparer("test")
    pit = point_dans_le_temps(prep, 2021)
    if not pit["ok"]:
        raise SystemExit("point dans le temps échoué")
    notes = {}
    for nom in PARAMETRES:
        notes[nom] = executer("test", nom)
    if notes[ORIGINE]:
        raise SystemExit(notes[ORIGINE])
    ecart = SK.ecart_vl(lire("test", ORIGINE)["jour"], SK.serie("test", SK.BUDGET)["jour"])
    if ecart != 0.0:
        raise SystemExit(f"reprise f-271 échouée : {ecart}")
    t = table("test", notes)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    annuels = pd.concat([lire("test", n)["annuel"].assign(ligne=n) for n in NOMS if not notes.get(n)],
                        ignore_index=True)
    O.ecrire_atomique(annuels, SORTIE / "test_annuel.csv")
    F4.ecrire_json(h, {"lecture": lecture, "debut_lecture": debut,
                      "fin_lecture": datetime.now().isoformat(timespec="seconds"),
                      "point_dans_le_temps_2021": pit, "reprise_f271": ecart, "lignes": NOMS})
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("controles", "validation", "test"))
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test" and not x.lecture:
        raise SystemExit("--lecture obligatoire")
    print({"controles": controles, "validation": validation,
           "test": lambda: test(x.lecture)}[x.etape]())
