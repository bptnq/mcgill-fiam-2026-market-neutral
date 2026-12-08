"""Enchaînement complet : données -> modèle -> réglage sur validation -> backtests -> rapport.

    uv run python -m kit.pipeline            # tout, en réutilisant les caches
    uv run python -m kit.pipeline --force    # tout recalculer

Durée sur ce Mac : moins de deux minutes une fois les caches construits.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from . import agent as A
from . import attribution as AT
from . import backtest as B
from . import config as C
from . import diagnostics as G
from . import modele as M
from . import positions as PO
from . import rapport as RP
from . import resume as RS


def synthese(res: dict, res_prudent: dict | None = None) -> dict:
    """Une ligne de comparaison entre variantes (mêmes définitions que le tableau 9.1)."""
    j = res["jour"]
    s_net = RP.stats_serie(j["r_net"], j)
    s_brut = RP.stats_serie(j["r_brut"], j)
    ans = len(j) / 252
    rb = res["rebal"]
    out = {
        "variante": res["nom"],
        "IR_avant_couts": round(s_brut["ir"], 3),
        "IR_net": round(s_net["ir"], 3),
        "beta_quotidien": round(s_net["beta_j"], 3),
        "beta_mensuel": round(s_net["beta_m"], 3),
        "vol_%": round(100 * s_net["vol"], 1),
        "TCAC_net_%": round(100 * s_net["tcac"], 2),
        "valeur_finale_Md$": round(s_net["fin"], 3),
        "rotation_par_rebal_%": round(100 * rb.loc[rb["motif"] == "programme", "rotation"].mean(), 1),
        "rotation_annuelle_%": round(100 * rb["rotation"].sum() / ans, 0),
        "cout_trading_%VL/an": round(100 * j["cout_trading"].sum() / ans, 2),
        "cout_emprunt_%VL/an": round(100 * j["emprunt"].sum() / ans, 2),
        "lignes_moy": round(j["n"].mean(), 0),
        "brut_moy_%": round(100 * j["brut"].mean(), 0),
        "net_moy_%": round(100 * j["net"].mean(), 1),
    }
    if res_prudent is not None:
        jp = res_prudent["jour"]
        out["IR_net_emprunt_prudent"] = round(RP.stats_serie(jp["r_net"], jp)["ir"], 3)
    return out


def regler_sur_validation(pp: C.ParamsPortefeuille, pc: C.ParamsCouts) -> tuple[C.ParamsPortefeuille, pd.DataFrame]:
    """Choisit tampon et capacité sur 2019-2020 (prévisions de validation), jamais sur le test."""
    pv = pd.read_parquet(C.SORTIES / "predictions_validation.parquet")
    prep_v = B.preparer(pv, pp.signal, debut="2019-01-01")
    lignes = []
    for tampon in [1.0, 1.5, 2.0, 3.0]:
        for jours in [0.05, 0.10, 0.25]:
            essai = replace(pp, tampon=tampon, max_jours_adv=jours)
            try:
                r = B.simuler(prep_v, essai, pc, nom="validation", fin="2020-12-31",
                              rendement_total=C.RENDEMENT_TOTAL_PIPELINE_F03)
            except AssertionError as e:          # contrainte impossible à tenir : on l'écrit
                lignes.append({"tampon": tampon, "max_jours_adv": jours, "IR_net_2019_2020": np.nan, "note": str(e)})
                continue
            j = r["jour"]
            a = j["r_net"] - j["bench"]
            lignes.append({"tampon": tampon, "max_jours_adv": jours,
                           "IR_net_2019_2020": a.mean() / a.std() * np.sqrt(252),
                           "rotation_par_rebal": r["rebal"].loc[r["rebal"]["motif"] == "programme", "rotation"].mean(),
                           "note": ""})
    g = pd.DataFrame(lignes)
    meilleur = g.loc[g["IR_net_2019_2020"].idxmax()]
    return replace(pp, tampon=float(meilleur["tampon"]), max_jours_adv=float(meilleur["max_jours_adv"])), g


def neutralites_sur_validation(prep_v: dict, pps: list[C.ParamsPortefeuille], pc: C.ParamsCouts) -> pd.DataFrame:
    """Bêtas et ratios d'information des trois neutralités sur 2019-2020 (prévisions de validation).

    C'est sur cette période, pas sur le test, que la neutralité se choisit.
    """
    lignes = []
    for pp_ in pps:
        for neut in C.NEUTRALITES:
            r = B.simuler(prep_v, replace(pp_, neutralite=neut), pc, nom="validation", fin="2020-12-31",
                          rendement_total=C.RENDEMENT_TOTAL_PIPELINE_F03)
            j = r["jour"]
            s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
            rb = r["rebal"]
            lignes.append({"neutralite": neut, "tampon": pp_.tampon, "beta_quotidien": s_net["beta_j"],
                           "beta_quotidien_se": s_net["beta_j_se"], "beta_mensuel": s_net["beta_m"],
                           "beta_mensuel_se": s_net["beta_m_se"], "IR_avant_couts": s_brut["ir"], "IR_net": s_net["ir"],
                           "rotation_par_rebal_%": 100 * rb.loc[rb["motif"] == "programme", "rotation"].mean()})
    return pd.DataFrame(lignes)


def etudier_tampon(prep_v: dict, prep_t: dict, pp: C.ParamsPortefeuille, pc: C.ParamsCouts,
                   ns=(150, 200, 250), tampons=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0)) -> pd.DataFrame:
    """Rotation (section 9.3), conservation du signal et ratios selon N et le tampon.

    Deux périodes : la validation 2019-2020, où l'on choisit, et le test, en
    sensibilité seulement. La rotation exclut la construction initiale depuis le
    cash et compte les ajustements du garde-fou.
    """
    lignes = []
    for periode, prep_, fin in [("validation_2019_2020", prep_v, "2020-12-31"), ("test_sensibilite", prep_t, C.FIN_OOS)]:
        reference = {}
        for n in ns:
            for tampon in sorted(tampons):
                pp_ = replace(pp, n_long=n, n_short=n, tampon=tampon)
                r = B.simuler(prep_, pp_, pc, nom="tampon", fin=fin,
                              rendement_total=C.RENDEMENT_TOTAL_PIPELINE_F03)
                j, rb = r["jour"], r["rebal"].iloc[1:]
                ans = len(j) / 252
                ecart = G.ecart_rang_signal(r, prep_, pp_)
                reference.setdefault(n, ecart)
                s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
                lignes.append({"periode": periode, "neutralite": pp.neutralite, "n_par_jambe": n, "tampon": tampon,
                               "rotation_par_rebal_%": 100 * rb.loc[rb["motif"] == "programme", "rotation"].mean(),
                               "rotation_annuelle_%": 100 * rb["rotation"].sum() / ans,
                               "conservation_signal": ecart / reference[n],
                               "IR_avant_couts": s_brut["ir"], "IR_net": s_net["ir"],
                               "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"],
                               "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
                               "lignes_min": int(j["n"].min())})
    return pd.DataFrame(lignes)


def choisir_tampon(grille: pd.DataFrame, pp: C.ParamsPortefeuille) -> C.ParamsPortefeuille:
    """Le tampon le plus étroit sous config.ROTATION_MAX_ANNUELLE en validation, à N fixé (voir config.py)."""
    v = grille[(grille["periode"] == "validation_2019_2020") & (grille["n_par_jambe"] == pp.n_long)]
    passe = v[v["rotation_annuelle_%"] < 100 * C.ROTATION_MAX_ANNUELLE].sort_values("tampon")
    tampon = float(passe["tampon"].iloc[0]) if len(passe) else float(v["tampon"].max())
    return replace(pp, tampon=tampon)


def tout(force: bool = False, modele: str | None = None, sortie=None) -> pd.DataFrame:
    modele = C.MODELE if modele is None else modele
    if modele not in ("F03", "F04", "f-132", "f-271"):
        raise ValueError(f"modèle inconnu : {modele}")
    if modele != "F03":
        from . import pipeline_modeles as PM
        return PM.tout(modele, sortie, force)
    if sortie is not None:
        raise ValueError("--sortie s'applique aux rendus F04, f-132 et f-271")
    C.SORTIES.mkdir(exist_ok=True)
    print("1. données")
    RS.resume()
    print("2. modèle walk-forward")
    pred = M.walk_forward(force=force)
    print(M.statistiques(pred))

    # la base est fixée en dollars et sans tampon, quels que soient les défauts de config.py
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0)
    pc = C.ParamsCouts()
    prep = B.preparer(pred, pp.signal)
    variantes = []
    attributions = []

    def faire(nom, pp_, pc_, rapport=False, crochet=None, diag=False, attrib=False):
        r = B.simuler(prep, pp_, pc_, nom=nom, crochet=crochet,
                      rendement_total=C.RENDEMENT_TOTAL_PIPELINE_F03)
        rp = B.simuler(prep, pp_, pc_, emprunt=C.EMPRUNT_PRUDENT, nom=nom + "_emprunt_prudent", crochet=crochet,
                       rendement_total=C.RENDEMENT_TOTAL_PIPELINE_F03)
        if r["journal_agent"]:
            d = C.SORTIES / nom
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "journal_crochet.jsonl", "w", encoding="utf-8") as fh:
                for x in r["journal_agent"]:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        if rapport:
            RP.ecrire(r, prep, rp)
        if diag:
            G.ecrire(r, prep, pp_)
        if attrib:
            attributions.append(AT.ecrire(r, prep))
        variantes.append(synthese(r, rp))
        return r

    print("3. base fixée a priori (neutralité dollar, 150/150, sans tampon, 0,25 jour de volume)")
    faire("base_dollar", pp, pc, rapport=True, diag=True, attrib=True)
    print("4. base neutre en bêta, puis neutre en facteurs")
    faire("base_beta", replace(pp, neutralite="beta"), pc, rapport=True, attrib=True)
    faire("base_facteurs", replace(pp, neutralite="facteurs"), pc, rapport=True, attrib=True)
    print("5. réglage tampon / capacité sur 2019-2020")
    pp_regle, grille = regler_sur_validation(pp, pc)
    grille.to_csv(C.SORTIES / "reglage_validation_2019_2020.csv", index=False, float_format="%.4f")
    print(f"   retenu : tampon {pp_regle.tampon}, {pp_regle.max_jours_adv} jour de volume")
    faire("regle_validation_dollar", pp_regle, pc, rapport=True, attrib=True)
    faire("regle_validation_beta", replace(pp_regle, neutralite="beta"), pc, rapport=True, diag=True, attrib=True)
    faire("regle_validation_facteurs", replace(pp_regle, neutralite="facteurs"), pc, rapport=True, diag=True,
          attrib=True)
    print("5 bis. les trois neutralités sur la validation 2019-2020")
    prep_v = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp.signal, debut="2019-01-01")
    nv = neutralites_sur_validation(prep_v, [pp, pp_regle], pc)
    nv.to_csv(C.SORTIES / "neutralite_validation_2019_2020.csv", index=False, float_format="%.4f")
    print(nv.round(3).to_string(index=False))
    print(f"5 ter. tampon de rotation pour la neutralité retenue ({C.NEUTRALITE}), choisi sur 2019-2020")
    grille_t = etudier_tampon(prep_v, prep, replace(pp, neutralite=C.NEUTRALITE), pc)
    grille_t.to_csv(C.SORTIES / "tampon_n_validation_et_test.csv", index=False, float_format="%.4f")
    pp_ret = choisir_tampon(grille_t, replace(pp, neutralite=C.NEUTRALITE, max_jours_adv=pp_regle.max_jours_adv))
    # tampon réglé à N = 150 par jambe ; le nombre de lignes vient ensuite du balayage de validation (tâche 3 bis)
    pp_ret = replace(pp_ret, n_long=C.N_LONG_RETENU, n_short=C.N_SHORT_RETENU)
    # puis la taille au risque, avec son tampon propre réglé sur la même validation (section 2 bis)
    if C.TAILLE_RISQUE_RETENUE:
        pp_ret = replace(pp_ret, taille_risque=True, tampon=C.TAMPON_TAILLE_RISQUE)
    # enfin la bande sans échange sur les poids, choisie sur la même validation (24/10)
    if C.BANDE_RETENUE:
        pp_ret = replace(pp_ret, bande=C.BANDE_RETENUE, bande_valeur=C.BANDE_VALEUR_RETENUE)
    print(f"   retenu : neutralité {pp_ret.neutralite}, {pp_ret.n_long} longs et {pp_ret.n_short} shorts, "
          f"tampon {pp_ret.tampon}, taille au risque {pp_ret.taille_risque}, bande {pp_ret.bande or 'aucune'} "
          f"{pp_ret.bande_valeur:g}")
    r_ret = faire("retenue", pp_ret, pc, rapport=True, diag=True, attrib=True)
    # fichier de positions au format de rendu (section 11) pour la configuration retenue
    PO.ecrire_positions(r_ret["positions"], C.SORTIES / "rendu" / "positions.csv")
    (C.SORTIES / "retenue.json").write_text(json.dumps(
        {"neutralite": pp_ret.neutralite, "n_long": pp_ret.n_long, "n_short": pp_ret.n_short, "tampon": pp_ret.tampon,
         "max_jours_adv": pp_ret.max_jours_adv, "taille_risque": pp_ret.taille_risque,
         "neutre_secteur": pp_ret.neutre_secteur, "bande": pp_ret.bande, "bande_valeur": pp_ret.bande_valeur,
         "regle": "tampon le plus étroit sous config.ROTATION_MAX_ANNUELLE "
         "de rotation annuelle sur la validation 2019-2020, à 150 lignes par jambe fixé a priori ; puis nombre de "
         "lignes choisi sur la même validation (config.N_LONG_RETENU, config.N_SHORT_RETENU) ; puis taille au "
         "risque à son tampon propre, choisie sur la même validation (config.TAILLE_RISQUE_RETENUE) ; puis bande "
         "sans échange sur les poids, choisie sur la même validation (config.BANDE_RETENUE)"}, indent=1,
        ensure_ascii=False),
        encoding="utf-8")
    print("6. sensibilités aux coûts")
    faire("base_dollar_impact_x2", pp, replace(pc, coef_impact=1.0))
    faire("base_dollar_sans_couts", pp, replace(pc, actif=False))
    print("7. crochet de la couche risque : règle fixe de tri des ordres (le contrefactuel d'un agent)")
    faire("base_dollar_triage_regle_fixe", pp, pc, crochet=A.triage_regle_fixe(0.002))
    s = pd.DataFrame(variantes)
    s.to_csv(C.SORTIES / "variantes.csv", index=False)
    pd.concat(attributions, ignore_index=True).to_csv(C.SORTIES / "attribution" / "resume.csv", index=False,
                                                      float_format="%.4f")
    (C.SORTIES / "reglage_retenu.json").write_text(json.dumps(
        {"tampon": pp_regle.tampon, "max_jours_adv": pp_regle.max_jours_adv}, indent=1), encoding="utf-8")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--modele", choices=("F03", "F04", "f-132", "f-271"), default=None)
    ap.add_argument("--sortie", default=None)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    print(tout(force=a.force, modele=a.modele, sortie=a.sortie).to_string(index=False))
