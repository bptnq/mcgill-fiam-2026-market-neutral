"""Vérifications à relancer après chaque modification : fuites, contraintes, comptabilité.

    uv run python -m kit.verifications

Chaque test imprime OK ou lève une erreur. Le test « oracle » nourrit le moteur
avec le rendement réalisé du mois suivant : il doit donner un ratio
d'information énorme. S'il ne le fait pas, l'alignement des dates est faux.
Ce n'est évidemment pas une stratégie.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from . import attribution as AT
from . import backtest as B
from . import config as C
from . import controles as K
from . import diagnostics as G
from . import donnees as D
from . import modele as M
from . import positions as PO
from . import secteur_risque as SR


def ok(msg):
    print(f"OK  {msg}")


def main(nom: str = "base_dollar") -> None:
    caracs = D.liste_caracs()
    interdits = [c for c in caracs if "lead" in c or c in ("ret_exc", "ret", "ret_exc_wins", "ret_local")]
    assert not interdits, f"variables futures ou contemporaines dans la liste : {interdits}"
    ok("aucune cible ni rendement du mois dans les 147 variables")

    dates, permnos, R, _ = D.matrice_quotidienne()
    assert dates.max() <= pd.Timestamp(C.FIN_OOS)
    ok(f"rendements quotidiens coupés au {dates.max():%Y-%m-%d}")

    # Rangs : recalcul indépendant d'un mois, au hasard
    cles, X, _ = M.rangs_mensuels()
    p = D.panel()
    eom = pd.Timestamp("2022-06-30")
    idx = np.where(cles["eom"] == eom)[0]
    v = caracs.index("be_me")
    brut = p.loc[idx, "be_me"].astype(float)
    brut = brut.fillna(brut.median())
    r = brut.rank(method="dense") - 1
    attendu = (r / r.max() * 2 - 1).to_numpy()
    assert np.allclose(attendu, X[idx, v], atol=1e-5)
    ok("rang de be_me en 2022-06 recalculé à la main : identique (statistiques du seul mois)")

    journal = json.loads((C.SORTIES / "modele_journal.json").read_text())
    for x in journal:
        assert pd.Timestamp(x["val_fin"]) < pd.Timestamp(x["test_debut"])
        assert pd.Timestamp(x["train_fin"]) < pd.Timestamp(x["val_debut"])
    ok("découpage : entraînement < validation < test pour chaque année")

    pos = pd.read_csv(C.SORTIES / nom / "positions.csv", parse_dates=["date"])
    g = pos.groupby("date")["poids"]
    stats = pd.DataFrame({"n": g.size(), "brut": g.apply(lambda w: w.abs().sum()), "net": g.sum(),
                          "wmax": g.apply(lambda w: w.abs().max())})
    m = C.MANDAT
    assert stats["n"].between(m.n_min, m.n_max).all()
    assert (stats["brut"] <= m.brut_max + 1e-9).all()
    assert stats["net"].between(m.net_min, m.net_max).all()
    assert (stats["wmax"] <= m.poids_max + 1e-9).all()
    ok(f"{len(stats)} formations : lignes {stats['n'].min()}-{stats['n'].max()}, brut max "
       f"{stats['brut'].max():.3f}, net {stats['net'].min():+.3f}/{stats['net'].max():+.3f}, ligne max {stats['wmax'].max():.4f}")

    # Plancher short recalculé depuis les fichiers sources, indépendamment du moteur
    j_de = {int(x): i for i, x in enumerate(permnos)}
    shorts = pos[pos["poids"] < 0].copy()
    shorts["eom"] = (shorts["date"] - pd.offsets.MonthEnd(1)).dt.normalize()
    shorts = shorts.merge(p[["permno", "eom", "me", "date"]].rename(columns={"date": "date_info"}),
                          on=["permno", "eom"], how="left")
    t_idx = np.searchsorted(dates, shorts["date"].values)
    r_f = R[t_idx, shorts["permno"].map(j_de).values]
    me_f = shorts["me"].values * (1 + np.nan_to_num(r_f))
    assert np.isfinite(me_f).all() and (me_f >= m.plancher_short_me).all()
    assert (shorts["date_info"] < shorts["date"]).all()
    ok(f"shorts : capitalisation à la formation ≥ 500 M$ (min {me_f.min():,.0f} M$), information datée avant la formation")
    prem = pos["date"].drop_duplicates()
    precedente = dates[np.searchsorted(dates, prem.values) - 1]
    assert (pd.DatetimeIndex(precedente).month != prem.dt.month.values).all()
    ok("chaque formation tombe sur la première séance du mois (la séance d'avant est dans le mois précédent)")

    # Comptabilité : rendement achat-conservation des positions contre la série du moteur
    pred = M.walk_forward()
    prep = B.preparer(pred, C.ParamsPortefeuille().signal)
    res = B.simuler(prep, C.ParamsPortefeuille(), C.ParamsCouts(actif=False), nom="verif")
    per = G.periodes_tenues(res, prep)
    par_periode = per.groupby("date")["contribution"].sum()
    j = res["jour"]
    jours = sorted(prep["formations"])
    moteur = []
    for k, f in enumerate(jours):
        fin = dates[jours[k + 1]] if k + 1 < len(jours) else dates[-1]
        seg = j.loc[(j.index > dates[f]) & (j.index <= fin)]
        rf = (1 + seg["rf"]).prod() - 1
        moteur.append((1 + seg["r_brut"]).prod() - 1 - rf)
    moteur = pd.Series(moteur, index=[dates[f] for f in jours])
    ecart = (moteur - par_periode.reindex(moteur.index)).abs()
    corr = np.corrcoef(moteur, par_periode.reindex(moteur.index))[0, 1]
    print(f"    écart moyen moteur / achat-conservation : {ecart.mean():.4%} par mois, corrélation {corr:.4f}")
    assert corr > 0.98
    ok("comptabilité du moteur cohérente avec un recalcul indépendant (écarts : garde-fous, radiations, cash)")

    # Neutralité : recalculée depuis les fichiers de positions, avec les données de chaque formation
    cles_neutralite = {"dollar": ["net"], "beta": ["beta"], "facteurs": ["beta", *AT.STYLES]}
    for variante, neut in [("base_dollar", "dollar"), ("base_beta", "beta"), ("base_facteurs", "facteurs"),
                           ("regle_validation_beta", "beta"), ("regle_validation_facteurs", "facteurs"),
                           ("retenue", json.loads((C.SORTIES / "retenue.json").read_text())["neutralite"])]:
        pos_v = pd.read_csv(C.SORTIES / variante / "positions.csv", parse_dates=["date"])
        g = pos_v.groupby("date")["poids"]
        assert g.size().between(m.n_min, m.n_max).all() and (g.apply(lambda w: w.abs().sum()) <= m.brut_max + 1e-9).all()
        assert g.sum().between(m.net_min, m.net_max).all() and (g.apply(lambda w: w.abs().max()) <= m.poids_max + 1e-9).all()
        pire = 0.0
        for d, lot in pos_v.groupby("date"):
            w = np.zeros(len(permnos))
            w[lot["permno"].map(j_de).to_numpy()] = lot["poids"].to_numpy()
            e = K.expositions_livre(w, prep["formations"][int(np.searchsorted(dates, d))])
            pire = max(pire, max(abs(e[k]) for k in cles_neutralite[neut]))
        assert pire <= C.TOLERANCE_NEUTRALITE + 1e-9, (variante, pire)
        ok(f"{variante} : mandat respecté, neutralité {neut} tenue à chaque formation (écart max {pire:.1e})")

    # Fichier de positions de rendu : test sur données synthétiques, puis relecture du vrai fichier
    import sys
    sys.path.insert(0, str(C.KIT / "tests"))
    import test_positions
    for nom_test in [n for n in dir(test_positions) if n.startswith("test_")]:
        getattr(test_positions, nom_test)()
    rendu = C.SORTIES / "rendu" / "positions.csv"
    if rendu.exists():
        src = pd.read_csv(C.SORTIES / "retenue" / "positions.csv", parse_dates=["date"])
        bilan = PO.controler(PO.relire_positions(rendu), src)
        ok(f"fichier de positions : tests synthétiques passés ; {rendu.relative_to(C.KIT)} = moteur "
           f"({bilan['dates']} dates, {bilan['lignes']} lignes)")
    else:
        ok("fichier de positions : tests synthétiques passés (pas de fichier de rendu pour cette neutralité)")

    # Rotation : formule de la section 9.3 recalculée hors moteur sur la configuration retenue.
    # Poids portés jusqu'au rééquilibrage = poids de la formation précédente, dérivés séance par séance.
    pp_r = SR.params_retenue()
    rr = B.simuler(prep, pp_r, C.ParamsCouts(), nom="verif_rotation")
    jr, rb = rr["jour"], rr["rebal"]
    s0 = int(np.searchsorted(dates, jr.index[0]))
    rp = (jr["r_brut"] - jr["emprunt"]).to_numpy()
    derniere = D.matrice_quotidienne()[3]
    gardes = pd.DatetimeIndex(rb.loc[rb["motif"] == "garde", "date"])
    moteur = rb[rb["motif"] == "programme"].set_index("date")["rotation"]
    form = sorted(rr["positions"]["date"].unique())
    par_date = {d: g for d, g in rr["positions"].groupby("date")}
    recalc, ecarts = [], []
    for k in range(1, len(form)):
        d0, d1 = pd.Timestamp(form[k - 1]), pd.Timestamp(form[k])
        if ((gardes > d0) & (gardes <= d1)).any():
            continue                       # un ajustement du garde-fou entre les deux : hors comparaison
        w = np.zeros(len(permnos))
        w[par_date[form[k - 1]]["permno"].map(j_de).to_numpy()] = par_date[form[k - 1]]["poids"].to_numpy()
        for t in range(int(np.searchsorted(dates, d0)) + 1, int(np.searchsorted(dates, d1)) + 1):
            r = np.nan_to_num(prep["R_total"][t].astype(np.float64))
            radie = (w != 0) & (t > derniere)
            if radie.any():
                st = prep["sortie"][radie]
                r[radie] = np.where(np.isnan(st), np.where(w[radie] > 0, -0.30, 0.0), st)
            w = w * (1 + r) / (1 + rp[t - s0])
            w[radie] = 0.0
        w1 = np.zeros(len(permnos))
        w1[par_date[form[k]]["permno"].map(j_de).to_numpy()] = par_date[form[k]]["poids"].to_numpy()
        to = 0.5 * np.abs(w1 - w).sum()
        recalc.append(to)
        ecarts.append(abs(to - moteur[d1]))
    assert len(ecarts) > len(form) / 2 and max(ecarts) < 1e-9, (len(ecarts), max(ecarts))
    print(f"    rotation 9.3 recalculée sur {len(recalc)} rééquilibrages sans garde-fou : {100 * np.mean(recalc):.1f} % "
          f"par rééquilibrage, {1200 * np.mean(recalc):.0f} % par an (x12)")
    ok(f"rotation du moteur = formule de la section 9.3 recalculée hors moteur (écart max {max(ecarts):.1e})")

    # Attribution : chaque décomposition retombe exactement sur le rendement du moteur
    att = AT.attribuer(res, prep)
    dec, sel = att["decomposition"], att["selection"]
    e_fac = (dec[["marche", *AT.STYLES, "propre"]].sum(axis=1) - dec["total_avant_couts"]).abs().max()
    e_mot = (dec["total_avant_couts"] - (j["r_brut"] - j["rf"])).abs().max()
    e_sel = (sel.sum(axis=1) - dec["total_avant_couts"]).abs().max()
    assert max(e_fac, e_mot, e_sel) < 1e-10, (e_fac, e_mot, e_sel)
    ok(f"attribution : facteurs + propre et sélection + dimensionnement = r_brut - rf (écart max {max(e_fac, e_mot, e_sel):.1e})")

    # Calendrier des résultats (8-K item 2.02) : un dépôt daté t ne sert qu'après la séance de t (section 6.5)
    from . import evenements as E
    cal = E.calendrier()
    assert (cal["date_exploitable"] > cal["date_depot"]).all() and (cal["jour0"] >= cal["date_depot"]).all()
    assert (cal["premier_rendement"] > cal["date_formation"]).all() and (cal["date_formation"] >= cal["date_exploitable"]).all()
    ecart = cal.groupby("permno")["date_depot"].diff().dt.days
    assert (ecart.dropna() >= E.ECART_MIN_JOURS).all()
    ok(f"calendrier 2.02 : {len(cal)} publications, chacune exploitable au plus tôt la séance qui suit son dépôt, "
       f"premier rendement gagné la séance d'après")

    # Oracle : le rendement réalisé du mois suivant comme signal
    oracle = pred.copy()
    oracle["ridge"] = oracle["ret_exc_lead1m"]
    prep_o = B.preparer(oracle, "ridge")
    # sur 2021 seulement, filtre de capacité neutralisé : la VL de l'oracle explose et viderait l'univers
    ro = B.simuler(prep_o, replace(C.ParamsPortefeuille(), max_jours_adv=1e9), C.ParamsCouts(actif=False),
                   nom="oracle", fin="2021-12-31")
    a = ro["jour"]["r_brut"] - ro["jour"]["bench"]
    ir = a.mean() / a.std() * np.sqrt(252)
    print(f"    ratio d'information de l'oracle : {ir:.1f}")
    assert ir > 3
    ok("l'oracle (information future) produit un résultat absurde : le moteur aligne bien les dates")

    # Tâche 3 ter : choix du modèle par la règle du journal, sur la validation, avant toute lecture du test
    if (C.SORTIES / "modele_pistes" / "choix.json").exists():
        from . import modele_pistes as MP
        ch = MP.verifier_choix()
        ok(f"modèle : « {ch['candidat']} » = règle recalculée sur la validation 2019-2020 (tampons compris), "
           "choix écrit avant la lecture du test")

    # Univers liquide (24/10) : appartenance recalculée à la main sur un mois, puis choix par la règle du journal
    if (C.SORTIES / "univers_liquide" / "choix.json").exists():
        from . import univers_liquide as UL
        u = UL.univers()
        eom = pd.Timestamp("2022-06-30")
        m = u[pd.to_datetime(u["eom"]) == eom]
        seances = ((dates > pd.Timestamp("2022-05-31")) & (dates <= eom)).sum()
        dv = D.lire_parquet(C.CHARS, ["permno", "eom", "dolvol"])
        dv = dv[pd.to_datetime(dv["eom"]) == eom].set_index("permno")["dolvol"]
        me = p[p["eom"] == eom].set_index("permno")["me"]
        attendu = (me >= 2000) & (dv.reindex(me.index) / seances >= UL.seuil_volume())
        assert (m.set_index("permno")["liquide_2md"].reindex(attendu.index) == attendu).all()
        assert set(m.loc[m["top1000"], "permno"]) == set(me.sort_values(ascending=False).index[:UL.TOP_N])
        ok(f"univers liquide de 2022-06 recalculé à la main ({int(attendu.sum())} titres, me et dolvol du seul mois)")
        ch = UL.verifier_choix()
        ok(f"univers liquide : « {ch['ligne']} » = règle recalculée sur la validation 2019-2020, "
           "choix écrit avant la lecture du test")

    # Bande sans échange sur les poids (24/10) : règle recalculée sur la validation, et config.py qui la suit
    if (C.SORTIES / "bande_poids" / "choix.json").exists():
        from . import bande_poids as BP
        ecrit = json.loads((BP.SORTIE / "choix.json").read_text(encoding="utf-8"))
        recalcule = BP.choisir(pd.read_csv(BP.SORTIE / "validation.csv"))
        assert recalcule["variante"] == ecrit["variante"], (recalcule["variante"], ecrit["variante"])
        attendu = BP.VARIANTES[ecrit["variante"]]
        assert (C.BANDE_RETENUE, C.BANDE_VALEUR_RETENUE) == attendu, (C.BANDE_RETENUE, C.BANDE_VALEUR_RETENUE)
        assert (pp_r.bande, pp_r.bande_valeur) == attendu, (pp_r.bande, pp_r.bande_valeur)
        ok(f"bande : « {ecrit['variante']} » = règle recalculée sur la validation 2019-2020, reprise par config.py "
           "et par retenue.json")

    # Reprise des qualifications (24/10) : variables 8-K sans dépôt futur, choix par la règle avant le test
    if ((C.SORTIES / "reprise_qualifs" / "choix.json").exists()
            and (C.KIT / "etape1" / "MAIN.py").exists()
            and (C.KIT / "src" / "fiam" / "paths.py").exists()):
        from . import reprise_qualifs as RQ
        n = RQ.verifier_8k_sans_futur()
        ok(f"reprise des qualifications : variables 8-K de 2022-06 ({n} titres) inchangées sans les dépôts postérieurs, "
           "aux quatre décalages")
        ch = RQ.verifier_choix()
        ok(f"reprise des qualifications : « {ch['ligne']} » = règle recalculée sur la validation 2019-2020, "
           "choix écrit avant la lecture du test")
    elif (C.SORTIES / "reprise_qualifs" / "choix.json").exists():
        print("INFO reprise des qualifications : contrôle 8-K non exécuté, code de l'étape 1 absent du dépôt de finale")

    # Jambe EDGAR : chaque valeur lue au mois t a été déposée au plus tard à la dernière séance du mois t,
    # donc avant la séance de formation (première séance du mois suivant)
    from . import edgar as ED
    if (ED.DERIVES / "surprise_mensuelle.parquet").exists():
        from . import surprise_edgar as SE
        sm = pd.read_parquet(ED.DERIVES / "surprise_mensuelle.parquet")
        f = np.searchsorted(dates.values, sm["eom"].values.astype("datetime64[ns]"), side="right")
        dans = f < len(dates)
        formation = dates.values[np.minimum(f, len(dates) - 1)]
        n_lues = 0
        for v in SE.VARIABLES:
            c = sm[f"connue_{v}"].values.astype("datetime64[ns]")
            a = ~np.isnat(c) & dans
            assert (c[a] <= sm["date"].values.astype("datetime64[ns]")[a]).all(), v
            assert (c[a] < formation[a]).all(), v
            n_lues += int(a.sum())
        ok(f"EDGAR : {n_lues} valeurs mensuelles, toutes déposées au plus tard à la dernière séance du mois, "
           "avant la séance de formation")
        if (SE.SORTIE / "choix.json").exists():
            ch = SE.verifier_choix()
            ok(f"EDGAR : choix « {ch['variante']} » = règle recalculée sur la validation 2019-2020, écrit avant le test")

    # Jambe courte (24/10) : étiquettes des Ridge dans leurs fenêtres, choix recalculé, config.py inchangé si la retenue reste
    from . import jambe_short as JS
    if (JS.SORTIE / "ridge_penalites.csv").exists():
        rp = pd.read_csv(JS.SORTIE / "ridge_penalites.csv")
        for x in rp.itertuples():
            d = C.decoupage(int(x.annee_test))
            assert pd.Timestamp(x.dernier_mois_cible_train) <= pd.Timestamp(d["train_fin"]), x
            assert pd.Timestamp(x.dernier_mois_cible_val) <= pd.Timestamp(d["val_fin"]), x
        ok(f"jambe courte : {len(rp)} Ridge (148 variables, trois mois), aucune étiquette lue hors de sa fenêtre")
    if (JS.SORTIE / "choix.json").exists():
        ch = JS.verifier_choix()
        ok(f"jambe courte : choix « {ch['ligne']} » = règle recalculée sur la validation 2019-2020, écrit avant le test")

    # Paquet de signaux (24/10) : choix recalculé, config.py inchangé tant que F03 reste
    from . import paquet_signaux as PS
    if (PS.SORTIE / "choix.json").exists():
        ch = PS.verifier_choix()
        if ch["ligne"] == PS.REFERENCE:
            assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.taille_risque, (pp_r.brut_cible, pp_r.taille_risque)
        ok(f"paquet de signaux : choix « {ch['ligne']} » = règle recalculée sur la validation 2019-2020, écrit avant "
           "le test ; la retenue n'a pas changé")

    # Retournement hebdomadaire (24/10) : le moteur à deux poches redonne backtest.simuler sur F03, une formation
    # hebdomadaire ne lit rien à partir de sa propre séance, signal recalculé à la main, choix recalculé
    from . import retournement as RT
    if (RT.SORTIE / "choix.json").exists():
        prep_v = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp_r.signal,
                            debut="2019-01-01")
        ecart = RT.controle_moteur(prep_v)
        assert ecart == 0.0, ecart
        heb = RT.seances_hebdo(prep_v["dates"], "2019-01-01", "2020-12-31")
        n = RT.controle_sans_futur(prep_v, [heb[0], heb[-1]])
        e_sig = RT.signal_a_la_main(prep_v, heb[len(heb) // 2])
        assert e_sig < 1e-9, e_sig
        ch = RT.verifier_choix()
        ok(f"retournement hebdomadaire : moteur à deux poches = backtest.simuler sur F03 (écart de VL nul), {n} formations "
           f"inchangées quand tout change à partir de leur séance, signal recalculé à la main (écart {e_sig:.0e}), "
           f"choix « {ch['variante']} » = règle recalculée sur la validation 2019-2020")

    # Optimisation des poids (24/10) : modèle de risque sans rendement après la formation, choix recalculé
    from . import optimisation as OP
    if (OP.SORTIE / "choix.json").exists():
        prep_v = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp_r.signal,
                            debut="2019-01-01")
        f = sorted(prep_v["formations"])[len(prep_v["formations"]) // 2]
        R2 = prep_v["R"].copy()
        R2[f + 1:] = np.nan
        rm, rm2 = (OP.modele_risque(r, f, prep_v["formations"][f]) for r in (prep_v["R"], R2))
        assert np.array_equal(rm["F"], rm2["F"]) and np.array_equal(rm["omega2"], rm2["omega2"])
        ch = OP.verifier_choix()
        if ch["ligne"] == OP.REFERENCE:
            assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        ok(f"optimisation des poids : modèle de risque inchangé sans les séances après {prep_v['dates'][f]:%Y-%m-%d}, "
           f"choix « {ch['ligne']} » = règle recalculée sur la validation 2019-2020, écrit avant le test")

    # Optimisation à brut imposé de 190 % (24/10, 14:24) : choix recalculé, écrit avant le test
    from . import optimisation_brut as OB
    if (OB.SORTIE / "choix.json").exists():
        ch = OB.verifier_choix()
        if ch["ligne"] == OB.REFERENCE:
            assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        ok(f"optimisation à brut imposé : choix « {ch['ligne']} » = règle recalculée sur la validation 2019-2020, "
           f"écrit avant le test")

    # Seconde série d'optimisation (24/10, 14:52) : modèle statistique sans séance après la formation, choix recalculé
    # sur 2017-2020 regroupés, écrit avant le test ; config.py ne change pas
    from . import optimisation_v2 as OV
    if (OV.SORTIE / "choix.json").exists():
        prep_v = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp_r.signal,
                            debut="2019-01-01")
        f = sorted(prep_v["formations"])[len(prep_v["formations"]) // 2]
        R2 = prep_v["R"].copy()
        R2[f + 1:] = np.nan
        a, b = (OV.modele_statistique(r, f, prep_v["formations"][f]) for r in (prep_v["R"], R2))
        assert all(np.array_equal(a[k]["F"], b[k]["F"]) and np.array_equal(a[k]["X"], b[k]["X"]) for k in a)
        ch = OV.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        ok(f"seconde série d'optimisation : modèle statistique inchangé sans les séances après "
           f"{prep_v['dates'][f]:%Y-%m-%d}, choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test")


    # Variantes du Ridge (24/10, 15:25) : choix recalculé sur 2017-2020 regroupés, écrit avant le test, modèle mensuel
    # sans cible postérieure à la formation ; config.py ne change pas, même quand une variante passe
    from . import variantes_ridge as VR
    if (VR.SORTIE / "choix.json").exists():
        ch = VR.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        ok(f"variantes du Ridge : choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test, "
           f"modèle mensuel inchangé sans les cibles postérieures, config.py inchangé")

    # Réaction aux résultats (24/10, 15:37) : choix recalculé sur 2017-2020 (filtres, marge, t >= 1,5), écrit avant le
    # test ; chaque EAR lu après sa séance +1, chaque SUE après son dépôt, variables d'un mois inchangées sans l'après
    from . import reaction_resultats as RR
    if (RR.SORTIE / "choix.json").exists():
        ch = RR.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        pit = ch.get("controle_iii_recalcule")
        ok(f"réaction aux résultats : choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test"
           + (f", variables de {pit['mois']} inchangées sans rien après f - 1" if pit else
              " (caches EAR absents : contrôle point dans le temps non relancé)") + ", config.py inchangé")

    # Variables Carbon Arc (24/10, 16:33) : choix recalculé sur 2017-2020 (filtres, marge, t >= 1,5), écrit avant le
    # test ; chaque période lue connue à la séance f - 1, variables d'un mois inchangées sans les périodes publiées après
    from . import carbon_arc_variantes as CAV
    if (CAV.SORTIE / "choix.json").exists():
        ch = CAV.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        v1718 = pd.read_csv(CAV.SORTIE / "v1718.csv").set_index("ligne")
        assert abs(v1718.loc[CAV.LIGNE_VAR, "IR_net"] - v1718.loc[CAV.REFERENCE, "IR_net"]) < 1e-9
        assert not any(x["colonnes_millesime"] for x in ch["controle_pit_recalcule"].values())
        absents_ca = [code for code, controle in ch["controle_pit_recalcule"].items() if controle.get("absent")]
        brut_ca0043 = CAV.CV.dossier(CAV.CV.JEUX["ca0043a"].tache) / "brut"
        if not list(brut_ca0043.glob("lot_*.json.gz")) and "ca0043a" not in absents_ca:
            absents_ca.append("ca0043a")
        controles_ca = sum(not x.get("absent") for x in ch["controle_pit_recalcule"].values())
        ok(f"variables Carbon Arc : choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test, "
           f"{controles_ca} jeux relus à temps ; "
           + (f"AVERTISSEMENT : contrôle point dans le temps non relancé pour {', '.join(absents_ca)} "
              "(lots bruts absents) ; " if absents_ca else "")
           + "millésimes historiques absents, config.py inchangé")
        # ligne d'information f-060 sur F04 (25/10 00:01) : F04 retrouvée, 2017-2020 écrit avant la lecture du test
        if (CAV.SORTIE / "f04_reprise.json").exists():
            rf = json.loads((CAV.SORTIE / "f04_reprise.json").read_text(encoding="utf-8"))
            assert max(abs(x) for x in rf["ecarts_IR_net"].values()) <= CAV.TOL_F04, rf
            f_h = CAV.SORTIE / "test_f04_horodatage.json"
            if f_h.exists():
                assert rf["ecrit_le"] < json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"], rf
            ok("variables Carbon Arc sur F04 : F04 à 271 lignes retrouvée à 0,005 près sur 2017-2018 et 2019-2020, "
               "2017-2020 écrit avant la lecture du test, aucun choix")

    # Rythmes de rééquilibrage (24/10, 16:03) : le moteur à poches redonne backtest.simuler sur F03, le score rafraîchi
    # d'une séance ne lit rien d'après sa clôture, choix recalculé sur 2017-2020 et écrit avant le test
    from . import rythmes as RY
    if (RY.SORTIE / "choix.json").exists():
        mt = RY.controle_moteur("v1920")
        assert mt["ok"], mt
        bs = RY.base()
        t = int(np.searchsorted(bs["dates"], pd.Timestamp("2019-06-14")))
        mod = RY.modeles([2019])[2019]
        acc = RY.acceptees()
        a = RY.score_a(bs, t, mod, acc)
        R2 = bs["R"].copy()
        R2[t + 1:] = np.nan
        assert np.array_equal(a, RY.score_a({**bs, "R": R2}, t, mod, acc), equal_nan=True)
        ch = RY.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        ok(f"rythmes : moteur à poches = backtest.simuler sur F03 2019-2020 (écart de VL {mt['ecart_relatif_VL_max']:.1e}), "
           f"score du {bs['dates'][t]:%Y-%m-%d} inchangé sans les séances suivantes, choix « {ch['ligne']} » = règle "
           f"recalculée sur 2017-2020, écrit avant le test, config.py inchangé")

    # Trois pistes de construction (24/10, 16:32) : décisions de paires de 2019 inchangées sans les séances suivantes,
    # échelle des pertes décidée sur les seules VL passées, choix recalculé sur 2017-2020 et écrit avant le test
    from . import lot_construction as LC
    if (LC.SORTIE / "choix.json").exists():
        prep_l = RY.preparer_periode("v1920", None)
        panels = LC.panels_selection(prep_l)
        s0_l, _ = RY.bornes(prep_l["dates"], "v1920")
        t0_l, t1_l = s0_l - 1, s0_l + 120
        t_l = s0_l + 60
        spx_l = prep_l["bm"]["spx"].to_numpy()
        d1, _ = LC.decisions_paires(prep_l["R"], spx_l, panels, t0_l, t1_l, 0.0038)
        spx_2 = spx_l.copy()
        spx_2[t_l + 1:] = -spx_2[t_l + 1:]
        d2, _ = LC.decisions_paires(LC.perturber_R(prep_l["R"], t_l, 3), spx_2, panels, t0_l, t1_l, 0.0038)
        avant = {k: v for k, v in d1.items() if v["decision"] <= t_l}
        assert avant and avant == {k: v for k, v in d2.items() if v["decision"] <= t_l}
        assert all(k == v["decision"] + 1 for k, v in d1.items())
        vl = 1e9 * np.cumprod(1 + np.r_[np.full(30, 0.001), np.full(10, -0.01), np.zeros(60)])
        p1 = LC.Pertes("perte", 0.05, prep_l["dates"][:100], np.zeros(100))
        for u in range(100):
            p1.observer(u, vl[u])
        assert p1.declenchements and all(x[2] == 1.0 for x in p1.journal if x[0] < p1.declenchements[0])
        ch = LC.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        ok(f"lot de construction : {len(avant)} décisions de paires jusqu'au {prep_l['dates'][t_l]:%Y-%m-%d} inchangées "
           f"sans les séances suivantes, toutes exécutées le lendemain ; échelle des pertes décidée sur les VL passées ; "
           f"choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test, config.py inchangé")

    # Événements 8-K d'EDGAR (24/10, règle committée en 633829b) : choix recalculé sur 2017-2020 (filtres, marge,
    # t >= 1,5), écrit avant le test ; chaque 8-K compté est public au plus tard à la formation, et les variables
    # d'un mois sont inchangées sans les dépôts publiés après sa fin
    from . import evenements_8k as E8
    if (E8.SORTIE / "choix.json").exists():
        ch = E8.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        pit = ch.get("controle_recalcule")
        ok(f"événements 8-K : choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test"
           + (f", variables de {pit['mois']} inchangées sans les dépôts postérieurs" if pit else
              " (caches 8-K absents : contrôle point dans le temps non relancé)") + ", config.py inchangé")

    # Lazy prices (24/10, 16:00) : choix recalculé sur 2017-2020 (filtres, marge, t >= 1,5), écrit avant le test ;
    # chaque 10-K lu avant la date de f, variables d'un mois inchangées sans les 10-K déposés à f ou après
    from . import lazy_prices as LP
    if (LP.SORTIE / "choix.json").exists():
        ch = LP.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        pit = ch.get("controle_iii_recalcule")
        ok(f"lazy prices : choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test"
           + (f", variables de {pit['mois']} inchangées sans les 10-K déposés à f ou après, similarités "
              f"recalculées depuis {pit['echantillon_textes']} textes" if pit else
              " (textes ou caches absents : contrôle point dans le temps non relancé)") + ", config.py inchangé")

    # Calendrier des publications (24/10, règle committée en e82a1e7) : fenêtres autour des dates prévues des
    # exécutions jusqu'à t + 1 inchangées sans les publications datées à partir de t, ni avec ces publications
    # déplacées (vraies données) ; choix recalculé sur 2017-2020, écrit avant le test ; config.py inchangé
    from . import calendrier_publications as CPU
    if (CPU.SORTIE / "choix.json").exists():
        ch = CPU.verifier_choix()
        assert abs(pp_r.brut_cible - 1.90) < 1e-12 and pp_r.bande == "partielle", (pp_r.brut_cible, pp_r.bande)
        f_pub = CPU.CACHE / "publications_202.parquet"
        if f_pub.exists():
            pit = CPU.controle_point_dans_le_temps(CPU.preparer_periode("v1920"), pd.read_parquet(f_pub),
                                                   ["2019-10-15"])
            msg = (f", fenêtres des exécutions jusqu'au lendemain du {pit['coupes'][0]['coupe']} inchangées sans les "
                   f"publications postérieures")
        else:
            msg = " (cache des publications absent : contrôle point dans le temps non relancé)"
        ok(f"calendrier des publications : choix « {ch['ligne']} » = règle recalculée sur 2017-2020, écrit avant le "
           f"test{msg}, config.py inchangé")

if __name__ == "__main__":
    main()

# Neutralité Arcana : contrôle ajouté à la fin, indépendant des blocs historiques.
if __name__ == "__main__":
    from . import neutralite_arcana as NA
    if (NA.SORTIE / "choix.json").exists():
        choix_na = json.loads((NA.SORTIE / "choix.json").read_text())
        t_na = pd.read_csv(NA.SORTIE / "validation.csv")
        assert NA.choisir(t_na)["ligne"] == choix_na["ligne"]
        assert set(t_na["ligne"]) == set(NA.LIGNES)
        pred_na = NA.predictions("v1920")
        prep_na = B.preparer(pred_na, "ridge", debut="2019-01-01")
        panel_na = D.panel()[["permno", "eom", "date", "qmj", "ni_me"]]
        forme_na = NA.enrichir(prep_na, "f-082", panel_na)
        f_na = sorted(forme_na["formations"])[0]
        assert (prep_na["dates"][f_na + 1:] > prep_na["dates"][f_na]).all()
        coupe_na = prep_na["R"].copy()
        coupe_na[f_na + 1:] = np.nan
        forme_coupee_na = NA.enrichir({**prep_na, "R": coupe_na}, "f-082", panel_na)
        assert np.allclose(forme_na["formations"][f_na]["beta_ex_ante"],
                           forme_coupee_na["formations"][f_na]["beta_ex_ante"], equal_nan=True)
        assert np.array_equal(forme_na["formations"][f_na]["styles"],
                              forme_coupee_na["formations"][f_na]["styles"])
        ok(f"neutralité Arcana : choix {choix_na['ligne']} recalculé sur 2017-2020, "
           "expositions de formation inchangées sans rendements futurs")

# Facteurs Arcana-US : R² identique pour toutes les lignes et choix amendé fixé avant la seconde lecture du test.
if __name__ == "__main__":
    from . import neutralite_arcana as NA
    if (NA.SORTIE / "choix_arcana.json").exists():
        choix_arcana = json.loads((NA.SORTIE / "choix_arcana.json").read_text())
        tableau_arcana = pd.read_csv(NA.SORTIE / "validation_arcana.csv")
        assert NA.choisir(tableau_arcana)["ligne"] == choix_arcana["ligne"]
        assert set(tableau_arcana["ligne"]) == set(NA.LIGNES)
        for nom in NA.LIGNES:
            dec_arcana = pd.concat([pd.read_csv(NA.SORTIE / "attribution" / p / f"{nom}.csv",
                                                parse_dates=["date"]).set_index("date")
                                    for p in ("v1718", "v1920")])
            mesure_arcana = 100 * NA.r2_arcana(dec_arcana)
            attendu_arcana = tableau_arcana.set_index("ligne").loc[nom, "part_factorielle_%"]
            assert abs(mesure_arcana - attendu_arcana) < 1e-8
        ok(f"neutralité Arcana-US : R² sur 14 facteurs recalculés, choix {choix_arcana['ligne']} confirmé")

# Régimes de marché (24/10, règle committée en f2add04) : régime de Markov et momentum des facteurs d'une formation
# inchangés sans les données de la formation et d'après, ni avec ces données perturbées ; signaux gardés identiques
# au recalcul ; choix recalculé sur 2017-2020 et écrit avant le test ; config.py inchangé.
if __name__ == "__main__":
    from . import regimes as RG
    pit_rg = RG.controle_point_dans_le_temps(RG.rendements_spy(), RG.facteurs_arcana(), RG.DATES_CONTROLE)
    msg_rg = ""
    if (RG.CACHE / "signaux.parquet").exists():
        sig_rg = RG.signaux()
        for x in pit_rg:
            ligne_rg = sig_rg.loc[pd.Timestamp(x["date"])]
            assert ligne_rg["p_agite"] == x["p_agite"] and ligne_rg["mom_f080"] == x["mom_f080"], x
        msg_rg = ", signaux du cache identiques au recalcul"
    if (RG.SORTIE / "choix.json").exists():
        ch_rg = RG.verifier_choix()
        msg_rg += f", choix « {ch_rg['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test, config.py inchangé"
    ok(f"régimes de marché : régime et momentum des formations du {', '.join(RG.DATES_CONTROLE)} inchangés sans les "
       f"données de la formation et d'après, ni avec elles perturbées{msg_rg}")

# F04 (24/10, règle committée en 2607bfc) : moteur à poches corrigé = backtest.simuler au rendement total, et R = F03 de
# la branche dividendes sur 2019-2020 ; tranches équilibrées de f-110 dans la tolérance (données synthétiques et chaque
# période calculée) ; choix de la construction et du nombre de lignes recalculés, écrits avant le test ; paramètres et
# positions de F04 conformes au mandat ; config.py inchangé.
if __name__ == "__main__":
    import sys as sys_f4
    from . import f04 as F4
    mt_f4 = F4.controle_moteur()
    assert mt_f4["ok"], mt_f4
    sys_f4.path.insert(0, str(C.KIT / "tests"))
    import test_f04 as T_f4
    T_f4.test_tranches_equilibrees_dans_la_tolerance()
    T_f4.test_tranche_refusee_hors_tolerance()
    msg_f4 = (f"F04 : moteur à poches = backtest.simuler au rendement total sur 2019-2020 (écart de VL "
              f"{mt_f4['ecart_relatif_VL_max']:.1e}), R = branche dividendes (IR net {mt_f4['IR_net']:.4f}) ; tranches "
              f"équilibrées dans la tolérance sur données synthétiques")
    if (F4.SORTIE / "choix.json").exists():
        ch_f4 = F4.verifier_choix()
        for p_f4 in ("v1718", "v1920", "test"):
            if (F4.SORTIE / f"{p_f4}.csv").exists():
                t_f4 = pd.read_csv(F4.SORTIE / f"{p_f4}.csv").set_index("ligne")
                e_f4 = float(t_f4.loc["f-110_etale3_equilibre", "expo_max_intermediaire"])
                assert e_f4 <= C.TOLERANCE_NEUTRALITE + 1e-9, (p_f4, e_f4)
        msg_f4 += f" et dans chaque période calculée ; construction « {ch_f4['ligne']} » = règle recalculée sur 2017-2020"
    if (F4.SORTIE / "choix_n.json").exists():
        cn_f4 = F4.verifier_choix_n()
        pp_f4, opts_f4 = F4.charger_parametres()
        assert pp_f4.n_long + pp_f4.n_short == cn_f4["n_total"] and opts_f4["construction"] == ch_f4["ligne"]
        assert opts_f4["rendement_total"] and pp_f4.bande == "partielle" and abs(pp_f4.brut_cible - 1.90) < 1e-12
        msg_f4 += f", N = {cn_f4['n_total']} = règle du 23/10 recalculée sur 2019-2020, parametres.json conforme"
    fichiers_f4 = sorted(F4.SORTIE.glob("positions_arcana_dollars_*.csv"))
    if fichiers_f4:
        pos_f4 = pd.concat([pd.read_csv(f) for f in fichiers_f4], ignore_index=True)
        g_f4 = pos_f4.groupby("Date")["Weight"]
        assert g_f4.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all() and (g_f4.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-6).all()
        assert g_f4.sum().between(C.MANDAT.net_min, C.MANDAT.net_max).all() and (g_f4.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-6).all()
        msg_f4 += f", positions Arcana conformes au mandat ({g_f4.ngroups} dates)"
    if (F4.SORTIE / "test_horodatage.json").exists():
        h_f4 = json.loads((F4.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        for nom_f4 in ("choix.json", "choix_n.json"):
            assert json.loads((F4.SORTIE / nom_f4).read_text(encoding="utf-8"))["ecrit_le"] < h_f4["debut_lecture"]
        msg_f4 += ", choix écrits avant la lecture du test"
    r_f4 = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_f4["n_long"], r_f4["n_short"], C.N_LONG_RETENU, C.N_SHORT_RETENU) == (136, 135, 136, 135)
    ok(msg_f4 + ", config.py et retenue.json inchangés")

# Part propre aux titres (24/10, 23:42) : choix exploratoire écrit et committé avant la resimulation du test, IR du
# registre retrouvés par les séries reprises ou resimulées, régression de F03 sur 2017-2020 recalculée à l'identique.
if __name__ == "__main__":
    from . import part_propre as PPR
    if (PPR.SORTIE / "choix.json").exists():
        ch_pp = PPR.choix_committe()
        m_pp = pd.read_csv(PPR.SORTIE / "mesures_2017_2020.csv").set_index("ligne")
        assert not m_pp["note"].fillna("").str.contains("écart au registre").any()
        reg_pp, _ = PPR.regression(PPR.lire_groupe(PPR.LIGNES["F03"], "2017-2020")["jour"], PPR.facteurs())
        assert abs(reg_pp["part_propre_%/an"] - m_pp.loc["F03", "part_propre_%/an"]) < 1e-6
        msg_pp = (f"part propre : {int(m_pp['registre_controle'].fillna(0).gt(0).sum())} lignes retrouvent l'IR du "
                  f"registre à 0,01 près, part propre de F03 sur 2017-2020 recalculée "
                  f"({reg_pp['part_propre_%/an']:.2f} % par an), candidate « {ch_pp['candidate_part_propre']} »")
        if (PPR.SORTIE / "test_horodatage.json").exists():
            h_pp = json.loads((PPR.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_pp["ecrit_le"] < h_pp["resimulation_test_debut"] <= h_pp["debut_lecture"]
            msg_pp += ", choix écrit avant la resimulation du test"
        ok(msg_pp + ", config.py inchangé")

# Interactions et horizons (24/10, règle committée en 537f0a2) : r, tau, r_c, tau_c et STMn d'un mois inchangés avec le
# panel et le fichier quotidien coupés à la fin du mois, puis avec les mois et séances d'après perturbés ; variables du
# cache identiques au recalcul ; choix recalculé sur 2017-2020 et écrit avant le test ; config.py inchangé.
if __name__ == "__main__":
    from . import interactions as IA
    msg_ia = ""
    if (IA.CACHE / "variables.parquet").exists():
        v_ia = IA.variables()
        pit_ia = IA.controle_point_dans_le_temps("2018-09-30", IA.lire_chars(), IA.lire_quotidien(), v_ia)
        msg_ia = f"variables de {pit_ia['mois']} inchangées sans les données d'après ni avec elles perturbées"
    s_ia = np.array([-3.0, -2.0, -1.0, 0.5])
    assert np.array_equal(IA.reclasser_perdants(s_ia, np.ones(4, bool), np.zeros(4), 3), s_ia)
    if (IA.SORTIE / "choix.json").exists():
        ch_ia = IA.verifier_choix()
        msg_ia += f", choix « {ch_ia['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test, config.py inchangé"
    ok(f"interactions et horizons : {msg_ia}")

# Neutralité élargie sur F04 (25/10, règle committée en f87c6a7) : contextes enrichis d'une formation inchangés sans
# les mois de panel postérieurs et avec les rendements perturbés ; tranches refusées dès qu'une colonne ajoutée sort de
# la tolérance (données synthétiques) ; choix recalculé sur 2017-2020 et écrit avant le test ; positions exportées
# conformes au mandat ; config.py inchangé.
if __name__ == "__main__":
    import sys as sys_fn
    from . import f04_neutralite as FN
    pit_fn = FN.controle_point_dans_le_temps()
    sys_fn.path.insert(0, str(C.KIT / "tests"))
    import test_f04_neutralite as T_fn
    T_fn.test_colonne_ajoutee_sur_lignes_gelees_refusee()
    T_fn.test_tranches_neutres_sur_toutes_les_colonnes()
    msg_fn = (f"neutralité élargie sur F04 : contextes des formations du {', '.join(x['formation'] for x in pit_fn)} "
              f"inchangés sans les mois d'après ni avec les rendements perturbés ; tranches contrôlées sur toutes les colonnes")
    if (FN.SORTIE / "choix.json").exists():
        ch_fn = FN.verifier_choix()
        for p_fn in ("v1718", "v1920", "test"):
            if (FN.SORTIE / f"{p_fn}.csv").exists():
                t_fn = pd.read_csv(FN.SORTIE / f"{p_fn}.csv")
                e_fn = t_fn.loc[t_fn["ligne"].isin(FN.CANDIDATS), "expo_elargie_max"].dropna()
                assert (e_fn <= C.TOLERANCE_NEUTRALITE + 1e-8).all(), (p_fn, e_fn)
        msg_fn += f" ; choix « {ch_fn['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test"
    fichiers_fn = sorted(FN.SORTIE.glob("positions_arcana_*.csv"))
    fichiers_fn = [f for f in fichiers_fn if not f.stem.endswith("_derniere")]
    if fichiers_fn:
        pos_fn = pd.concat([pd.read_csv(f) for f in fichiers_fn], ignore_index=True)
        g_fn = pos_fn.groupby("Date")["Weight"]
        assert g_fn.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all()
        assert (g_fn.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-6).all()
        assert g_fn.sum().between(C.MANDAT.net_min, C.MANDAT.net_max).all()
        assert (g_fn.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-6).all()
        msg_fn += f", positions Arcana conformes au mandat ({g_fn.ngroups} dates)"
    r_fn = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_fn["n_long"], r_fn["n_short"], r_fn["tampon"]) == (136, 135, 5.0)
    ok(msg_fn + ", config.py et retenue.json inchangés")

# Saisonnalité (25/10, règle committée en e434050) : S, S_sect et rho_sect d'un mois inchangés avec le panel coupé à
# la fin du mois, puis avec les mois d'après perturbés ; seas_1_1an de la ligne t = ret de la ligne t - 11 ; à poids
# nul, le mélange en rang redonne la prévision ; choix recalculé sur 2017-2020 et écrit avant le test ; config.py
# inchangé.
if __name__ == "__main__":
    import sys as sys_sa
    from . import saisonnalite as SA
    sys_sa.path.insert(0, str(C.KIT / "tests"))
    import test_saisonnalite as T_sa
    T_sa.test_point_dans_le_temps_futur_perturbe()
    T_sa.test_melange_poids_nul_identique_et_valeurs_gardees()
    msg_sa = "point dans le temps et mélange à poids nul vérifiés sur données synthétiques"
    if (SA.CACHE / "signaux.parquet").exists():
        p_sa, s_sa = SA.lire_panel(), SA.signaux()
        pit_sa = SA.controle_point_dans_le_temps("2018-09-30", p_sa, s_sa)
        cs_sa = SA.controle_seas(p_sa)
        msg_sa += (f" ; signal de {pit_sa['mois']} inchangé sans les données d'après ni avec elles perturbées, "
                   f"seas_1_1an = ret de t - 11 sur {cs_sa['paires']} paires")
    if (SA.SORTIE / "choix.json").exists():
        ch_sa = SA.verifier_choix()
        msg_sa += f" ; choix « {ch_sa['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test"
    if (SA.SORTIE / "test_horodatage.json").exists():
        h_sa = json.loads((SA.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        assert json.loads((SA.SORTIE / "choix.json").read_text(encoding="utf-8"))["ecrit_le"] < h_sa["debut_lecture"]
        msg_sa += f", test lu une fois ({h_sa['lecture']})"
    r_sa = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_sa["n_long"], r_sa["n_short"], C.N_LONG_RETENU, C.N_SHORT_RETENU) == (136, 135, 136, 135)
    ok(f"saisonnalité : {msg_sa}, config.py inchangé")

# Dossier du jury pour F04 à 271 lignes (25/10, lecture descriptive T56) : relevés sans effet sur le calcul (tests
# synthétiques) ; si les sorties existent, F04 reprise à écart de VL nul, sommes des décompositions retombées sur le
# moteur, positions Arcana conformes au mandat et chaque CSV sous 1 Mo ; config.py inchangé.
if __name__ == "__main__":
    import sys as sys_ju
    from . import jury as JU
    sys_ju.path.insert(0, str(C.KIT / "tests"))
    import test_jury as T_ju
    T_ju.test_regression_parts_et_expositions()
    T_ju.test_releve_des_ordres_sans_effet()
    msg_ju = "relevés sans effet et décompositions exactes sur données synthétiques"
    if (JU.SORTIE / "controles.json").exists():
        c_ju = json.loads((JU.SORTIE / "controles.json").read_text(encoding="utf-8"))
        assert c_ju["parametres_271_egaux_a_F03"] and c_ju["capacite_1Md_egale_simulation"]
        assert all(r["ok"] for r in c_ju["reprise"].values()), c_ju["reprise"]
        assert c_ju["attribution_somme"] < 1e-12 and c_ju["selection_somme"] < 1e-12
        f_ju = c_ju["fenetres"]
        for k_ju in ("brut", "emprunt", "cout"):
            assert abs(f_ju[f"{k_ju}_moteur_%/an"] - f_ju[f"{k_ju}_lignes_%/an"]) < 1e-9, (k_ju, f_ju)
        h_ju = json.loads((JU.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        msg_ju += f" ; F04 reprise sur {', '.join(c_ju['reprise'])} à écart de VL nul, lecture {h_ju['lecture']}"
        pos_ju = pd.concat([pd.read_csv(f) for f in sorted(JU.SORTIE.glob("positions_arcana_dollars*.csv"))],
                           ignore_index=True)
        g_ju = pos_ju.groupby("Date")["Weight"]
        assert g_ju.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all()
        assert (g_ju.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-6).all()
        assert g_ju.sum().between(C.MANDAT.net_min, C.MANDAT.net_max).all()
        assert (g_ju.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-6).all()
        assert all(f.stat().st_size <= JU.TAILLE_MAX_CSV for f in JU.SORTIE.glob("*.csv"))
        msg_ju += f", positions Arcana conformes au mandat ({g_ju.ngroups} dates), chaque CSV sous 1 Mo"
    r_ju = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_ju["n_long"], r_ju["n_short"], C.N_LONG_RETENU, C.N_SHORT_RETENU) == (136, 135, 136, 135)
    ok(f"dossier jury F04 : {msg_ju}, config.py inchangé")

# Neutralité aux expositions Arcana estimées par titre (25/10, règle committée en 84413dc) : expositions d'une
# formation inchangées quand les rendements des titres, des facteurs et le taux sans risque sont remplacés par du bruit
# à partir de la séance de formation ; visées nulles sans effet sur les poids ; tranche de f-172 refusée hors de sa
# visée (données synthétiques) ; choix recalculé sur 2017-2020 et écrit avant le test ; positions exportées conformes
# au mandat ; config.py inchangé.
if __name__ == "__main__":
    import sys as sys_ea
    from . import expositions_arcana as EA
    pit_ea = EA.controle_point_dans_le_temps("v1718", (0, 23))
    sys_ea.path.insert(0, str(C.KIT / "tests"))
    import test_expositions_arcana as T_ea
    T_ea.test_donnees_futures_sans_effet()
    T_ea.test_visees_nulles_redonnent_les_poids()
    T_ea.test_tranche_hors_visee_refusee()
    msg_ea = (f"expositions Arcana estimées : formations du {', '.join(x['formation'] for x in pit_ea)} inchangées "
              f"avec les données d'après perturbées (dernière séance lue la veille) ; visées nulles sans effet ; "
              f"tranche hors visée refusée")
    if (EA.SORTIE / "choix.json").exists():
        ch_ea = EA.verifier_choix()
        for p_ea in ("v1718", "v1920", "test"):
            if (EA.SORTIE / f"{p_ea}.csv").exists():
                t_ea = pd.read_csv(EA.SORTIE / f"{p_ea}.csv")
                e_ea = t_ea.loc[t_ea["ligne"].isin(EA.CANDIDATS), "expo_elargie_max"].dropna()
                assert (e_ea <= C.TOLERANCE_NEUTRALITE + 1e-8).all(), (p_ea, e_ea)
        msg_ea += f" ; choix « {ch_ea['ligne']} » = règle recalculée sur 2017-2020, export « {ch_ea['export']} »"
    if (EA.SORTIE / "test_horodatage.json").exists():
        h_ea = json.loads((EA.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        assert json.loads((EA.SORTIE / "choix.json").read_text(encoding="utf-8"))["ecrit_le"] < h_ea["debut_lecture"]
        msg_ea += f", choix écrit avant la lecture du test ({h_ea['lecture']})"
    fichiers_ea = [f for f in sorted(EA.SORTIE.glob("positions_arcana_*.csv")) if not f.stem.endswith("_derniere")]
    if fichiers_ea:
        pos_ea = pd.concat([pd.read_csv(f) for f in fichiers_ea], ignore_index=True)
        g_ea = pos_ea.groupby("Date")["Weight"]
        assert g_ea.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all()
        assert (g_ea.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-6).all()
        assert g_ea.sum().between(C.MANDAT.net_min, C.MANDAT.net_max).all()
        assert (g_ea.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-6).all()
        msg_ea += f", positions Arcana conformes au mandat ({g_ea.ngroups} dates)"
    r_ea = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_ea["n_long"], r_ea["n_short"], r_ea["tampon"]) == (136, 135, 5.0)
    ok(msg_ea + ", config.py et retenue.json inchangés")

# Momentum résiduel (25/10, règle committée en eb7dfaa) : signal égal au calcul direct, inchangé sans les données
# d'après ni avec elles perturbées (données synthétiques puis un mois réel) ; M_ff3 retombe sur resff3_12_1 du panel ;
# à poids nul, le mélange en rang redonne la prévision ; choix recalculé sur 2017-2020 et écrit avant le test ;
# config.py inchangé.
if __name__ == "__main__":
    import sys as sys_mr
    from . import momentum_residuel as MRES
    sys_mr.path.insert(0, str(C.KIT / "tests"))
    import test_momentum_residuel as T_mr
    T_mr.test_signal_egal_au_calcul_direct()
    T_mr.test_point_dans_le_temps_futur_perturbe()
    T_mr.test_melange_poids_nul_identique()
    msg_mr = "calcul direct, point dans le temps et mélange à poids nul vérifiés sur données synthétiques"
    if (MRES.CACHE / "signaux.parquet").exists():
        p_mr, s_mr = MRES.lire_panel(), MRES.signaux()
        pit_mr = MRES.controle_point_dans_le_temps("2018-09-30", p_mr, s_mr)
        cr_mr = MRES.controle_resff3(s_mr)
        msg_mr += (f" ; signal de {pit_mr['mois']} inchangé sans les données d'après ni avec elles perturbées, "
                   f"M_ff3 contre resff3_12_1 : corrélation de rang moyenne {cr_mr['corr_rang_moyenne']:.3f}")
    if (MRES.SORTIE / "choix.json").exists():
        ch_mr = MRES.verifier_choix()
        msg_mr += f" ; choix « {ch_mr['ligne']} » = règle recalculée sur 2017-2020, écrit avant le test"
    if (MRES.SORTIE / "test_horodatage.json").exists():
        h_mr = json.loads((MRES.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        assert json.loads((MRES.SORTIE / "choix.json").read_text(encoding="utf-8"))["ecrit_le"] < h_mr["debut_lecture"]
        msg_mr += f", test lu une fois ({h_mr['lecture']})"
    r_mr = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_mr["n_long"], r_mr["n_short"], C.N_LONG_RETENU, C.N_SHORT_RETENU) == (136, 135, 136, 135)
    ok(f"momentum résiduel : {msg_mr}, config.py inchangé")

# Dossier du jury pour f-172 en face de F04 (25/10, lecture descriptive T59) : F04 garde ses dossiers et sa lecture,
# relevé de capacité du signal mêlé et libellés vérifiés (tests synthétiques) ; si les sorties existent, f-172 reprise
# à écart de VL nul contre les séries de kit.expositions_arcana, sommes des décompositions retombées sur le moteur,
# positions Arcana conformes au mandat et chaque CSV sous 1 Mo ; config.py inchangé.
if __name__ == "__main__":
    import sys as sys_j2
    from . import jury as J2
    sys_j2.path.insert(0, str(C.KIT / "tests"))
    import test_jury as T_j2
    T_j2.test_modele_f04_inchange_et_f172_a_part()
    T_j2.test_etiqueter_et_nombres_a_la_francaise()
    msg_j2 = "F04 garde ses dossiers et sa lecture, libellés renommés pour f-172 seulement"
    S_j2 = J2.F172.sortie
    if (S_j2 / "controles.json").exists():
        c_j2 = json.loads((S_j2 / "controles.json").read_text(encoding="utf-8"))
        assert c_j2["modele"] == J2.F172.nom and c_j2["parametres_271_egaux_a_F03"]
        assert c_j2["capacite_1Md_egale_simulation"]
        assert all(r["ok"] for r in c_j2["reprise"].values()), c_j2["reprise"]
        assert c_j2["attribution_somme"] < 1e-12 and c_j2["selection_somme"] < 1e-12
        f_j2 = c_j2["fenetres"]
        for k_j2 in ("brut", "emprunt", "cout"):
            assert abs(f_j2[f"{k_j2}_moteur_%/an"] - f_j2[f"{k_j2}_lignes_%/an"]) < 1e-9, (k_j2, f_j2)
        h_j2 = json.loads((S_j2 / "test_horodatage.json").read_text(encoding="utf-8"))
        assert h_j2["lecture"] == J2.F172.lecture and h_j2["modele"] == J2.F172.nom
        msg_j2 += f" ; f-172 reprise sur {', '.join(c_j2['reprise'])} à écart de VL nul, lecture {h_j2['lecture']}"
        pos_j2 = pd.concat([pd.read_csv(f) for f in sorted(S_j2.glob("positions_arcana_dollars*.csv"))],
                           ignore_index=True)
        g_j2 = pos_j2.groupby("Date")["Weight"]
        assert g_j2.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all()
        assert (g_j2.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-6).all()
        assert g_j2.sum().between(C.MANDAT.net_min, C.MANDAT.net_max).all()
        assert (g_j2.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-6).all()
        assert all(f.stat().st_size <= J2.TAILLE_MAX_CSV for f in S_j2.glob("*.csv"))
        msg_j2 += f", positions Arcana conformes au mandat ({g_j2.ngroups} dates), chaque CSV sous 1 Mo"
    r_j2 = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_j2["n_long"], r_j2["n_short"], C.N_LONG_RETENU, C.N_SHORT_RETENU) == (136, 135, 136, 135)
    ok(f"dossier jury f-172 : {msg_j2}, config.py inchangé")

# Rotation de f-172 (25/10, règle committée en 2e30736) : colonnes lissées de f-180 inchangées quand les rendements
# des titres, des facteurs et le taux sans risque sont remplacés par du bruit à partir de la formation, première séance
# lue f - 294 ; poids 4/7, 2/7, 1/7 ; visée de f-181 aux trois quarts ; contextes de f-182 (données synthétiques) ;
# choix recalculé sur 2017-2020 et écrit avant le test ; positions exportées conformes au mandat ; config.py inchangé.
if __name__ == "__main__":
    import sys as sys_fr
    from . import f172_raffine as FR
    pit_fr = FR.controle_point_dans_le_temps("v1718", (0, 23))
    sys_fr.path.insert(0, str(C.KIT / "tests"))
    import test_f172_raffine as T_fr
    T_fr.test_lissage_poids_et_renormalisation()
    T_fr.test_point_dans_le_temps_des_colonnes_lissees()
    T_fr.test_visee_aux_trois_quarts()
    T_fr.test_contextes_des_variantes()
    msg_fr = (f"f-172 raffinée : colonnes lissées des formations du {', '.join(x['formation'] for x in pit_fr)} "
              f"inchangées avec les données d'après perturbées (première séance lue "
              f"{pit_fr[0]['premiere_seance_lue']}, dernière la veille) ; lissage, visée aux trois quarts et contextes "
              f"vérifiés sur données synthétiques")
    if (FR.SORTIE / "choix.json").exists():
        ch_fr = FR.verifier_choix()
        for p_fr in ("v1718", "v1920", "test"):
            if (FR.SORTIE / f"{p_fr}.csv").exists():
                t_fr = pd.read_csv(FR.SORTIE / f"{p_fr}.csv")
                e_fr = t_fr.loc[t_fr["ligne"].isin(FR.CANDIDATS + [FR.COMPARAISON]), "expo_elargie_max"].dropna()
                assert (e_fr <= C.TOLERANCE_NEUTRALITE + 1e-8).all(), (p_fr, e_fr)
        msg_fr += f" ; choix « {ch_fr['ligne']} » = règle recalculée sur 2017-2020"
    if (FR.SORTIE / "test_horodatage.json").exists():
        h_fr = json.loads((FR.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        assert json.loads((FR.SORTIE / "choix.json").read_text(encoding="utf-8"))["ecrit_le"] < h_fr["debut_lecture"]
        msg_fr += f", choix écrit avant la lecture du test ({h_fr['lecture']})"
    fichiers_fr = [f for f in sorted(FR.SORTIE.glob("positions_arcana_*.csv")) if not f.stem.endswith("_derniere")]
    if fichiers_fr:
        pos_fr = pd.concat([pd.read_csv(f) for f in fichiers_fr], ignore_index=True)
        g_fr = pos_fr.groupby("Date")["Weight"]
        assert g_fr.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all()
        assert (g_fr.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-6).all()
        assert g_fr.sum().between(C.MANDAT.net_min, C.MANDAT.net_max).all()
        assert (g_fr.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-6).all()
        msg_fr += f", positions Arcana conformes au mandat ({g_fr.ngroups} dates)"
    r_fr = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    assert (r_fr["n_long"], r_fr["n_short"], C.N_LONG_RETENU, C.N_SHORT_RETENU) == (136, 135, 136, 135)
    ok(msg_fr + ", config.py inchangé")

# Moyennes Ridge (25/10) : calendrier et invariance aux cibles postérieures, choix antérieur à la lecture du test.
if __name__ == "__main__":
    from . import ridge_moyenne as RM
    import test_ridge_moyenne as T_rm
    T_rm.test_calendrier_et_moyenne()
    T_rm.test_cibles_futures_ne_modifient_pas_prevision()
    if (RM.SORTIE / "choix.json").exists():
        ch_rm = json.loads((RM.SORTIE / "choix.json").read_text(encoding="utf-8"))
        reg_rm = pd.read_csv(RM.SORTIE / "regroupe.csv")
        assert RM.choisir(reg_rm)["ligne"] == ch_rm["ligne"]
        if (RM.SORTIE / "test_horodatage.json").exists():
            h_rm = json.loads((RM.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_rm["ecrit_le"] < h_rm["debut_lecture"]
    ok("moyennes Ridge : calendrier, cible future et règle de choix vérifiés")

# f-190 (25/10) : score f-132, construction f-172 ; contrôle du point dans le temps et du choix préalable.
if __name__ == "__main__":
    from . import f132_suite as S190
    import test_f132_suite as T190
    T190.test_regle_choix_unique()
    T190.test_contexte_combine_1718()
    ctl190 = S190.controle_point_dans_le_temps()
    assert len(ctl190["formations_arcana"]) == 2
    msg190 = "f-190 : score antérieur à l'année prévue, Arcana arrêtée la veille des formations, combinaison testée"
    if (S190.SORTIE_B / "choix.json").exists():
        reg190 = pd.read_csv(S190.SORTIE_B / "regroupe.csv")
        choix190 = json.loads((S190.SORTIE_B / "choix.json").read_text(encoding="utf-8"))
        assert S190.choisir(reg190)["ligne"] == choix190["ligne"]
        if (S190.SORTIE_B / "test_horodatage.json").exists():
            horo190 = json.loads((S190.SORTIE_B / "test_horodatage.json").read_text(encoding="utf-8"))
            assert choix190["ecrit_le"] < horo190["debut_lecture"]
            msg190 += f", choix committé avant {horo190['lecture']}"
    ok(msg190)

# Pipeline des deux modèles déjà lus : mêmes VL que T56/T61-T62, mandat à chaque tranche et rendu F03 conservé.
if __name__ == "__main__":
    import subprocess
    from . import pipeline_modeles as PM
    from . import f04 as F4
    from . import ridge_moyenne as RM

    for modele, dossier in (("F04", C.SORTIES / "rendu_f04"), ("f-132", C.SORTIES / "rendu_f132")):
        for periode in PM.PERIODES:
            res, _, _ = PM.simuler(modele, periode)
            ref = (F4.lire_pickle(F4.chemin_series(periode, "f-110_etale3_equilibre"))["jour"] if modele == "F04"
                   else RM.lire_serie(periode, "f-132_estimations")["jour"])
            assert res["jour"].index.equals(ref.index)
            assert np.array_equal(res["jour"]["nav"].to_numpy(), ref["nav"].to_numpy())
            csv_nav = pd.read_csv(dossier / f"serie_{periode}.csv")["nav"].to_numpy()
            assert np.array_equal(csv_nav, ref["nav"].to_numpy())
            assert all(C.MANDAT.n_min <= f["n"] <= C.MANDAT.n_max and f["brut"] <= C.MANDAT.brut_max + 1e-9
                       and C.MANDAT.net_min - 1e-9 <= f["net"] <= C.MANDAT.net_max + 1e-9
                       and f["wmax"] <= C.MANDAT.poids_max + 1e-9
                       and f["me_min_short"] >= C.MANDAT.plancher_short_me for f in res["formations"])
            ok(f"pipeline {modele} {periode} : écart VL nul, {len(res['formations'])} tranches conformes")
        if dossier.exists():
            p = pd.read_csv(dossier / "positions_brutes.csv")
            poids = p.groupby("date")["poids"]
            assert poids.size().between(C.MANDAT.n_min, C.MANDAT.n_max).all()
            assert (poids.apply(lambda w: w.abs().sum()) <= C.MANDAT.brut_max + 1e-9).all()
            assert poids.sum().between(C.MANDAT.net_min - 1e-9, C.MANDAT.net_max + 1e-9).all()
            assert (poids.apply(lambda w: w.abs().max()) <= C.MANDAT.poids_max + 1e-9).all()
            assert len(p["date"].unique()) == len(res["formations"])
            for f in dossier.glob("*.csv"):
                if f.stat().st_size >= 1_000_000:
                    assert not subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT,
                                              capture_output=True).returncode == 0, f"gros fichier suivi : {f}"
    for f in sorted((C.SORTIES / "rendu").glob("*.csv")):
        ancien = subprocess.run(["git", "show", f"origin/main:{f.relative_to(C.KIT)}"], cwd=C.KIT,
                                 capture_output=True, check=True).stdout
        assert f.read_bytes() == ancien, f"rendu F03 différent de origin/main : {f}"
    ok("pipeline F03 : quatre fichiers de rendu identiques à origin/main, octet par octet")

# Robustesse F04 / f-132 : la base à 271 lignes retrouve les séries du jury et de ridge_moyenne.
if __name__ == "__main__":
    import pickle as pickle_rob
    from . import jury as JU_rob
    from . import pipeline_modeles as PM_rob
    from . import ridge_moyenne as RM_rob

    jury_controles_rob = json.loads((C.SORTIES / "jury" / "controles.json").read_text(encoding="utf-8"))
    for periode_rob in PM_rob.PERIODES:
        assert jury_controles_rob["reprise"][periode_rob]["ecart_relatif_VL_max"] == 0
        for modele_rob in ("F04", "f-132"):
            fichier_rob = C.CACHE / "robustesse_f132" / f"{periode_rob}_base_{modele_rob}.pkl"
            base_rob = pickle_rob.loads(fichier_rob.read_bytes())
            if modele_rob == "F04":
                prep_rob = PM_rob.preparer(modele_rob, periode_rob)
                jury_rob, _ = JU_rob.simuler(periode_rob, prep_rob)
                reference_rob = jury_rob["jour"]
            else:
                reference_rob = RM_rob.lire_serie(periode_rob, "f-132_estimations")["jour"]
            assert base_rob.index.equals(reference_rob.index)
            assert np.array_equal(base_rob["nav"].to_numpy(), reference_rob["nav"].to_numpy())
        ok(f"robustesse {periode_rob} : VL de base égales au jury et à ridge_moyenne")

# Mélange de livres cibles (25/10, f-210 à f-212) : tests synthétiques, mélange à 100 % F04 = F04 sur 2019-2020 à écart
# de VL nul, choix committé avant la lecture du test.
if __name__ == "__main__":
    import sys as sys_el
    sys_el.path.insert(0, str(C.KIT / "tests"))
    from . import ensemble_livres as EL
    import test_ensemble_livres as T_el
    T_el.test_repartition_redonne_le_livre()
    T_el.test_melange_a_cent_pour_cent_bit_pour_bit()
    T_el.test_garde_du_nombre_de_lignes()
    T_el.test_melange_suit_les_livres_virtuels()
    ctl_el = EL.controle_cent_pour_cent("v1920", noms=("F04_100",))
    assert ctl_el["F04_100"]["ok"], ctl_el
    msg_el = "mélange de livres : tests synthétiques, 100 % F04 = F04 sur 2019-2020 à écart de VL nul"
    if (EL.SORTIE / "choix.json").exists():
        ch_el = json.loads((EL.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert EL.choisir(pd.read_csv(EL.SORTIE / "regroupe.csv"))["ligne"] == ch_el["ligne"]
        msg_el += f", choix {ch_el['ligne']} retrouvé"
        if (EL.SORTIE / "test_horodatage.json").exists():
            h_el = json.loads((EL.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_el["ecrit_le"] < h_el["debut_lecture"]
            assert h_el["controle"]["ecart_relatif_VL_max_F04_100"] == 0
            msg_el += f", committé avant {h_el['lecture']}, 100 % F04 = F04 sur le test"
    ok(msg_el)

# Ridge selon la taille (25/10, f-200 à f-202) : segments, calendrier de F04, invariance au futur, choix avant le test.
if __name__ == "__main__":
    from . import ridge_taille as RT
    import test_ridge_taille as T_rt
    T_rt.test_grande_moitie_mediane_du_mois()
    T_rt.test_calendrier_de_f04()
    for ligne_rt in (RT.KIT,) + RT.VARIANTES:
        T_rt.test_previsions_insensibles_au_futur(ligne_rt)
    T_rt.test_interactions_ne_lisent_que_l_entrainement()
    msg_rt = "Ridge selon la taille : segments, calendrier de F04 et invariance au futur vérifiés"
    if (RT.SORTIE / "controles.json").exists():
        ctl_rt = json.loads((RT.SORTIE / "controles.json").read_text(encoding="utf-8"))
        assert ctl_rt["ok"] and ctl_rt["reproduction_F04"]["ok_alpha"]
        msg_rt += f", F04 reproduite (rang mini {min(ctl_rt['reproduction_F04'][p]['rho_min'] for p in RT.VALIDATION):.6f})"
    if (RT.SORTIE / "choix.json").exists():
        ch_rt = json.loads((RT.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert RT.choisir(pd.read_csv(RT.SORTIE / "regroupe.csv"))["ligne"] == ch_rt["ligne"]
        if (RT.SORTIE / "test_horodatage.json").exists():
            h_rt = json.loads((RT.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_rt["ecrit_le"] < h_rt["debut_lecture"]
            msg_rt += f", choix écrit avant {h_rt['lecture']}"
    ok(msg_rt)

# Nombre d'estimations moyennées dans f-132 (25/10, f-260 à f-262) : listes et poids, prévisions de f-132 reproduites
# à écart nul sur 2019-2020, contrôle de VL et choix committé avant la lecture du test.
if __name__ == "__main__":
    from . import ridge_moyenne as RM_vf
    from . import vintages_f132 as VF
    import test_vintages_f132 as T_vf
    T_vf.test_listes_et_poids()
    T_vf.test_calendrier_avant_l_annee_predite()
    T_vf.test_moyenne_equiponderee_comme_ridge_moyenne()
    cles_vf, Z_vf, mc_vf, S_vf = RM_vf.contexte("2020-12")
    prev_vf, _ = VF.predire("v1920", cles_vf, Z_vf, mc_vf, S_vf, lignes=(VF.CONTROLE,))
    assert VF.ecart_previsions(prev_vf[VF.CONTROLE], RM_vf.previsions("v1920", VF.F132)) == 0.0
    msg_vf = "vintages de f-132 : listes et poids, prévisions de f-132 reproduites à écart nul sur 2019-2020"
    if (VF.SORTIE / "choix.json").exists():
        ch_vf = json.loads((VF.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert all(v == 0.0 for v in ch_vf["controle_vl_f132"].values())
        assert VF.choisir(pd.read_csv(VF.SORTIE / "regroupe.csv"))["ligne"] == ch_vf["ligne"]
        msg_vf += f", VL de f-132 retrouvée, choix {ch_vf['ligne']} retrouvé"
        if (VF.SORTIE / "test_horodatage.json").exists():
            h_vf = json.loads((VF.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_vf["ecrit_le"] < h_vf["debut_lecture"]
            assert h_vf["ecart_relatif_VL_max_controle"] == 0.0
            msg_vf += f", committé avant {h_vf['lecture']}, VL de f-132 retrouvée sur le test"
    ok(msg_vf)

# Consensus des estimations pour la jambe courte (25/10, f-250 à f-252) : tests synthétiques, moyenne des estimations =
# f-132, filtre à 100 % = f-132 sur 2019-2020 à écart de VL nul, choix committé avant la lecture du test.
if __name__ == "__main__":
    import sys as sys_sc
    sys_sc.path.insert(0, str(C.KIT / "tests"))
    from . import shorts_consensus as SC
    import test_shorts_consensus as T_sc
    T_sc.test_tiers_en_entiers()
    T_sc.test_consensus_une_deux_trois_estimations()
    T_sc.test_score_court()
    T_sc.test_filtre_a_cent_pour_cent_egal_choix_habituel()
    T_sc.test_filtre_du_tiers()
    msg_sc = "consensus des shorts : tests synthétiques"
    if SC.chemin_estimations("v1920").exists():
        ctl_sc = SC.controle_moyenne("v1920")
        assert ctl_sc["ok"], ctl_sc
        prep_sc = SC.preparer("v1920")
        res_sc, _, _, _ = SC.simuler("f-251_seuil100", "v1920", prep_sc)
        ecart_sc = SC.ecart_vl(res_sc["jour"], SC.serie("v1920", SC.REFERENCE)["jour"])
        assert ecart_sc == 0.0, ecart_sc
        msg_sc += ", moyenne des estimations = f-132, filtres à 100 % = f-132 sur 2019-2020 (écart de VL nul)"
    if (SC.SORTIE / "choix.json").exists():
        ch_sc = json.loads((SC.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert SC.choisir(pd.read_csv(SC.SORTIE / "regroupe.csv"))["ligne"] == ch_sc["ligne"]
        msg_sc += f", choix {ch_sc['ligne']} retrouvé"
        if (SC.SORTIE / "test_horodatage.json").exists():
            h_sc = json.loads((SC.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_sc["ecrit_le"] < h_sc["debut_lecture"]
            assert h_sc["controle"]["ecart_relatif_VL_max_f132"] == 0
            msg_sc += f", committé avant {h_sc['lecture']}, f-132 resimulée = f-132 sur le test"
    ok(msg_sc)

# Poids par skfolio dans les jambes de f-132 (25/10, f-270 à f-272) : fenêtre avant la décision, manquants, crochet à
# 1 / vol, tests skfolio quand elle est chargée (uv run --with skfolio==1.8.1), chemin à 1 / rvol_21d = f-132 sur
# 2019-2020 à écart de VL nul, choix committé avant la lecture du test.
if __name__ == "__main__":
    import importlib.util as iu_sk
    import sys as sys_sk
    sys_sk.path.insert(0, str(C.KIT / "tests"))
    from . import ridge_moyenne as RM_sk
    from . import skfolio_f132 as SK
    import test_skfolio_f132 as T_sk
    T_sk.test_fenetre_refuse_la_seance_de_decision()
    T_sk.test_fenetre_ne_lit_que_les_252_seances_avant()
    T_sk.test_fenetre_manquants_centres_et_remis_a_l_echelle()
    T_sk.test_crochet_controle_egal_a_la_formule_de_cibles()
    T_sk.test_conviction_plancher_comme_f005()
    msg_sk = "skfolio sur f-132 : fenêtre avant la décision, manquants, crochet à 1 / vol"
    if iu_sk.find_spec("skfolio") is not None:
        T_sk.test_hrp_et_budget_de_risque()
        T_sk.test_debruitage_refait_comme_skfolio()
        T_sk.test_poids_jambe_des_trois_variantes()
        msg_sk += f", HRP, budget de risque et débruitage (skfolio {SK.version_skfolio()})"
    else:
        msg_sk += f", tests skfolio sautés (uv run --with skfolio=={SK.VERSION_SKFOLIO} pour les lancer)"
    if RM_sk.chemin_serie("v1920", SK.LIGNE_F132).exists():
        res_sk, _, _, jf_sk = SK.simuler(SK.CONTROLE, "v1920", SK.preparer("v1920"))
        assert SK.ecart_vl(res_sk["jour"], SK.serie("v1920", SK.REFERENCE)["jour"]) == 0.0
        assert int(jf_sk["repli_formation"].sum()) == 0
        msg_sk += ", chemin à 1 / rvol_21d = f-132 sur 2019-2020 (écart de VL nul)"
    if (SK.SORTIE / "choix.json").exists():
        ch_sk = json.loads((SK.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert SK.choisir(pd.read_csv(SK.SORTIE / "regroupe.csv"))["ligne"] == ch_sk["ligne"]
        msg_sk += f", choix {ch_sk['ligne']} retrouvé"
        if (SK.SORTIE / "test_horodatage.json").exists():
            h_sk = json.loads((SK.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_sk["ecrit_le"] < h_sk["debut_lecture"]
            assert h_sk["controle_chemin"]["ecart_relatif_VL_max"] == 0.0
            assert h_sk["point_dans_le_temps_2021"]["ok"]
            msg_sk += f", committé avant {h_sk['lecture']}, f-132 retrouvée sur le test"
    ok(msg_sk)

# Leviers doux sur la part factorielle de f-132 (25/10, f-290 à f-292) : tests synthétiques (part 0 et plafond infini =
# F04, part 0,5 = f-172, plafond tenu), f-132 resimulée par le module à écart de VL nul sur 2019-2020, choix committé
# avant la lecture du test.
if __name__ == "__main__":
    import sys as sys_ff
    sys_ff.path.insert(0, str(C.KIT / "tests"))
    from . import facteurs_f132 as FF
    import test_facteurs_f132 as T_ff
    T_ff.test_neutre_redonne_f04()
    T_ff.test_moitie_redonne_f172()
    T_ff.test_plafond_sectoriel()
    T_ff.test_plafond_infini_ne_touche_a_rien()
    T_ff.test_tranches()
    T_ff.test_choix()
    msg_ff = "leviers doux sur f-132 : tests synthétiques (neutre = F04, moitié = f-172, plafond tenu)"
    if (FF.SORTIE / "controles.json").exists():
        ctl_ff = json.loads((FF.SORTIE / "controles.json").read_text(encoding="utf-8"))
        assert ctl_ff["ok"], ctl_ff
        prep_ff = FF.preparer("v1920")
        res_ff, _ = FF.simuler(FF.CONTROLE_F132, "v1920", prep_ff, FF.estimations("v1920", prep_ff))
        ecart_ff = FF.ecart_vl(res_ff["jour"], FF.serie("v1920", FF.REFERENCE)["jour"])
        assert ecart_ff == 0.0, ecart_ff
        msg_ff += ", contrôles passés, f-132 resimulée = f-132 sur 2019-2020 (écart de VL nul)"
    if (FF.SORTIE / "choix.json").exists():
        ch_ff = json.loads((FF.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert FF.choisir(pd.read_csv(FF.SORTIE / "regroupe.csv"))["ligne"] == ch_ff["ligne"]
        msg_ff += f", choix {ch_ff['ligne']} retrouvé"
        if (FF.SORTIE / "test_horodatage.json").exists():
            h_ff = json.loads((FF.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_ff["ecrit_le"] < h_ff["debut_lecture"]
            assert h_ff["controle"]["ecart_relatif_VL_max_f132"] == 0.0
            msg_ff += f", committé avant {h_ff['lecture']}, f-132 resimulée = f-132 sur le test"
    ok(msg_ff)

# Dossier f-271 : archive T71 reproductible, gel publié du 27/10 retrouvé sans plafond, rendu plafonné cohérent sur
# trois périodes, plafond sectoriel et largeur tenus sur chaque livre exécuté.
if __name__ == "__main__":
    import io as io_271
    import subprocess as sp_271
    from . import pipeline_modeles as PM_271
    from . import skfolio_f132 as SK_271
    import importlib.util as iu_271

    GEL_SANS_PLAFOND_271 = "fbbebf8"   # gel f-271 publié le 27/10, avant le plafond sectoriel du 28/10
    dossier_271 = C.SORTIES / "rendu_f271"
    plafond_271 = PM_271.params_f271().plafond_secteur
    beta_vise_271 = PM_271.params_f271().beta_vise
    assert PM_271.params_f271(None).beta_vise == 0.0      # sans plafond : ni plafond ni bêta visé, f-271 publié
    for periode_271 in PM_271.PERIODES:
        archive_271 = SK_271.serie(periode_271, SK_271.BUDGET)["jour"]
        if iu_271.find_spec("skfolio") is not None:
            ancien_271, _, _ = PM_271.simuler("f-271", periode_271, exclure_radies=False, plafond=None)
            assert np.array_equal(ancien_271["jour"]["nav"].to_numpy(), archive_271["nav"].to_numpy())
            publie_271, _, _ = PM_271.simuler("f-271", periode_271, plafond=None, beta_vise=0.0)
            gel_271 = sp_271.run(["git", "show", f"{GEL_SANS_PLAFOND_271}:sorties/rendu_f271/serie_{periode_271}.csv"],
                                 cwd=C.KIT, capture_output=True, check=True).stdout
            nav_gel_271 = pd.read_csv(io_271.BytesIO(gel_271))["nav"].to_numpy()
            assert np.array_equal(publie_271["jour"]["nav"].to_numpy(), nav_gel_271), "f-271 sans plafond ≠ gel publié"
            nouveau_271, obj_271, livre_271 = PM_271.simuler("f-271", periode_271)
            if plafond_271 is not None:
                ctl_plafond_271 = nouveau_271["controle_plafond"]
                assert ctl_plafond_271["secteur_max"] <= plafond_271 + 1e-6, ctl_plafond_271
                assert ctl_plafond_271["secteurs_detenus_min"] >= 5, ctl_plafond_271
                # f-271-SB : bêta ex ante de chaque cible de formation au bêta visé de config.py
                betas_271 = [float(c @ np.nan_to_num(livre_271["formations"][s]["beta_ex_ante"], nan=1.0))
                             for s, c in obj_271.cibles]
                assert max(abs(x - beta_vise_271) for x in betas_271) < 1e-6, (min(betas_271), max(betas_271))
        fichier_271 = dossier_271 / f"serie_{periode_271}.csv"
        if fichier_271.exists():
            nav_271 = pd.read_csv(fichier_271)["nav"].to_numpy()
            if iu_271.find_spec("skfolio") is not None:
                assert np.allclose(nav_271, nouveau_271["jour"]["nav"].to_numpy(), rtol=1e-12)
    arcana_271 = dossier_271 / "arcana_upload_f271.csv"
    if arcana_271.exists():
        a_271 = pd.read_csv(arcana_271)
        b_271 = pd.read_csv(C.SORTIES / "rendu_f132" / "arcana_upload_f132.csv")
        assert list(a_271.columns) == ["Date", "Ticker", "Net Invested", "Asset Class"]
        assert set(a_271["Date"]) == set(b_271["Date"]) and a_271["Date"].nunique() == 68
        assert not a_271.duplicated(["Date", "Ticker"]).any()
        assert a_271["Ticker"].str.endswith(" US").all() and a_271["Asset Class"].eq("Equity").all()
    ctl_271 = C.SORTIES / "jury_f271" / "controles.json"
    if ctl_271.exists():
        reprise_271 = json.loads(ctl_271.read_text(encoding="utf-8"))["reprise"]
        assert all(reprise_271[p]["ecart_relatif_VL_max"] <= 1e-12 for p in PM_271.PERIODES)
    ok(f"f-271 : T71 reproductible, gel {GEL_SANS_PLAFOND_271} retrouvé sans plafond ni bêta visé, rendu au plafond "
       f"{plafond_271} et bêta ex ante visé {beta_vise_271:+.2f} retrouvé sur trois périodes, secteurs tenus sur chaque "
       f"livre, bêta des cibles à la visée, export Arcana contrôlé")

# Signaux d'Open Source Asset Pricing (25/10, audit puis f-280 à f-282) : calendrier des décalages, corrélation par
# paires, verdict de l'audit retrouvé depuis son tableau, contrôles et choix committés avant la lecture du test.
if __name__ == "__main__":
    import sys as sys_os
    sys_os.path.insert(0, str(C.KIT / "tests"))
    from . import osap as OS
    import test_osap as T_os
    T_os.test_decaler_traverse_les_annees()
    T_os.test_decalage_au_moins_un_mois_pour_le_comptable()
    T_os.test_pearson_paires_egale_corrcoef_sur_paires_completes()
    T_os.test_rangs_gardent_les_trous()
    T_os.test_correspondances_vers_nos_colonnes()
    T_os.test_fin_ic_jamais_apres_decembre_y_moins_3()
    T_os.test_ic_entrainement_retient_le_signal_predictif()
    T_os.test_colonnes_des_lignes()
    msg_os = "OSAP : décalages, corrélations par paires, sélection de f-281 sur l'entraînement seul"
    if (OS.SORTIE / "audit.json").exists():
        au_os = json.loads((OS.SORTIE / "audit.json").read_text(encoding="utf-8"))
        tb_os = pd.read_csv(OS.SORTIE / "audit_signaux.csv")
        ret_os = tb_os["absent"] & tb_os["corr_mesuree"] & tb_os["date_ok"] & tb_os["couverture_ok"]
        assert sorted(tb_os.loc[ret_os, "signal"]) == au_os["retenus"]
        assert (tb_os.loc[ret_os, "couv_min_test"] >= OS.SEUIL_COUVERTURE).all()
        assert (tb_os.loc[ret_os, "fin_utilisable"] >= OS.FIN_EXIGEE).all()
        assert not (tb_os.loc[ret_os, "corr_max_abs"] > OS.SEUIL_CORR).any()
        assert not tb_os.loc[ret_os, "signal"].isin(list(OS.CORRESPONDANCES)).any()
        msg_os += f", audit retrouvé ({len(au_os['retenus'])} retenus, verdict {au_os['verdict']})"
    if (OS.SORTIE / "controles.json").exists():
        ct_os = json.loads((OS.SORTIE / "controles.json").read_text(encoding="utf-8"))
        assert ct_os["ok"] and all(v == 0.0 for v in ct_os["point_dans_le_temps_v1718_ecart_max"].values())
        msg_os += ", f-132 refaite et point dans le temps"
    if (OS.SORTIE / "choix.json").exists():
        ch_os = json.loads((OS.SORTIE / "choix.json").read_text(encoding="utf-8"))
        assert OS.choisir(pd.read_csv(OS.SORTIE / "regroupe.csv"))["ligne"] == ch_os["ligne"]
        msg_os += f", choix {ch_os['ligne']} retrouvé"
        if (OS.SORTIE / "test_horodatage.json").exists():
            h_os = json.loads((OS.SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
            assert ch_os["ecrit_le"] < h_os["debut_lecture"]
            assert h_os["ecart_relatif_VL_max_controle"] < 1e-9
            msg_os += f", committé avant {h_os['lecture']}"
    ok(msg_os)

# f-271, budgets de conviction : contrôle des rangs, information antérieure et choix préalable.
if __name__ == "__main__":
    import sys as sys_273
    sys_273.path.insert(0, str(C.KIT / "tests"))
    import test_f271_suite as T_273
    from . import f271_suite as S_273
    T_273.test_budgets_rangs_et_egalites()
    T_273.test_fenetre_ignore_avenir()
    import importlib.util as iu_273
    if iu_273.find_spec("skfolio") is not None:
        T_273.test_budget_uniforme_utilise_f271()
        ctl_273 = json.loads((S_273.CONV / "controles.json").read_text())
        assert ctl_273["uniforme_v1718"] == ctl_273["uniforme_v1920"] == 0.0
        assert all(ctl_273[f"point_dans_le_temps_{a}"][v]
                   for a in (2017, 2019) for v in S_273.VARIANTES)
        if (S_273.CONV / "choix.json").exists():
            choix_273 = json.loads((S_273.CONV / "choix.json").read_text())
            assert S_273.choisir_conviction(pd.read_csv(S_273.CONV / "regroupe.csv"))["ligne"] == choix_273["ligne"]
            if (S_273.CONV / "test_horodatage.json").exists():
                test_273 = json.loads((S_273.CONV / "test_horodatage.json").read_text())
                assert choix_273["ecrit_le"] < test_273["debut"]
                assert test_273["ecart_uniforme"] == 0.0
    ok("f-273/f-274 : budgets et point dans le temps, f-271 retrouvé avec budget uniforme")

# Réglages f-271 : règle figée, fenêtre point dans le temps et chemin d'origine.
if __name__ == "__main__":
    from . import f271_reglages as FR_271
    import sys as sys_fr271
    sys_fr271.path.insert(0, str(C.KIT / "tests"))
    import test_f271_reglages as T_fr271
    T_fr271.test_fenetre_504_point_dans_le_temps()
    T_fr271.test_reglages_et_choix()
    ctl_fr271 = FR_271.SORTIE / "controles.json"
    if ctl_fr271.exists():
        assert json.loads(ctl_fr271.read_text())["ok"]
    ch_fr271 = FR_271.SORTIE / "choix.json"
    if ch_fr271.exists():
        choix_fr271 = json.loads(ch_fr271.read_text())
        assert FR_271.choisir(pd.read_csv(FR_271.SORTIE / "2017-2020.csv"))["ligne"] == choix_fr271["ligne"]
    ok("réglages f-271 : fenêtre 504 point dans le temps, règle et contrôles")

# Pistes SSRN f-300 à f-302 : calendrier de la pénalité et décision sur la validation.
if __name__ == "__main__":
    import sys as sys_ssrn
    sys_ssrn.path.insert(0, str(C.KIT / "tests"))
    import test_ssrn_pistes as T_ssrn
    from . import ssrn_pistes as S_ssrn
    T_ssrn.test_penalite_uniforme_et_passe()
    T_ssrn.test_rho_sans_mois_futurs()
    T_ssrn.test_poids_capitalisation_sans_mois_futurs()
    choix_ssrn = S_ssrn.SORTIE / "choix.json"
    if choix_ssrn.exists():
        garde_ssrn = json.loads(choix_ssrn.read_text(encoding="utf-8"))
        calcule_ssrn = S_ssrn.choisir(pd.read_csv(S_ssrn.SORTIE / "regroupe.csv"))
        assert garde_ssrn == calcule_ssrn
    ok("f-300 à f-302 : pénalité point dans le temps, cas uniforme et choix retrouvés")

# Suite SSRN f-310 à f-312 : familles, dates, chemins désactivés et choix préalable.
if __name__ == "__main__":
    import sys as sys_ssrn_suite
    sys_ssrn_suite.path.insert(0, str(C.KIT / "tests"))
    import test_ssrn_suite as T_ssrn_suite
    from . import ssrn_suite as S_ssrn_suite
    T_ssrn_suite.test_familles_exhaustives()
    T_ssrn_suite.test_filtre_inactif_redonne_choix_f271()
    T_ssrn_suite.test_cible_precedente_nulle_redonne_cible_f271()
    T_ssrn_suite.test_decile_et_logit_ignorent_avenir()
    T_ssrn_suite.test_famille_unique_redonne_ridge()
    T_ssrn_suite.test_ridge_famille_ignore_cibles_futures()
    T_ssrn_suite.test_reussite_shorts_ligne_mois()
    choix_ssrn_suite = S_ssrn_suite.SORTIE / "choix.json"
    if choix_ssrn_suite.exists():
        garde_ssrn_suite = json.loads(choix_ssrn_suite.read_text(encoding="utf-8"))
        calcule_ssrn_suite = S_ssrn_suite.choisir(pd.read_csv(S_ssrn_suite.SORTIE / "regroupe.csv"))
        assert garde_ssrn_suite == calcule_ssrn_suite
    ok("f-310 à f-312 : point dans le temps, chemins désactivés, familles et choix")

# Tampons asymétriques f-320 à f-322 : sélection et décision gelée.
if __name__ == "__main__":
    import sys as sys_tampon
    sys_tampon.path.insert(0, str(C.KIT / "tests"))
    import test_tampon_asym as T_tampon
    from . import tampon_asym as TA
    T_tampon.test_origine_reproduit_le_tampon_courant()
    T_tampon.test_sorties_asymetriques_et_entree_selective()
    T_tampon.test_choix_independant_du_futur()
    T_tampon.test_regle_de_choix()
    ctl_tampon = TA.SORTIE / "controles.json"
    if ctl_tampon.exists():
        assert json.loads(ctl_tampon.read_text())["ok"]
    ch_tampon = TA.SORTIE / "choix.json"
    if ch_tampon.exists():
        garde = json.loads(ch_tampon.read_text())
        assert TA.choisir(pd.read_csv(TA.SORTIE / "2017-2020.csv"))["ligne"] == garde["ligne"]
    ok("f-320 à f-322 : sélection, point dans le temps et choix retrouvés")

# Couche de risque agentique de f-271-SB (28/10, kit.agent_risque, docs/agent-risque.md) : désactivée par défaut, la
# couche neutre redonne le gel au bit près, tests synthétiques, prompts gardés sans date ni identifiant, choix retrouvé.
if __name__ == "__main__":
    import importlib.util as iu_ar
    import sys as sys_ar
    import tempfile as tf_ar
    from pathlib import Path as Path_ar
    sys_ar.path.insert(0, str(C.KIT / "tests"))
    import test_agent_risque as T_ar
    from . import agent_risque as AR_v
    from . import pipeline_modeles as PM_ar
    for nom_ar in sorted(n for n in dir(T_ar) if n.startswith("test_")):
        if nom_ar == "test_agent_cache_et_degradation":
            with tf_ar.TemporaryDirectory() as d_ar:
                T_ar.test_agent_cache_et_degradation(Path_ar(d_ar))
        else:
            getattr(T_ar, nom_ar)()
    assert C.AGENT_RISQUE_F271 is None and PM_ar.params_f271().agent_risque is None
    msg_ar = "couche de risque : désactivée dans le gel, tests synthétiques et prompts du cache contrôlés"
    serie_ar = C.SORTIES / "rendu_f271" / "serie_v1718.csv"
    if iu_ar.find_spec("skfolio") is not None and serie_ar.exists():
        neutre_ar, _, _ = PM_ar.simuler("f-271", "v1718", agent_risque="neutre")
        assert np.array_equal(neutre_ar["jour"]["nav"].to_numpy(), pd.read_csv(serie_ar)["nav"].to_numpy())
        msg_ar += ", couche neutre = gel sur 2017-2018"
    choix_ar = AR_v.SORTIE / "choix_avant_test.json"
    if choix_ar.exists() and (AR_v.SORTIE / "resultats.csv").exists():
        garde_ar = json.loads(choix_ar.read_text(encoding="utf-8"))
        refait_ar = AR_v.choisir(pd.read_csv(AR_v.SORTIE / "resultats.csv"))
        assert garde_ar["choix"] == refait_ar["choix"], (garde_ar["choix"], refait_ar["choix"])
        msg_ar += f", choix avant test retrouvé ({garde_ar['book_final']})"
    ok(msg_ar)
