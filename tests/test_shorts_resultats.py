"""Shorts autour des publications et renouvellement des noms (règle du 24/10), sans données officielles."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import portefeuille as PF
from kit import shorts_resultats as SR

DATES = pd.bdate_range("2018-01-01", "2019-12-31")
J_DE = {1: 0, 2: 1, 3: 2}


def depots(lignes):
    """Table de publications (permno, date de dépôt) dans le format de depots_connus."""
    return SR.depots_connus(pd.DataFrame(lignes, columns=["permno", "date_depot"]).assign(
        date_depot=lambda d: pd.to_datetime(d["date_depot"])))


def seance(jour):
    return int(DATES.get_loc(pd.Timestamp(jour)))


def test_date_prevue_un_an_plus_tard():
    """Dépôt du 2018-02-05 : prévu le lundi 2019-02-04, une séance après la formation du vendredi 2019-02-01."""
    d = depots([(1, "2018-02-05"), (1, "2018-05-07"), (1, "2018-08-06"), (1, "2018-11-05")])
    out = SR.seances_avant_publication(d, DATES, seance("2019-02-01"), J_DE, 3)
    assert out[0] == 1
    assert np.isnan(out[1]) and np.isnan(out[2])            # sans publication connue : pas de date prévue


def test_aucune_information_du_futur():
    """Un dépôt du jour de la formation ou d'après ne change rien : il n'est pas encore exploitable."""
    base = [(1, "2018-02-05"), (1, "2018-05-07"), (1, "2018-08-06"), (1, "2018-11-05")]
    f = seance("2019-02-01")
    avant = SR.seances_avant_publication(depots(base), DATES, f, J_DE, 3)
    futur = base + [(1, "2019-02-01"), (1, "2019-02-04"), (2, "2019-02-05"), (2, "2019-03-01")]
    apres = SR.seances_avant_publication(depots(futur), DATES, f, J_DE, 3)
    np.testing.assert_array_equal(avant, apres)


def test_date_prevue_deja_passee():
    """Une publication connue 4 jours avant la formation consomme la date prévue du 2019-02-04 : on passe à mai."""
    d = depots([(1, "2018-02-05"), (1, "2018-05-07"), (1, "2018-08-06"), (1, "2018-11-05"), (1, "2019-01-28")])
    f = seance("2019-02-01")
    out = SR.seances_avant_publication(d, DATES, f, J_DE, 3)
    assert out[0] == seance("2019-05-06") - f


def test_date_prevue_tombant_avant_la_seance_de_formation():
    """Une date prévue un jour sans séance juste avant la formation tombe sur la séance de formation : 0."""
    d = depots([(2, "2018-01-06")])                          # samedi ; + 364 jours = samedi 2019-01-05
    f = seance("2019-01-07")
    assert SR.seances_avant_publication(d, DATES, f, J_DE, 3)[1] == 0


def contexte(n=600, graine=0):
    """Univers synthétique : gros volumes, capitalisations au-dessus du plancher, aucune date prévue."""
    g = np.random.default_rng(graine)
    return {
        "signal": g.normal(size=n),
        "me_eom": np.full(n, 5e3), "me_formation": np.full(n, 5e3), "adv": np.full(n, 1e9),
        "beta_ex_ante": g.uniform(0.5, 1.5, n), "cote": np.ones(n, dtype=bool), "univers": np.ones(n, dtype=bool),
        "styles": g.normal(size=(n, 4)), "vol": g.uniform(0.01, 0.05, n), "secteur": np.zeros(n, dtype=np.int16),
        "seances_avant_publication": np.full(n, np.nan), "mois_formation": 1,
    }


PP = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0, n_long=100, n_short=100)


def test_shorts_proches_de_leur_publication_remplaces():
    ctx = contexte()
    w0, _ = PF.cibles(ctx, np.zeros(600), 1e9, PP)
    faibles = np.argsort(ctx["signal"])[:10]
    ctx["seances_avant_publication"][faibles] = 3
    ctx["seances_avant_publication"][np.argsort(ctx["signal"])[10:20]] = 6     # hors de k = 5 : non touchés
    w, info = PF.cibles(ctx, np.zeros(600), 1e9, replace(PP, resultats_k=5))
    assert (w[faibles] == 0).all() and info["n_short"] == 100
    assert (w[np.argsort(ctx["signal"])[10:20]] < 0).all()
    np.testing.assert_array_equal(w > 0, w0 > 0)            # la jambe longue ne bouge pas
    assert set(np.flatnonzero(w < 0)) - set(np.flatnonzero(w0 < 0)) == set(np.argsort(ctx["signal"])[100:110])


def test_un_short_tenu_sort_avant_sa_publication():
    ctx = contexte()
    w0, _ = PF.cibles(ctx, np.zeros(600), 1e9, replace(PP, tampon=3.0))
    tenu = np.flatnonzero(w0 < 0)[0]
    ctx["seances_avant_publication"][tenu] = 0
    w, _ = PF.cibles(ctx, w0, 1e9, replace(PP, tampon=3.0, resultats_k=5))
    assert w[tenu] == 0 and (w < 0).sum() == 100


def test_regle_sur_les_deux_jambes():
    ctx = contexte()
    forts = np.argsort(-ctx["signal"])[:5]
    ctx["seances_avant_publication"][forts] = 2
    w_s, _ = PF.cibles(ctx, np.zeros(600), 1e9, replace(PP, resultats_k=5))
    w_d, _ = PF.cibles(ctx, np.zeros(600), 1e9, replace(PP, resultats_k=5, resultats_jambes="deux"))
    assert (w_s[forts] > 0).all() and (w_d[forts] == 0).all() and (w_d > 0).sum() == 100


def test_sans_annotation_la_regle_refuse_de_tourner():
    ctx = contexte()
    del ctx["seances_avant_publication"]
    with pytest.raises(ValueError):
        PF.cibles(ctx, np.zeros(600), 1e9, replace(PP, resultats_k=5))
    PF.cibles(ctx, np.zeros(600), 1e9, PP)                  # sans la règle, la clé n'est pas demandée


def test_noms_figes_hors_mois_de_renouvellement():
    ctx = contexte()
    pp = replace(PP, renouvellement=3)
    w0, _ = PF.cibles(ctx, np.zeros(600), 1e9, pp)          # rien de tenu : la première formation choisit
    assert (w0 > 0).sum() == 100
    ctx2 = contexte(graine=1)                                # nouveau signal : un renouvellement changerait les noms
    ctx2["mois_formation"] = 2
    w_fige, _ = PF.cibles(ctx2, w0, 1e9, pp)
    np.testing.assert_array_equal(np.sign(w_fige), np.sign(w0))
    ctx2["me_formation"][np.flatnonzero(w0 < 0)[:3]] = 100.0  # trois shorts passent sous 500 M$ : ils sortent
    w_fige, _ = PF.cibles(ctx2, w0, 1e9, pp)
    assert (w_fige < 0).sum() == 97 and abs((w_fige[w_fige < 0]).sum()) == pytest.approx(pp.brut_cible / 2)
    ctx2["mois_formation"] = 4                               # avril : renouvellement (janvier + 3)
    w_neuf, _ = PF.cibles(ctx2, w0, 1e9, pp)
    assert not np.array_equal(np.sign(w_neuf), np.sign(w0))


def test_espacer_garde_la_premiere_formation_et_la_phase():
    dates = pd.bdate_range("2019-01-01", "2019-12-31")
    premieres = [int(np.flatnonzero(dates.month == m)[0]) for m in range(1, 13)]
    prep = {"dates": dates, "formations": {f: {} for f in premieres}}
    mois = lambda p: [dates[f].month for f in sorted(p["formations"])]
    assert mois(SR.espacer(prep, 3)) == [1, 4, 7, 10]
    assert mois(SR.espacer(prep, 3, phase=2)) == [1, 2, 5, 8, 11]
    assert mois(SR.espacer(prep, 2)) == [1, 3, 5, 7, 9, 11]


def test_choix_selon_la_regle():
    base = {"beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 380.0}
    v = pd.DataFrame([
        {"variante": "retenue", "IR_net": -1.30, **base},
        {"variante": "k5_shorts", "IR_net": -1.25, **base},                              # bat de 0,05 seulement
        {"variante": "k10_shorts", "IR_net": -1.00, **base, "beta_mensuel": -0.15},      # bêta hors bornes
        {"variante": "noms_2_mois", "IR_net": -0.90, **base, "rotation_9.3_%/an": 410.0},  # rotation trop haute
        {"variante": "k5_deux_jambes", "IR_net": 0.50, **base},                          # contrôle : ne compte pas
        {"variante": "tous_les_3_mois", "IR_net": 0.50, **base},                         # hors mandat : ne compte pas
    ])
    c = SR.choisir(v)
    assert c["variante"] == "retenue" and c["meilleur_candidat"] == "k5_shorts"
    assert c["candidats"]["noms_3_mois"]["passe"] is False
    v.loc[v["variante"] == "k5_shorts", "IR_net"] = -1.20
    assert SR.choisir(v)["variante"] == "k5_shorts"                                     # 0,10 de mieux : remplace
