"""Paquet de signaux et construction (règle du 24/10) : rangs, carte point-in-time, poids de conviction, choix."""
from dataclasses import replace

import numpy as np
import pandas as pd

from kit import config as C
from kit import paquet_signaux as PS
from kit import portefeuille as PF

N = 600


def ctx_synthetique(graine=0):
    g = np.random.default_rng(graine)
    me = g.uniform(600, 9e4, N)
    return {"signal": g.normal(size=N), "me_eom": me, "me_formation": me.copy(), "adv": np.full(N, 1e9),
            "beta_ex_ante": g.uniform(0.6, 1.4, N), "cote": np.ones(N, dtype=bool), "univers": np.ones(N, dtype=bool),
            "styles": g.uniform(-1, 1, size=(N, 4)), "vol": g.uniform(0.01, 0.05, N),
            "secteur": (np.arange(N) % 4 * 10 + 10).astype(np.int16)}


def test_rang_dense_comme_le_kit():
    r = PS.rang_dense(np.array([3.0, np.nan, 1.0, 3.0, 2.0]))
    # le trou prend la médiane (2,5), entre 2 et 3
    assert np.allclose(r, [1.0, 1 / 3, -1.0, 1.0, -1 / 3])
    assert np.allclose(PS.rang_dense(np.full(4, np.nan)), 0.0)
    assert np.allclose(PS.rang_dense(np.ones(3)), 0.0)


def test_rang_dans_le_secteur():
    x = np.array([1.0, 2.0, 3.0, 10.0, 20.0, np.nan])
    mois = np.zeros(6)
    sect = np.array([1, 1, 1, 2, 2, 2])
    r = PS.par_groupe(x, [mois, sect], PS.rang_dense)
    assert np.allclose(r, [-1, 0, 1, -1, 1, 0])


def test_carte_ne_lit_que_les_semaines_connues():
    vendredis = pd.date_range("2019-01-04", "2020-12-25", freq="7D")
    h = pd.DataFrame({"ticker": "AAA", "date": vendredis, "depense": 100.0})
    h.loc[h["date"] > "2020-01-01", "depense"] = 200.0
    # la dernière séance de janvier 2020 tombe un vendredi : la semaine du 31/01 n'est connue que le 03/02
    der = pd.Series({pd.Timestamp("2020-01-31"): pd.Timestamp("2020-01-31")})
    g = PS.croissance_carte(h, der)
    assert len(g) == 1
    assert g["derniere_semaine"].iloc[0] == pd.Timestamp("2020-01-24")
    assert g["connue"].iloc[0] <= pd.Timestamp("2020-01-31")
    assert np.isclose(g["croissance"].iloc[0], np.log(2.0))
    # une semaine manquante dans l'une des deux fenêtres : pas de valeur
    g2 = PS.croissance_carte(h[h["date"] != pd.Timestamp("2019-01-11")], der)
    assert g2.empty or g2["ticker"].ne("AAA").all()


def test_poids_conviction_positifs_et_croissants():
    s = np.array([3.0, 1.0, 0.01, -0.5, -2.0, 0.2])
    longs, shorts = np.array([0, 1, 2]), np.array([3, 4, 5])
    w = PS.poids_conviction(s, longs, shorts, {})
    assert (w[longs] > 0).all() and (w[shorts] > 0).all()
    assert w[0] > w[1] > w[2]
    assert np.isclose(w[2], PS.PLANCHER_CONVICTION * 1.0)      # médiane des longs = 1
    assert np.isclose(w[5], PS.PLANCHER_CONVICTION * 0.5)      # short de mauvais signe : plancher
    assert w[4] > w[3]


def test_crochet_absent_ne_change_rien_et_conviction_tient_le_mandat():
    ctx = ctx_synthetique()
    pp = replace(C.ParamsPortefeuille(), n_long=136, n_short=135, taille_risque=True, tampon=1.0)
    w0, _ = PF.cibles(ctx, np.zeros(N), 1e9, pp)
    w1, _ = PF.cibles({**ctx, "poids_depart": lambda s, l, sh, c: 1.0 / np.maximum(c["vol"], 1e-4)}, np.zeros(N), 1e9, pp)
    assert np.allclose(w0, w1)
    w2, info = PF.cibles({**ctx, "poids_depart": PS.poids_conviction}, np.zeros(N), 1e9, pp)
    assert info["n_long"] == 136 and info["n_short"] == 135
    assert ((w2 != 0) == (w0 != 0)).all()
    assert abs(np.abs(w2).sum() - pp.brut_cible) < 1e-6
    assert np.abs(w2).max() <= C.MANDAT.poids_max + 1e-9


def test_choix_marge_et_filtres():
    v = pd.DataFrame([
        {"ligne": "F03", "IR_net": -1.0, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 250, "note": ""},
        {"ligne": "f-003_paquet", "IR_net": -0.85, "beta_quotidien": 0.0, "beta_mensuel": -0.2, "rotation_9.3_%/an": 250, "note": ""},
        {"ligne": "f-004_brut200", "IR_net": -0.95, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 250, "note": ""},
        {"ligne": "f-005_conviction", "IR_net": -0.80, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 450, "note": ""},
    ])
    ch = PS.choisir(v)
    assert ch["meilleur_candidat"] == "f-004_brut200" and ch["ligne"] == "F03"     # gain 0,05 sous la marge
    v.loc[2, "IR_net"] = -0.89
    assert PS.choisir(v)["ligne"] == "f-004_brut200"
