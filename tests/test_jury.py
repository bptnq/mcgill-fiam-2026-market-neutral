"""Dossier du jury (kit.jury) : les relevés ne changent rien au calcul, les décompositions retombent sur le total.

(a) La régression sur facteurs retrouve des expositions connues, et part propre + part factorielle = rendement moyen.
(b) Le relevé de capacité compte les lignes au plafond de 0,25 jour de volume et les titres retirés par le filtre.
(c) Le relevé des ordres rend le même coût que couts.cout_ordres et garde montant et ADV de chaque ordre.
(d) Les positions Arcana tiennent dans un fichier sous la limite, et sont coupées par année au-delà.
(e) Rendement cumulé d'un épisode et pire baisse sur une série connue.
(f) Second modèle (f-172) : F04 garde ses dossiers et sa lecture, le relevé de capacité lit le signal mêlé de f-172,
    les libellés « F04 » ne sont renommés que pour f-172, et les nombres du côte à côte sont à la française.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from kit import config as C
from kit import couts as CO
from kit import jury as J
from kit import portefeuille as PF


def test_regression_parts_et_expositions():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2021-01-04", periods=800)
    X = pd.DataFrame(rng.normal(0, 0.01, (800, 3)), index=idx, columns=["Market", "Quality", "Growth"])
    y = pd.Series(0.0002 + 0.1 * X["Market"] + 1.2 * X["Quality"] - 0.8 * X["Growth"]
                  + rng.normal(0, 0.002, 800), index=idx)
    r = J.regresser(y, X)
    assert abs(r["expositions"]["Quality"] - 1.2) < 0.05 and abs(r["expositions"]["Growth"] + 0.8) < 0.05
    assert abs(r["part_propre_%/an"] + r["part_facteurs_%/an"] - r["rendement_%/an"]) < 1e-9
    assert abs(sum(r["contributions_%/an"].values()) - r["part_facteurs_%/an"]) < 1e-9
    assert r["jours"] == 800 and 0.9 < r["R2"] <= 1


def test_capacite_formation(monkeypatch):
    n = 10
    monkeypatch.setattr(PF, "neutraliser_signal", lambda s, ctx, styles=True, secteur=False: s)
    pp = replace(C.ParamsPortefeuille(), n_long=2, n_short=2, brut_cible=1.0, max_jours_adv=0.25)
    adv = np.array([1e9, 1e9, 4e6, 1e9, 1e9, 1e9, 1e9, 1e9, 1e8, 0.0])
    ctx = {"signal": np.arange(n, dtype=float), "cote": np.ones(n, dtype=bool), "adv": adv,
           "me_formation": np.full(n, 1e4), "me_eom": np.full(n, 1e4), "seance": 5,
           "date": pd.Timestamp("2021-01-04")}
    nav = 1e8
    cible = np.zeros(n)
    cible[2] = 0.01               # 1 M$ pour 4 M$ par jour : 0,25 jour, plafond à 1 % sous les 5 % du mandat
    cible[3] = 0.02               # 2 M$ pour 1 Md$ par jour : loin du plafond
    cible[8] = -0.02
    d = J.capacite_formation(ctx, cible, nav, pp)
    assert d["au_plafond_long"] == 1 and d["au_plafond_short"] == 0
    # ligne à poids égal = 1 x 1e8 / 2 / 2 = 25 M$ : il faut un ADV d'au moins 100 M$ ; le titre 2 et le 9 sortent
    assert d["univers_long"] == 9 and d["eligibles_long"] == 8
    assert np.allclose(np.sort(d["jours_adv_long"]), [0.002, 0.25])
    assert np.allclose(d["jours_adv_short"], [0.02]) and np.allclose(d["adv_short"], [1e8])


def test_releve_des_ordres_sans_effet():
    pc = C.ParamsCouts()
    montant = np.array([0.0, 1e6, 5e5, 0.0])
    adv = np.array([1e8, 2e7, 0.0, 1e9])
    vol = np.full(4, 0.02)
    grp = np.array([1, 2, 3, 1], dtype=np.int8)
    attendu = CO.cout_ordres(montant, adv, vol, grp, pc)
    with J.ordres_releves() as rel:
        obtenu = CO.cout_ordres(montant, adv, vol, grp, pc)
    assert np.array_equal(np.asarray(obtenu), np.asarray(attendu))
    iz, mt, a = rel[0]
    assert list(iz) == [1, 2] and np.allclose(mt, [1e6, 5e5]) and np.allclose(a, [2e7, 0.0])
    rb = pd.DataFrame({"date": [pd.Timestamp("2021-01-05")], "motif": ["programme"]})
    od = J.mesures_ordres(rel, rb)
    assert np.isclose(od["jours_adv"].iloc[0], 0.05) and np.isinf(od["jours_adv"].iloc[1])


def test_positions_coupees_par_annee(tmp_path, monkeypatch):
    pos = pd.DataFrame({"Date": ["2021-01-04"] * 50 + ["2022-01-04"] * 50, "Ticker": "AAA", "Name": "A",
                        "Weight": 0.01, "Market Value (USD)": 1e7})
    assert J.ecrire_positions(pos, tmp_path, "pos") == ["pos.csv"]
    monkeypatch.setattr(J, "TAILLE_MAX_CSV", 500)
    noms = J.ecrire_positions(pos, tmp_path, "pos")
    assert noms == ["pos_2021.csv", "pos_2022.csv"] and not (tmp_path / "pos.csv").exists()
    assert sum(len(pd.read_csv(tmp_path / f)) for f in noms) == 100


def test_episode_et_baisse_max():
    idx = pd.bdate_range("2022-01-03", periods=6)
    r = pd.Series([0.01, -0.02, -0.03, 0.01, 0.05, 0.0], index=idx)
    assert np.isclose(J.rendement_cumule(r.iloc[1:3]), 0.98 * 0.97 - 1)
    b = J.baisse_max(pd.DataFrame({"r_net": r}))
    assert np.isclose(b["baisse_max_%"], 100 * (0.98 * 0.97 - 1))
    assert b["sommet"] == idx[0].date() and b["creux"] == idx[2].date() and b["retour"] == idx[4].date()


def test_modele_f04_inchange_et_f172_a_part():
    assert J.F04.sortie == J.SORTIE == C.SORTIES / "jury" and J.F04.cache == J.CACHE == C.CACHE / "jury"
    assert J.F04.lecture == J.LECTURE == "T56" and J.F04.nom == J.NOM and J.F04.ligne_arcana is None
    assert J.F172.sortie == C.SORTIES / "jury_f172" and J.F172.cache == C.CACHE / "jury_f172"
    assert J.F172.ligne_arcana == "f-172_arcana_moitie" and J.F172.lecture != J.F04.lecture
    for f in (J.simuler, J.reprise, J.lancer, J.preparer_simulation, J.refaire_decomposition):
        assert f.__defaults__[-1] is J.F04            # sans argument, tout reste F04
    prep = {"formations": {}}
    assert J.preparer_simulation("test", prep) is prep


def test_capacite_lit_le_signal_mele_de_f172(monkeypatch):
    n = 6
    def neutre(s, ctx, styles=True, secteur=False):
        out = s.astype(float).copy()
        out[ctx["styles"][:, -1] > 0] = np.nan       # la dernière colonne marque les titres sans résidu
        return out
    monkeypatch.setattr(PF, "neutraliser_signal", neutre)
    pp = replace(C.ParamsPortefeuille(), n_long=1, n_short=1, brut_cible=1.0, max_jours_adv=0.25)
    ctx = {"signal": np.arange(n, dtype=float), "cote": np.ones(n, dtype=bool), "adv": np.full(n, 1e9),
           "me_formation": np.full(n, 1e4), "me_eom": np.full(n, 1e4), "seance": 1, "date": pd.Timestamp("2021-01-04"),
           "styles_f04": np.array([[0.0], [1.0], [0.0], [0.0], [0.0], [0.0]]),
           "styles": np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])}
    d = J.capacite_formation(ctx, np.zeros(n), 1e8, pp)
    assert d["univers_long"] == 4                    # titre 1 sans résidu F04, titre 2 sans résidu élargi
    del ctx["styles_f04"]
    assert J.capacite_formation(ctx, np.zeros(n), 1e8, pp)["univers_long"] == 5


def test_etiqueter_et_nombres_a_la_francaise():
    t = pd.DataFrame({"F04_net_%": [1.0], "hypothese": ["impact 0,5 (F04)"]})
    assert J.etiqueter(t, J.F04) is t
    u = J.etiqueter(t, J.F172)
    assert list(u.columns) == ["f172_net_%", "hypothese"] and u.loc[0, "hypothese"] == "impact 0,5 (f172)"
    assert J.fr(1234.567, 1) == "1 234,6" and J.fr(-0.214, 2, True) == "-0,21" and J.fr(0.5, 1, True, " %") == "+0,5 %"
    assert J.fr(float("nan")) == "" and J.fr("x") == "" and J.fr(-0.0004, 2) == "0,00"
    assert J.nombres("25.7 / 309 (x12) ; 331 incl. drift trades") == [25.7, 309.0, 12.0, 331.0]
    assert J.nombres("9,514") == [9514.0]
