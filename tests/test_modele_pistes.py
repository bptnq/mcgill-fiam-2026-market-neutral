"""Tâche 3 ter : étiquette résiduelle, construction à deux signaux, règles de tampon et de choix, sans données officielles."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import backtest as B
from kit import config as C
from kit import modele_pistes as MP
from kit import portefeuille as PF


def contexte(n=1500, graine=0):
    """Univers synthétique : gros volumes, capitalisations au-dessus du plancher sauf un dixième."""
    g = np.random.default_rng(graine)
    me = np.full(n, 5e3)
    me[: n // 10] = 300.0
    return {
        "signal": g.normal(size=n), "me_eom": me.copy(), "me_formation": me.copy(), "adv": np.full(n, 1e9),
        "beta_ex_ante": g.uniform(0.5, 1.5, n), "cote": np.ones(n, dtype=bool), "univers": np.ones(n, dtype=bool),
        "styles": g.normal(size=(n, 4)), "vol": g.uniform(0.01, 0.05, n),
        "secteur": g.choice([10, 20, 30], n).astype(np.int16),
    }


def test_residu_orthogonal_aux_expositions():
    """Le résidu d'un mois est orthogonal à la constante, au bêta et aux styles ; un manquant reste manquant."""
    g = np.random.default_rng(1)
    n = 800
    X = np.column_stack([np.ones(n), g.uniform(0.5, 1.5, n), g.normal(size=(n, 4))])
    y = X @ g.normal(size=6) * 0.01 + g.normal(scale=0.1, size=n)
    y[:7] = np.nan
    r = MP.residu_mensuel(y, X)
    assert np.isnan(r[:7]).all() and not np.isnan(r[7:]).any()
    assert np.abs(X[7:].T @ r[7:]).max() < 1e-9


def test_ecretage_aux_centiles_du_mois():
    """Les rendements extrêmes sont ramenés aux centiles 1 et 99 du mois, le reste ne bouge pas."""
    y = np.concatenate([np.linspace(-0.1, 0.1, 998), [50.0, np.nan]])
    yc = MP.ecreter_mois(y)
    haut = np.percentile(y[~np.isnan(y)], 99)
    assert yc[998] == pytest.approx(haut) and np.isnan(yc[999])
    assert np.allclose(yc[100:900], y[100:900])


def test_beta_de_fin_de_mois_ne_lit_pas_le_futur():
    """Changer les séances après la fin du mois ne change pas le bêta ; un jour aberrant est écrêté."""
    g = np.random.default_rng(2)
    dates = pd.bdate_range("2019-01-01", "2020-06-30")
    m = g.normal(scale=0.01, size=len(dates))
    R = (1.2 * m[:, None] + g.normal(scale=0.01, size=(len(dates), 3))).astype(np.float32)
    eom = pd.Timestamp("2020-03-31")
    b1 = MP.beta_fin_de_mois(R, m, dates, eom)
    R2 = R.copy()
    R2[dates > eom] = 5.0
    assert np.allclose(b1, MP.beta_fin_de_mois(R2, m, dates, eom))
    R3 = R.copy()
    R3[dates == pd.Timestamp("2020-03-02"), 0] = 1500.0
    b3 = MP.beta_fin_de_mois(np.clip(R3, -MP.ECRETAGE_QUOTIDIEN, MP.ECRETAGE_QUOTIDIEN), m, dates, eom)
    assert abs(b3[0] - b1[0]) < 2.0


def test_expositions_d_un_mois():
    """Six colonnes sans secteur (constante, bêta, 4 styles) ; avec secteur, une indicatrice par secteur à la place."""
    g = np.random.default_rng(3)
    n = 300
    pg = pd.DataFrame({"permno": np.arange(n), "me": g.uniform(100, 1e5, n), "be_me": g.normal(size=n),
                       "ret_12_1": g.normal(size=n), "ivol_capm_252d": g.uniform(0.1, 0.5, n),
                       "gics": g.choice(["10101010", "20101010", "45101010", None], n),
                       "ret_exc_lead1m": g.normal(size=n)})
    X, Xs = MP.expositions_mois(pg, np.full(n, np.nan))
    assert X.shape == (n, 6) and (X[:, 1] == 1.0).all()           # bêta inconnu : 1
    assert Xs.shape == (n, 5 + 4) and np.allclose(Xs[:, 5:].sum(axis=1), 1.0)


@pytest.mark.parametrize("neutralite", ["dollar", "beta", "facteurs"])
def test_deux_signaux_identiques_redonnent_le_kit(neutralite):
    """Avec un signal court égal au signal, la construction à deux signaux est celle de portefeuille.cibles."""
    ctx = contexte()
    pp = replace(C.ParamsPortefeuille(), neutralite=neutralite, tampon=2.5)
    w0 = np.zeros(len(ctx["signal"]))
    w0[np.argsort(ctx["signal"])[-120:]] = 0.006
    w0[np.argsort(ctx["signal"])[200:330]] = -0.006
    w_kit, info_kit = PF.cibles(ctx, w0, 1e9, pp)
    w, info = MP.cibles_deux_signaux({**ctx, "signal_court": ctx["signal"].copy()}, w0, 1e9, pp)
    assert np.array_equal(w != 0, w_kit != 0)
    assert np.allclose(w, w_kit, atol=1e-12)
    assert {k: info[k] for k in info_kit} == info_kit


def test_les_shorts_suivent_le_signal_court():
    """Les longs viennent du signal long, les shorts des plus faibles du signal court, plancher de 500 M$ tenu."""
    ctx = contexte()
    g = np.random.default_rng(4)
    ctx["signal_court"] = g.normal(size=len(ctx["signal"]))
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0)
    w, info = MP.cibles_deux_signaux(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    longs, shorts = np.flatnonzero(w > 0), np.flatnonzero(w < 0)
    assert set(longs) == set(np.argsort(-ctx["signal"])[:pp.n_long])
    vendable = (ctx["me_formation"] >= 500) & ~np.isin(np.arange(len(w)), longs)
    attendus = np.flatnonzero(vendable)[np.argsort(ctx["signal_court"][vendable])[:pp.n_short]]
    assert set(shorts) == set(attendus)
    assert (ctx["me_formation"][shorts] >= 500).all()
    assert np.abs(w).sum() == pytest.approx(pp.brut_cible)


def test_sans_signal_court_la_construction_est_celle_du_kit():
    """Hors piste 2, la fonction rend exactement portefeuille.cibles."""
    ctx = contexte()
    pp = replace(C.ParamsPortefeuille(), neutralite="facteurs", tampon=1.0)
    w_kit, _ = PF.cibles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    w, _ = MP.cibles_deux_signaux(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    assert np.array_equal(w, w_kit)


def test_regle_du_tampon():
    """Le plus étroit sous 400 % par an ; 4 quand aucun ne passe ; une ligne refusée ne compte pas."""
    lignes = pd.DataFrame({"tampon": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
                           "rotation_9.3_%/an": [900, 600, np.nan, 390, 350, 300]})
    assert MP.tampon_par_regle(lignes) == 2.5
    lignes["rotation_9.3_%/an"] = [900, 800, 700, 600, 500, 450]
    assert MP.tampon_par_regle(lignes) == 4.0


def test_regle_de_choix():
    """Bêtas dans ±0,10 aux deux fréquences, puis le meilleur IR net ; sinon l'actuelle."""
    v = pd.DataFrame({"candidat": ["actuelle", "a", "b", "c"], "IR_net": [-1.5, -0.2, -0.9, 0.4],
                      "beta_quotidien": [0.02, 0.05, -0.09, 0.03], "beta_mensuel": [-0.01, 0.11, 0.08, -0.2]})
    assert MP.choisir(v) == "b"
    v["beta_mensuel"] = 0.5
    assert MP.choisir(v) == "actuelle"


def test_le_test_refuse_sans_choix(tmp_path, monkeypatch):
    """Sans choix.json, aucune simulation de test ne part ; le choix ne se refait pas après le test."""
    monkeypatch.setattr(MP, "SORTIE", tmp_path)
    with pytest.raises(RuntimeError, match="choix.json"):
        MP.lancer_test()
    (tmp_path / "test.json").write_text(json.dumps({"lu_le": "2026-10-24T00:00:00"}))
    with pytest.raises(RuntimeError, match="déjà été lu"):
        MP.ecrire_choix()


def test_une_ligne_refusee_reste_alignee(tmp_path):
    """Une simulation refusée a moins de colonnes : chaque valeur reste sous son nom, avant comme après."""
    f = tmp_path / "g.csv"
    MP.ajouter_ligne(f, {"candidat": "a", "tampon": 1.0, "note": "refusé"})
    MP.ajouter_ligne(f, {"candidat": "b", "tampon": 2.0, "IR_net": -0.5, "rotation_9.3_%/an": 380.0, "note": ""})
    MP.ajouter_ligne(f, {"candidat": "c", "tampon": 3.0, "note": "refusé", "IC_brut_tout": 0.04})
    d = pd.read_csv(f)
    assert d["note"].tolist()[0] == "refusé" and d["note"].tolist()[2] == "refusé"
    assert np.isnan(d.loc[0, "IR_net"]) and d.loc[1, "IR_net"] == -0.5 and np.isnan(d.loc[2, "IR_net"])
    assert d.loc[2, "IC_brut_tout"] == 0.04 and MP.tampon_par_regle(d) == 2.0


def test_ic_mensuel():
    """Un signal égal à la cible donne un IC de 1 chaque mois ; son opposé, -1."""
    eom = np.repeat(pd.to_datetime(["2020-01-31", "2020-02-29"]), 50)
    y = np.random.default_rng(5).normal(size=100)
    assert np.allclose(MP.ic_mensuel(eom, y, y), 1.0)
    assert np.allclose(MP.ic_mensuel(eom, -y, y), -1.0)


def test_beta_du_moteur_inchange():
    """beta_fin_de_mois réutilise le bêta du moteur : même valeur que backtest.betas_ex_ante à la même séance."""
    g = np.random.default_rng(6)
    dates = pd.bdate_range("2019-01-01", "2019-12-31")
    m = g.normal(scale=0.01, size=len(dates))
    R = g.normal(scale=0.02, size=(len(dates), 4)).astype(np.float32)
    fin = int(np.searchsorted(dates, pd.Timestamp("2019-11-30"), side="right")) - 1
    assert np.allclose(MP.beta_fin_de_mois(R, m, dates, "2019-11-30"), B.betas_ex_ante(R, m, fin), equal_nan=True)
