"""Contrôles point dans le temps et chemins désactivés de la suite SSRN."""
import numpy as np
import pandas as pd

from kit import donnees as D
from kit import portefeuille as PF
from kit import ridge_moyenne as RM
from kit import ssrn_suite as S
from kit import variantes_ridge as VR


def test_familles_exhaustives():
    noms = D.liste_caracs()
    groupes = S.familles(noms)
    indices = np.concatenate(list(groupes.values()))
    assert len(indices) == 147
    np.testing.assert_array_equal(np.sort(indices), np.arange(147))
    assert all(len(v) for v in groupes.values())


def test_filtre_inactif_redonne_choix_f271():
    rng = np.random.default_rng(31)
    n = 600
    s = rng.normal(size=n)
    elig_long = np.ones(n, dtype=bool)
    elig_short = np.ones(n, dtype=bool)
    tenu = np.zeros(n)
    pp = type("P", (), {"n_long": 136, "n_short": 135, "tampon": 5.0})()
    longs = PF.choisir_jambe(s, elig_long, tenu > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts = PF.choisir_jambe(s, elig_short, tenu < 0, pp.n_short, pp.tampon, -1)
    assert len(longs) == 136 and len(shorts) == 135
    # Sans crochet choix_jambes, portefeuille.cibles suit exactement ces deux appels.
    np.testing.assert_array_equal(longs, PF.choisir_jambe(s, elig_long, tenu > 0, pp.n_long, pp.tampon, +1))
    np.testing.assert_array_equal(shorts, PF.choisir_jambe(s, elig_short, tenu < 0, pp.n_short, pp.tampon, -1))


def test_cible_precedente_nulle_redonne_cible_f271():
    x = np.array([0.3, 0.2, -0.3, -0.2])
    y = np.array([0.1, 0.4, -0.1, -0.4])
    np.testing.assert_array_equal(S.cible_visee(x, y, {}, 1.0, None, 0.0), x)


def test_decile_et_logit_ignorent_avenir():
    rng = np.random.default_rng(32)
    mois = pd.period_range("2015-01", "2018-12", freq="M")
    eom = np.repeat(mois.to_timestamp(how="end").normalize(), 40)
    mc = np.asarray(eom, dtype="datetime64[M]") + np.timedelta64(1, "M")
    x = rng.normal(size=(len(eom), 5))
    y = rng.normal(size=len(eom)) + 0.1 * x[:, 0]
    cles = pd.DataFrame({"eom": eom, "ret_exc_lead1m": y})
    z = S.cible_decile(cles, VR.m("2016-12"))
    premier = S.entrainer_logit(x, z, mc, 2017)
    p = S.predire_logit(x, np.arange(40), [premier])
    x2, y2 = x.copy(), y.copy()
    x2[mc > VR.m("2016-12")] += 100
    y2[mc > VR.m("2016-12")] += 100
    cles2 = cles.copy()
    cles2["ret_exc_lead1m"] = y2
    z2 = S.cible_decile(cles2, VR.m("2016-12"))
    second = S.entrainer_logit(x2, z2, mc, 2017)
    np.testing.assert_array_equal(z, z2)
    np.testing.assert_allclose(p, S.predire_logit(x2, np.arange(40), [second]), atol=0, rtol=0)
    assert premier["fin_validation"] < VR.m("2017-01")


def test_famille_unique_redonne_ridge():
    rng = np.random.default_rng(33)
    mc = np.repeat(np.arange(VR.m("2015-02"), VR.m("2017-01"), dtype="datetime64[M]"), 35)
    x = rng.normal(size=(len(mc), 7))
    y = rng.normal(size=len(mc))
    sommes = VR.Sommes(x, y, np.ones(len(y)), mc)
    original = RM.apprendre(sommes, 2017)
    unique = RM.apprendre(VR.Sommes(x[:, np.arange(7)], y, np.ones(len(y)), mc), 2017)
    idx = np.arange(20)
    np.testing.assert_array_equal(RM.moyenne_previsions(x, idx, [original]),
                                  RM.moyenne_previsions(x[:, np.arange(7)], idx, [unique]))
    assert RM.calendrier(2017)[2] < VR.m("2017-01")


def test_ridge_famille_ignore_cibles_futures():
    rng = np.random.default_rng(34)
    mc = np.repeat(np.arange(VR.m("2015-02"), VR.m("2018-01"), dtype="datetime64[M]"), 30)
    x = rng.normal(size=(len(mc), 4))
    y = rng.normal(size=len(mc))
    fin = RM.calendrier(2017)[2]
    a = VR.Sommes(x, y, np.ones(len(y)), mc)
    x2, y2 = x.copy(), y.copy()
    x2[mc > fin] += 100
    y2[mc > fin] += 100
    b = VR.Sommes(x2, y2, np.ones(len(y2)), mc)
    ma, mb = RM.apprendre(a, 2017), RM.apprendre(b, 2017)
    np.testing.assert_array_equal(ma["b"], mb["b"])
    assert ma["alpha"] == mb["alpha"]


def test_reussite_shorts_ligne_mois():
    dates = pd.DatetimeIndex(["2019-01-02", "2019-01-03", "2019-02-01"])
    s = {"dates": dates, "lignes": [(0, np.array([1, 2]), np.array([-0.1, -0.1]), np.array([-0.1, 0.1])),
                                      (1, np.array([1]), np.array([-0.1]), np.array([-0.1])),
                                      (2, np.array([1]), np.array([-0.1]), np.array([0.1]))]}
    r = S.reussite_shorts(s)
    assert r["lignes_mois"] == 3
    assert r["taux_reussite"] == 1 / 3
    assert r["gain_sur_perte"] == 2.0
