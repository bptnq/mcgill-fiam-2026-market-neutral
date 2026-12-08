"""Pénalité, poids et dates des variantes SSRN."""
import numpy as np

from kit import ssrn_pistes as S
from kit import variantes_ridge as VR


def test_penalite_uniforme_et_passe():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 4))
    y = rng.normal(size=100)
    mois = np.datetime64("2015-01", "M") + np.repeat(np.arange(10), 10).astype("timedelta64[M]")
    sommes = VR.Sommes(X, y, np.ones(len(y)), mois)
    tr = sommes.total(mois.min(), np.datetime64("2015-07", "M"))
    va = sommes.total(np.datetime64("2015-08", "M"), mois.max())
    ref = VR.ajuster(tr, va)
    mod = S.ajuster(tr, va, np.ones(4))
    assert ref["alpha"] == mod["alpha"]
    np.testing.assert_array_equal(ref["b"], mod["b"])


def test_rho_sans_mois_futurs():
    rng = np.random.default_rng(8)
    dates = np.datetime64("2015-01", "M") + np.repeat(np.arange(8), 10).astype("timedelta64[M]")
    cible = dates + np.timedelta64(1, "M")
    permno = np.tile(np.arange(10), 8)
    X = rng.normal(size=(80, 4))
    borne = np.datetime64("2015-06", "M")
    a = S.penalite_rho(X, permno, dates, cible, np.datetime64("2015-02", "M"), borne)
    Y = X.copy()
    Y[cible > borne] = rng.normal(size=Y[cible > borne].shape) * 100
    b = S.penalite_rho(Y, permno, dates, cible, np.datetime64("2015-02", "M"), borne)
    np.testing.assert_array_equal(a, b)


def test_poids_capitalisation_sans_mois_futurs():
    rng = np.random.default_rng(9)
    dates = np.datetime64("2015-01", "M") + np.repeat(np.arange(4), 5).astype("timedelta64[M]")
    me = rng.uniform(100, 10000, len(dates))
    connu = np.ones(len(dates), dtype=bool)
    a = VR.poids_cap(me.copy(), dates, connu)
    change = me.copy()
    change[dates > np.datetime64("2015-02", "M")] *= 1000
    b = VR.poids_cap(change, dates, connu)
    np.testing.assert_array_equal(a[dates <= np.datetime64("2015-02", "M")],
                                  b[dates <= np.datetime64("2015-02", "M")])
