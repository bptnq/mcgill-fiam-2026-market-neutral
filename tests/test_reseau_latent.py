"""Contrôles du calendrier et de l'absence de cible contemporaine dans V1."""
import numpy as np

from kit import reseau_latent as R


def test_fenetres_avant_annee_predite():
    mc = np.arange(np.datetime64("2015-02", "M"), np.datetime64("2021-01", "M"))
    y = np.ones(len(mc), dtype=np.float32)
    for annee in range(2017, 2021):
        tr, va = R.masques(mc, y, annee)
        assert mc[tr].max() == R.RM.calendrier(annee)[0]
        assert mc[va].min() == R.RM.calendrier(annee)[1]
        assert mc[va].max() == R.RM.calendrier(annee)[2]
        assert mc[va].max() < np.datetime64(f"{annee}-01", "M")


def test_facteur_previsionnel_ignore_cible_du_mois_et_du_futur():
    torch = R.torch_cpu()
    torch.manual_seed(2710)
    net = R.couches(torch, True)
    poids = torch.nn.Linear(147, 5, bias=False)
    mc = np.repeat(np.array(["2016-11", "2016-12", "2017-01", "2017-02"], dtype="datetime64[M]"), 20)
    X = np.random.default_rng(12).normal(size=(80, 147)).astype(np.float32)
    y = np.random.default_rng(13).normal(size=80).astype(np.float32)
    mod = {"variante": "V1", "net": net.state_dict(), "poids": poids.state_dict(),
           "mu": np.zeros(147), "sd": np.ones(147), "ym": 0.0}
    ix = np.flatnonzero(mc == np.datetime64("2017-01", "M"))
    avant = R.predire_mod(mod, X, mc, y, ix)
    y[mc >= np.datetime64("2017-01", "M")] = 1e6
    apres = R.predire_mod(mod, X, mc, y, ix)
    np.testing.assert_array_equal(avant, apres)
