"""Bande sans échange sur les poids et sa correction (règle du 24/10), sans données officielles."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import bande_poids as BP
from kit import config as C
from kit import controles as K
from kit import portefeuille as PF

N = 600


def contexte(graine=0, signal=None, bruit=0.0):
    """Univers synthétique : gros volumes, capitalisations au-dessus du plancher, styles et bêtas tirés au hasard."""
    g = np.random.default_rng(graine)
    return {
        "signal": g.normal(size=N) if signal is None else signal + bruit * g.normal(size=N),
        "me_eom": np.full(N, 5e3), "me_formation": np.full(N, 5e3), "adv": np.full(N, 1e9),
        "beta_ex_ante": g.uniform(0.6, 1.4, N), "cote": np.ones(N, dtype=bool), "univers": np.ones(N, dtype=bool),
        "styles": g.uniform(-1, 1, size=(N, 4)), "vol": g.uniform(0.01, 0.05, N), "secteur": np.zeros(N, dtype=np.int16),
    }


PP = replace(C.ParamsPortefeuille(), neutralite="facteurs", tampon=3.0, n_long=100, n_short=100, taille_risque=True)


def bande(mode, valeur):
    return replace(PP, bande=mode, bande_valeur=valeur)


def mois_suivant(graine=1):
    """Livre du premier mois dérivé d'un mois de rendements, et contexte du mois suivant (signal proche, styles bougés)."""
    ctx0 = contexte()
    w0, _ = PF.cibles(ctx0, np.zeros(N), 1e9, PP)
    g = np.random.default_rng(graine)
    w_d = w0 * np.exp(g.normal(0, 0.10, N))
    ctx1 = contexte(graine=graine, signal=ctx0["signal"], bruit=0.4)
    ctx1["beta_ex_ante"] = ctx0["beta_ex_ante"] + g.normal(0, 0.05, N)
    ctx1["styles"] = np.clip(ctx0["styles"] + g.normal(0, 0.10, (N, 4)), -1, 1)
    ctx1["vol"] = ctx0["vol"] * np.exp(g.normal(0, 0.15, N))
    return ctx1, w_d


def controler(w, w_cible, ctx):
    """Le livre corrigé tient ce que tient la cible : expositions nulles, jambes, côtés, plafonds, mandat."""
    A = BP.expositions(ctx, "facteurs")
    assert np.abs(A @ w).max() <= BP.TOLERANCE_CORRECTION
    assert w[w > 0].sum() == pytest.approx(w_cible[w_cible > 0].sum(), abs=BP.TOLERANCE_CORRECTION)
    assert w[w < 0].sum() == pytest.approx(w_cible[w_cible < 0].sum(), abs=BP.TOLERANCE_CORRECTION)
    np.testing.assert_array_equal(np.sign(w), np.sign(w_cible))
    assert (np.abs(w) <= C.MANDAT.poids_max + 1e-12).all()
    K.verifier_livre(w, ctx["me_formation"], "2020-01-02")
    K.verifier_neutralite(w, ctx, "facteurs", "2020-01-02")


def test_sans_bande_rien_ne_change():
    ctx1, w_d = mois_suivant()
    w, info = PF.cibles(ctx1, w_d, 1e9, PP)
    w_b, info_b = PF.cibles(ctx1, w_d, 1e9, bande("", 0.0))
    np.testing.assert_array_equal(w, w_b)
    assert "bande_passe" not in info and "bande_passe" not in info_b


def test_premiere_formation_identique_a_la_cible():
    ctx = contexte()
    w, _ = PF.cibles(ctx, np.zeros(N), 1e9, PP)
    for mode, valeur in (("relative", 0.5), ("partielle", 0.25), ("absolue", 20.0)):
        w_b, info = PF.cibles(ctx, np.zeros(N), 1e9, bande(mode, valeur))
        np.testing.assert_array_equal(w, w_b)
        assert info["bande_passe"] == 0 and info["bande_continues"] == 0


@pytest.mark.parametrize("mode,valeur", [("relative", 0.10), ("relative", 0.25), ("relative", 0.50),
                                         ("partielle", 0.25), ("partielle", 0.50), ("partielle", 0.75),
                                         ("absolue", 5.0), ("absolue", 10.0), ("absolue", 20.0)])
def test_contraintes_tenues_et_rotation_plus_basse(mode, valeur):
    ctx1, w_d = mois_suivant()
    w_cible, _ = PF.cibles(ctx1, w_d, 1e9, PP)
    w, info = PF.cibles(ctx1, w_d, 1e9, bande(mode, valeur))
    controler(w, w_cible, ctx1)
    assert info["bande_passe"] in (0, 1, 2)
    assert info["rotation_finale"] < info["rotation_cible"]
    assert info["rotation_finale"] == pytest.approx(0.5 * np.abs(w - w_d).sum())
    if mode != "partielle" and info["bande_passe"] == 1:
        figees = BP.bander(w_cible, w_d, np.minimum(0.05, 0.25 * ctx1["adv"] / 1e9), mode, valeur)[2]
        assert figees.sum() == info["bande_figees"] > 0
        np.testing.assert_array_equal(w[figees], w_d[figees])     # passe 1 : les lignes figées ne bougent pas


def test_bander_relative_et_absolue():
    w_cible = np.array([0.010, 0.010, 0.010, -0.010, 0.0, 0.008])
    w_actuel = np.array([0.0095, 0.007, 0.0, -0.0102, 0.006, -0.004])
    plafond = np.full(6, 0.05)
    w_b, continues, figees = BP.bander(w_cible, w_actuel, plafond, "relative", 0.10)
    np.testing.assert_array_equal(continues, [True, True, False, True, False, False])   # entrée, sortie, changement de côté
    np.testing.assert_array_equal(figees, [True, False, False, True, False, False])
    np.testing.assert_allclose(w_b, [0.0095, 0.010, 0.010, -0.0102, 0.0, 0.008])
    _, _, figees = BP.bander(w_cible, w_actuel, plafond, "absolue", 10.0)             # 10 pb = 0,001
    np.testing.assert_array_equal(figees, [True, False, False, True, False, False])
    _, _, figees = BP.bander(w_cible, w_actuel, plafond, "absolue", 40.0)
    np.testing.assert_array_equal(figees, [True, True, False, True, False, False])


def test_bander_partielle():
    w_cible = np.array([0.010, 0.010, -0.010, 0.0])
    w_actuel = np.array([0.006, 0.0, -0.014, 0.003])
    w_b, continues, figees = BP.bander(w_cible, w_actuel, np.full(4, 0.05), "partielle", 0.25)
    np.testing.assert_allclose(w_b, [0.007, 0.010, -0.013, 0.0])
    assert not figees.any() and continues.sum() == 2
    np.testing.assert_allclose(BP.bander(w_cible, w_actuel, np.full(4, 0.05), "partielle", 1.0)[0], w_cible)
    with pytest.raises(ValueError):
        BP.bander(w_cible, w_actuel, np.full(4, 0.05), "partielle", 0.0)


def test_ligne_au_dessus_de_son_plafond_jamais_figee():
    w_cible = np.array([0.010, -0.010])
    w_actuel = np.array([0.0101, -0.0101])
    _, continues, figees = BP.bander(w_cible, w_actuel, np.array([0.0100, 0.05]), "relative", 0.5)
    np.testing.assert_array_equal(continues, [False, True])
    np.testing.assert_array_equal(figees, [False, True])


def test_corriger_passe_par_tout_le_livre_puis_par_la_cible():
    w_cible = np.array([0.3, 0.3, 0.3, -0.3, -0.3, -0.3])
    A = np.ones((1, 6))
    plafond = np.full(6, 0.5)
    figees = np.array([True, True, False, True, True, False])
    w_b = np.array([0.33, 0.33, 0.3, -0.3, -0.3, -0.3])          # la ligne libre peut absorber : passe 1
    w, passe = BP.corriger(w_b, w_cible, figees, A, plafond)
    assert passe == 1 and w[2] == pytest.approx(0.24, abs=1e-6)
    np.testing.assert_array_equal(w[figees], w_b[figees])
    w_b = np.array([0.45, 0.45, 0.3, -0.3, -0.3, -0.3])          # la ligne libre devrait tomber à 0 : plancher, passe 2
    w, passe = BP.corriger(w_b, w_cible, figees, A, plafond)
    assert passe == 2
    assert w[w > 0].sum() == pytest.approx(0.9, abs=1e-4) and abs(A @ w).max() <= 1e-4 and (w[:3] > 0).all()
    w, passe = BP.corriger(w_b, w_cible, figees, A, np.full(6, 0.2))   # plafonds trop bas pour la taille des jambes
    assert passe == 3
    np.testing.assert_array_equal(w, w_cible)
    w, passe = BP.corriger(w_cible.copy(), w_cible, figees, A, plafond)  # rien à corriger
    assert passe == 0


def test_refus_explicites():
    ctx1, w_d = mois_suivant()
    with pytest.raises(ValueError):
        PF.cibles(ctx1, w_d, 1e9, bande("lineaire", 0.1))
    with pytest.raises(ValueError):
        PF.cibles(ctx1, w_d, 1e9, replace(bande("relative", 0.25), neutre_secteur=True))


def test_params_lit_la_retenue():
    p = BP.params("C_absolue_10pb")
    assert (p.bande, p.bande_valeur) == ("absolue", 10.0)
    r = BP.params("retenue")
    assert r.bande == "" and r.n_long == p.n_long and r.tampon == p.tampon and r.taille_risque == p.taille_risque
    # la retenue lue dans retenue.json porte la bande que config.py a retenue
    from kit.secteur_risque import params_retenue
    assert (params_retenue().bande, params_retenue().bande_valeur) == (C.BANDE_RETENUE, C.BANDE_VALEUR_RETENUE)


def table(ir_b50=-1.15):
    """Retenue à -1,31 ; B_partielle_50 gagnante si elle bat de 0,10 ; A_relative_50 sort par son bêta mensuel."""
    lignes = [("retenue", -1.31, 0.00, -0.01, 390.0), ("A_relative_50", -1.00, 0.02, -0.15, 300.0),
              ("B_partielle_50", ir_b50, 0.01, 0.03, 310.0), ("C_absolue_20pb", -1.25, 0.00, 0.02, 330.0),
              ("B_partielle_25", -0.90, 0.00, 0.00, 410.0)]
    t = pd.DataFrame(lignes, columns=["variante", "IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an"])
    return pd.concat([t, pd.DataFrame([{"variante": "C_absolue_5pb", "IR_net": np.nan}])], ignore_index=True)


def test_choix_selon_la_regle():
    c = BP.choisir(table())
    assert c["variante"] == "B_partielle_50" and (c["bande"], c["bande_valeur"]) == ("partielle", 0.5)
    assert not c["candidats"]["A_relative_50"]["passe"]                 # bêta mensuel -0,15
    assert not c["candidats"]["B_partielle_25"]["passe"]                # rotation 410 %
    assert not c["candidats"]["C_absolue_5pb"]["passe"]                 # refusée par les contrôles
    c = BP.choisir(table(ir_b50=-1.24))                                 # 0,07 de mieux seulement : la retenue reste
    assert c["variante"] == "retenue" and c["meilleur_candidat"] == "B_partielle_50"
