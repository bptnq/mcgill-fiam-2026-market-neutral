"""Options secteur_neutre_en et vol_risque de portefeuille.cibles, volatilités et règle de choix de kit.tampon_risque."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import portefeuille as PF
from kit import tampon_risque as TR

from test_secteur_risque import contexte


def test_secteur_neutre_en_beta():
    ctx = contexte()
    pp = replace(C.ParamsPortefeuille(), neutralite="facteurs", tampon=1.0, neutre_secteur=True,
                 secteur_neutre_en="beta")
    w, info = PF.cibles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    for s in np.unique(ctx["secteur"][w != 0]):
        dans = ctx["secteur"] == s
        assert abs(w[dans] @ ctx["beta_ex_ante"][dans]) < 1e-9
    assert info["secteurs_d_un_seul_cote"] == 0
    assert C.MANDAT.net_min <= w.sum() <= C.MANDAT.net_max
    assert np.abs(w).sum() <= pp.brut_cible + 1e-9
    assert (np.abs(w) <= C.MANDAT.poids_max + 1e-12).all()


def test_secteur_neutre_en_inconnu():
    pp = replace(C.ParamsPortefeuille(), neutre_secteur=True, secteur_neutre_en="poids")
    with pytest.raises(ValueError):
        PF.cibles(contexte(), np.zeros(1200), 1e9, pp)


def test_vol_risque_lit_la_cle_choisie():
    ctx = contexte()
    ctx["vol_252"] = np.random.default_rng(1).uniform(0.01, 0.05, len(ctx["signal"]))
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0, taille_risque=True, vol_risque="vol_252")
    w, _ = PF.cibles(ctx, np.zeros(len(ctx["signal"])), 1e9, pp)
    for cote in (w > 0, w < 0):
        risque = np.abs(w[cote]) * ctx["vol_252"][cote]
        assert risque.max() / risque.min() == pytest.approx(1.0, abs=1e-9)


def test_vols_quotidiennes_ne_lisent_pas_le_futur():
    R = np.random.default_rng(2).normal(0, 0.02, size=(400, 5)).astype(np.float32)
    v = TR.vols_quotidiennes(R, 299, 252, 126)
    R2 = R.copy()
    R2[300:] = 9.0                                     # tout ce qui suit la formation change
    assert np.array_equal(v, TR.vols_quotidiennes(R2, 299, 252, 126))
    R2[299, 0] = 50.0                                  # rendement aberrant : écrêté à 30 %
    assert TR.vols_quotidiennes(R2, 299, 252, 126)[0] < 0.05
    R2[:, 1] = np.nan
    assert np.isnan(TR.vols_quotidiennes(R2, 299, 252, 126)[1])


def grille_synthetique(ir_taille=-1.35):
    """Retenue, taille au risque (passe au tampon 3) et secteur + taille (bêta mensuel hors bande)."""
    lignes = [("retenue", 2.5, -1.50, 390.0, 0.02, -0.05)]
    lignes += [("taille_risque", 2.5, -1.60, 450.0, 0.01, 0.00), ("taille_risque", 3.0, ir_taille, 380.0, 0.01, 0.02),
               ("taille_risque", 4.0, -1.20, 350.0, 0.01, 0.02),
               ("secteur_et_taille_risque", 3.0, -1.10, 420.0, 0.02, -0.20),
               ("secteur_et_taille_risque", 4.0, -1.00, 390.0, 0.02, -0.20)]
    return pd.DataFrame(lignes, columns=["variante", "tampon", "IR_net", "rotation_9.3_%/an",
                                         "beta_quotidien", "beta_mensuel"])


def test_tampon_regle_le_plus_etroit_sous_le_seuil():
    g = grille_synthetique()
    assert TR.tampon_regle(g, "taille_risque") == 3.0
    assert TR.tampon_regle(g, "secteur_et_taille_risque") == 4.0
    assert TR.tampon_regle(g[g["rotation_9.3_%/an"] > 400], "taille_risque") is None


def test_choisir_marge_et_betas():
    c = TR.choisir(grille_synthetique())
    assert c["variante"] == "taille_risque" and c["tampon"] == 3.0     # bat la retenue de 0,15
    assert not c["variantes"]["secteur_et_taille_risque"]["passe"]       # bêta mensuel -0,20
    c = TR.choisir(grille_synthetique(ir_taille=-1.45))                  # 0,05 de mieux seulement
    assert c["variante"] == "retenue" and c["tampon"] == 2.5
