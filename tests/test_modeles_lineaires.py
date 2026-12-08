"""Contrôles du modèle et de la règle de choix f-330 à f-332."""
import numpy as np
import pandas as pd

from kit import modeles_lineaires as ML


def test_matrice_equivalente_et_perte():
    """La réduction aux produits croisés garde le problème d'apprentissage."""
    rng = np.random.default_rng(330)
    X = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    A, z = ML.matrice_equivalente(X.T @ X, X.T @ y)
    np.testing.assert_allclose(A.T @ A, X.T @ X, atol=1e-8)
    np.testing.assert_allclose(A.T @ z, X.T @ y, atol=1e-8)
    assert np.allclose(A.mean(axis=0), 0)


def test_choix_durci():
    """Un IR favorable ne passe pas sans t apparié suffisant."""
    lignes = [ML.BASE, *ML.VARIANTES]
    t = pd.DataFrame({'ligne': lignes, 'IR_net': [0, .2, .3, .11],
                      't_diff': [np.nan, 1.4, 1.6, 1.5],
                      'beta_quotidien': [0, 0, 0, 0],
                      'beta_mensuel': [0, 0, .11, 0],
                      'rotation_9.3_%/an': [200, 200, 200, 200],
                      'replis_formation': [0, 0, 0, 0], 'replis_jambe': [0, 0, 0, 0]})
    assert ML.choisir(t)['ligne'] == ML.F332
