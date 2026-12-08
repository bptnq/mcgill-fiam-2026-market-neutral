"""Règle de choix de l'étape 5 (kit.historique.reentrainement.choisir), sans simulation."""
import pandas as pd

from kit.historique import reentrainement as R


def _v(ir_2014, ir_2010, beta_2014=0.0):
    return pd.DataFrame([
        {"ligne": "retenue", "IR_net": -1.17, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 250.0},
        {"ligne": "etendue_2014", "IR_net": ir_2014, "beta_quotidien": 0.0, "beta_mensuel": beta_2014, "rotation_9.3_%/an": 250.0},
        {"ligne": "etendue_2010", "IR_net": ir_2010, "beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 250.0},
    ])


def test_la_variante_survivante_ne_remplace_jamais_la_retenue():
    assert R.choisir(_v(-1.27, 5.0))["ligne"] == "retenue"


def test_marge_et_filtres():
    assert R.choisir(_v(-1.06, -2.0))["ligne"] == "etendue_2014"
    assert R.choisir(_v(-1.08, -2.0))["ligne"] == "retenue"          # gain de 0,09 seulement
    assert R.choisir(_v(-0.5, -2.0, beta_2014=-0.2))["ligne"] == "retenue"
