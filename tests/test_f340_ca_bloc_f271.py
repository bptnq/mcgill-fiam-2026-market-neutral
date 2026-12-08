"""Contrôles du choix et des millésimes de f-340."""
import numpy as np
import pandas as pd

from kit import f340_ca_bloc_f271 as F
from kit import ridge_moyenne as RM
from kit import variantes_ridge as VR


def test_millesimes_precedent_toujours_la_prevision():
    for annee in range(2017, 2027):
        for a in range(max(2017, annee - 2), annee + 1):
            assert RM.calendrier(a)[2] < VR.m(f'{annee}-01')


def test_choix_exige_toutes_les_portes():
    base = {'ligne': F.BASE, 'IR_net': -0.632}
    candidat = {'ligne': F.VARIANTE, 'IR_net': -0.50, 't_diff': 1.6,
                'beta_quotidien': 0.01, 'beta_mensuel': -0.01,
                'rotation_9.3_%/an': 220, 'replis_formation': 0, 'replis_jambe': 0}
    assert F.choisir(pd.DataFrame([base, candidat]))['ligne'] == F.VARIANTE
    candidat['replis_jambe'] = 1
    assert F.choisir(pd.DataFrame([base, candidat]))['ligne'] == F.BASE
