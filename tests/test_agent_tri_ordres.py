"""Contrôles de format et d'anonymat du tri des ordres."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from kit import agent_tri_ordres as A


def test_reponse_haiku_validee(monkeypatch):
    """Accepte un bloc JSON, exige le modèle demandé et refuse un identifiant inventé."""
    entree = {'formation': 1, 'ordres': [{'id': 0, 'taille_pct_vl': 0.2, 'cout_pb': 10,
                                         'variation_rang': 0.0, 'jours_volume': 0.01, 'cote': 'long'}]}
    def faux(commande, **kwargs):
        assert commande == ['claude', '-p', '--safe-mode', '--model', A.MODELE, '--system-prompt', A.SYSTEME,
                            '--tools', '', '--strict-mcp-config', '--no-session-persistence',
                            '--output-format', 'json', '--max-budget-usd', '0.05']
        assert set(kwargs['env']) <= {'HOME', 'USER', 'LOGNAME', 'PATH', 'TMPDIR', 'SHELL', 'LANG',
                                      'NILA_SANS_VEILLE', 'MAX_THINKING_TOKENS'}
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps({
            'result': '```json\n{"retirer":[{"id":0,"raison":"coût"}]}\n```',
            'modelUsage': {A.MODELE: {}}}))
    monkeypatch.setattr(A.subprocess, 'run', faux)
    assert A.appel(entree)[0] == [{'id': 0, 'raison': 'coût'}]
    entree['ordres'][0]['id'] = 1
    with pytest.raises(ValueError):
        A.appel(entree)


def test_entrees_sans_identite_ni_date():
    """Le modèle ne reçoit que les six caractéristiques et le numéro local."""
    ctx = {'adv': np.array([1e7, 1e7]), 'vol': np.array([0.02, 0.03]),
           'groupe': np.array([4, 4]), 'signal': np.array([0.5, -0.2]),
           'ticker': ['SECRET1', 'SECRET2'], 'date': '2019-01-01'}
    entree, indices = A.entrees_ordres(ctx, np.array([0.01, -0.01]), np.zeros(2), 1e9, None, 3)
    assert entree['formation'] == 3
    assert set(entree) == {'formation', 'ordres'}
    assert set(entree['ordres'][0]) == {'id', 'taille_pct_vl', 'cout_pb', 'variation_rang',
                                      'jours_volume', 'cote'}
    assert 'SECRET' not in json.dumps(entree) and '2019' not in json.dumps(entree)
    np.testing.assert_array_equal(indices, [0, 1])
