"""Test du balayage du nombre de positions, sans données officielles.

    PYTHONPATH=src uv run python tests/test_balayage.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from kit import balayage as BA


def _fabrique(appels):
    """Fausse simulation qui note chaque configuration calculée."""
    def f(periode, l, s):
        appels.append((l, s))
        return {"periode": periode, "n_long": l, "n_short": s, "n_total": l + s, "IR_net": 0.1, "note": ""}
    return f


def test_configurations():
    """Le long prend la ligne en plus quand N est impair ; la grille reste dans 200-500."""
    sym = BA.configurations_symetriques()
    assert len(sym) == 301 and sym[0] == (100, 100) and sym[1] == (101, 100) and sym[-1] == (250, 250)
    assert all(200 <= l + s <= 500 for l, s in BA.configurations_asymetriques())


def test_reprise_saute_les_configurations_faites():
    """Relancé, le balayage ne recalcule pas ce qui est déjà dans le CSV."""
    with tempfile.TemporaryDirectory() as d:
        chemin = Path(d) / "b.csv"
        configs = [(100, 100), (101, 100), (101, 101)]
        appels = []
        assert BA.balayer(chemin, "validation", configs[:2], _fabrique(appels), trop_basse=lambda: False) == "fini"
        appels.clear()
        BA.balayer(chemin, "validation", configs, _fabrique(appels), trop_basse=lambda: False)
        assert appels == [(101, 101)]
        assert len(pd.read_csv(chemin)) == 3
        appels.clear()
        BA.balayer(chemin, "test", configs[:1], _fabrique(appels), trop_basse=lambda: False)
        assert appels == [(100, 100)]          # même configuration, autre période : calculée


def test_arret_sur_batterie_basse():
    """Batterie basse au contrôle : arrêt propre, ce qui est écrit reste."""
    with tempfile.TemporaryDirectory() as d:
        chemin = Path(d) / "b.csv"
        t = iter(np.arange(0, 10000, BA.CONTROLE_BATTERIE_S))
        appels = []
        etat = BA.balayer(chemin, "validation", [(100, 100), (101, 100), (101, 101)], _fabrique(appels),
                          horloge=lambda: next(t), trop_basse=lambda: True)
        assert etat == "batterie" and appels == []


def test_choix_lisse_ignore_un_pic_isole():
    """Un point isolé très haut ne gagne pas contre un plateau."""
    n = np.arange(200, 501)
    ir = np.where((n >= 400) & (n <= 440), 0.5, 0.0)
    ir[n == 250] = 3.0
    d = pd.DataFrame({"n_total": n, "IR_net": ir, "rotation_annuelle_%": 300.0 + (n - 420) ** 2 / 100})
    assert BA.choisir_symetrique(d) == 420


if __name__ == "__main__":
    for nom, f in list(globals().items()):
        if nom.startswith("test_"):
            f()
    print("test_balayage : ok")
