"""Aiguillage du pipeline sans déclencher les simulations longues."""
from unittest.mock import patch

import pandas as pd
import pytest

from kit import config as C
from kit import pipeline as P
from kit import pipeline_modeles as PM


@pytest.mark.parametrize("modele", ["F04", "f-132"])
def test_aiguillage_et_dossier(modele, tmp_path):
    attendu = pd.DataFrame({"modele": [modele]})
    with patch.object(PM, "tout", return_value=attendu) as appel:
        assert P.tout(force=True, modele=modele, sortie=tmp_path) is attendu
    appel.assert_called_once_with(modele, tmp_path, True)


def test_defaut_garde_le_chemin_historique():
    with patch.object(C, "MODELE", "F03"), patch.object(PM, "tout") as nouveau:
        with patch.object(P.RS, "resume", side_effect=RuntimeError("chemin F03")):
            with pytest.raises(RuntimeError, match="chemin F03"):
                P.tout()
    nouveau.assert_not_called()


def test_modele_inconnu_refuse_avant_calcul():
    with pytest.raises(ValueError, match="modèle inconnu"):
        P.tout(modele="f-999")
