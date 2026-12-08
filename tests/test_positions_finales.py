"""Fichier de positions final : écrit, relu, contrôlé (format et mandat)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import positions_finales as PF

FMT = replace(C.FORMAT_POSITIONS, identifiant="permno", repli_identifiant="permno", colonnes_en_plus=())


def livre(dates=("2021-01-05", "2021-02-02"), n_long=136, n_short=135, brut=1.9):
    """Livre valide : moitié du brut en long, moitié en short, poids égaux."""
    morceaux = []
    for d in dates:
        w = np.r_[np.full(n_long, brut / 2 / n_long), np.full(n_short, -brut / 2 / n_short)]
        morceaux.append(pd.DataFrame({"date": pd.Timestamp(d), "permno": np.arange(10001, 10001 + len(w)), "poids": w}))
    return pd.concat(morceaux, ignore_index=True)


def ecrire_source(tmp_path, src):
    chemin = tmp_path / "positions_brutes.csv"
    src.to_csv(chemin, index=False)
    return chemin


def test_livre_valide_ecrit_relu_et_controle(tmp_path):
    rapport = PF.produire(ecrire_source(tmp_path, livre()), tmp_path / "finales.csv", FMT)
    c = rapport["controles"]
    assert (c["dates"], c["lignes"], c["titres_min"]) == (2, 542, 271)
    assert c["brut_max"] == pytest.approx(1.9)
    lu = pd.read_csv(tmp_path / "finales.csv")
    assert list(lu.columns) == ["date", "identifier", "weight"]
    assert (tmp_path / "finales.controles.json").exists()


def test_poids_en_pourcent_et_format_de_date(tmp_path):
    fmt = replace(FMT, poids_en_pourcent=True, format_date="%m/%d/%Y")
    PF.produire(ecrire_source(tmp_path, livre()), tmp_path / "f.csv", fmt)
    lu = pd.read_csv(tmp_path / "f.csv", dtype={"date": str})
    assert lu["date"].iloc[0] == "01/05/2021"
    assert lu["weight"].abs().max() == pytest.approx(0.95 / 135 * 100, rel=1e-6)


@pytest.mark.parametrize("modif, motif", [
    (lambda s: s[s["permno"] < 10150], "lignes"),                                  # 149 titres < 200
    (lambda s: s.assign(poids=s["poids"] * 1.1), "brut"),                          # brut 209 %
    (lambda s: s.assign(poids=s["poids"].where(s["poids"] < 0, s["poids"] * 1.6)), "net"),
    (lambda s: s.assign(poids=s["poids"].where(s.index != 0, 0.06)), "ligne de"),  # une ligne à 6 %
])
def test_mandat_viole_refuse(tmp_path, modif, motif):
    with pytest.raises(PF.FichierInvalide, match=motif):
        PF.produire(ecrire_source(tmp_path, modif(livre())), tmp_path / "f.csv", FMT)


def test_date_hors_periode_de_test_refusee(tmp_path):
    with pytest.raises(PF.FichierInvalide, match="période de test"):
        PF.produire(ecrire_source(tmp_path, livre(dates=("2020-12-01",))), tmp_path / "f.csv", FMT)


def test_doublon_refuse(tmp_path):
    src = livre(dates=("2021-01-05",))
    src.loc[1, "permno"] = src.loc[0, "permno"]
    with pytest.raises(ValueError):
        PF.produire(ecrire_source(tmp_path, src), tmp_path / "f.csv", FMT)


def test_filtre_de_dates(tmp_path):
    src = livre(dates=("2021-01-05", "2021-01-12", "2021-02-02"))
    garder = pd.DatetimeIndex(["2021-01-12", "2021-02-02"])
    rapport = PF.produire(ecrire_source(tmp_path, src), tmp_path / "f.csv", FMT, garder)
    assert rapport["controles"]["dates"] == 2
    with pytest.raises(PF.FichierInvalide, match="absentes"):
        PF.filtrer_dates(src, pd.DatetimeIndex(["2021-03-01"]))
