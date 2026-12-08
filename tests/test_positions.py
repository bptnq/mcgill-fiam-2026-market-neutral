"""Test du fichier de positions, sur des données synthétiques (aucune donnée officielle requise).

    PYTHONPATH=src uv run python tests/test_positions.py
"""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

from kit import config as C
from kit import positions as P


def _exemple():
    positions = pd.DataFrame({
        "date": pd.to_datetime(["2021-01-04"] * 3 + ["2021-02-01"] * 3),
        "permno": [10001, 10002, 10003, 10001, 10002, 10004],
        "poids": [0.0063, -0.0063, 0.0040, 0.0070, -0.0050, -0.0020],
    })
    ids = pd.DataFrame({
        "date": positions["date"], "permno": positions["permno"],
        "ticker": ["AAA", "BBB", None, "AAA", "BBB", "DDD"],     # un ticker manquant : repli sur le permno
        "gvkey": ["001", "002", "003", "001", "002", "004"], "iid": ["01"] * 6,
        "company_name": ["A Inc", "B Inc", "C Inc", "A Inc", "B Inc", "D Inc"],
    })
    ids["gvkey_iid"] = ids["gvkey"] + "_" + ids["iid"]
    return positions, ids


def test_format_par_defaut_aller_retour():
    positions, ids = _exemple()
    with tempfile.TemporaryDirectory() as d:
        chemin = Path(d) / "positions.csv"
        t = P.ecrire_positions(positions, chemin, ids=ids)
        relu = P.relire_positions(chemin)
    assert list(relu.columns) == ["date", "identifier", "weight"]
    assert list(relu["date"].unique()) == ["2021-01-04", "2021-02-01"]
    assert len(relu) == len(positions)
    assert set(relu["identifier"]) == {"10001", "10002", "10003", "10004"}
    assert abs(relu["weight"].sum() - positions["poids"].sum()) < 1e-9
    P.controler(t, positions)


def test_ticker_avec_repli_pourcent_et_colonnes():
    positions, ids = _exemple()
    fmt = replace(C.FORMAT_POSITIONS, identifiant="ticker", poids_en_pourcent=True, separateur=";",
                  noms_colonnes=("Date", "Ticker", "Weight (%)"), format_date="%d/%m/%Y",
                  colonnes_en_plus=("company_name",))
    t = P.table_positions(positions, fmt, ids=ids)
    assert t.attrs["identifiants_de_repli"] == 1
    assert "10003" in set(t["Ticker"])                       # ticker vide remplacé par le permno
    assert t.loc[t["Ticker"] == "AAA", "Weight (%)"].tolist() == [0.63, 0.70]
    assert t["Date"].iloc[0] == "04/01/2021"
    assert list(t.columns) == ["Date", "Ticker", "Weight (%)", "company_name"]
    P.controler(t, positions, fmt)


def test_identifiant_inconnu_refuse():
    positions, ids = _exemple()
    try:
        P.table_positions(positions, replace(C.FORMAT_POSITIONS, identifiant="cusip"), ids=ids)
    except ValueError:
        return
    raise AssertionError("un identifiant inconnu doit être refusé")


def main() -> None:
    for nom, f in list(globals().items()):
        if nom.startswith("test_") and callable(f):
            f()
            print(f"OK  {nom}")


if __name__ == "__main__":
    main()
