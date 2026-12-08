"""Contrôles des dates de disponibilité des transactions Form 4."""

import pandas as pd

from kit.form4 import variables_formation


def test_depot_du_jour_de_formation_reste_inutilisable():
    """Une vente déposée le jour de formation ne modifie pas la variable."""
    t = pd.DataFrame({
        "permno": [1, 1, 1],
        "depot": pd.to_datetime(["2020-01-02", "2020-03-01", "2020-04-01"]),
        "TRANS_CODE": ["P", "S", "S"],
        "dollars": [100.0, 20.0, 300.0],
        "RPTOWNERCIK": ["10", "20", "30"],
        "routine": [False, False, False],
    })
    me = pd.DataFrame({"permno": [1, 2], "me": [100.0, 200.0]})
    a = variables_formation(t, pd.Timestamp("2020-04-01"), me).set_index("permno")
    assert a.loc[1, "achats_nets_3m"] == 80 / 100_000_000
    assert a.loc[1, "vendeurs_distincts_3m"] == 1
    assert a.loc[1, "part_ventes_opportunistes_3m"] == 1
    assert pd.isna(a.loc[2, "achats_nets_3m"])


def test_achat_sans_vente_a_zero_vendeur():
    """Une fenêtre avec seulement des achats a zéro vendeur et zéro part de ventes."""
    t = pd.DataFrame({"permno": [1], "depot": pd.to_datetime(["2020-03-31"]),
                      "TRANS_CODE": ["P"], "dollars": [100.0], "RPTOWNERCIK": ["10"], "routine": [False]})
    a = variables_formation(t, pd.Timestamp("2020-04-01"), pd.DataFrame({"permno": [1], "me": [100.0]}))
    assert a.loc[0, "vendeurs_distincts_3m"] == 0
    assert a.loc[0, "part_ventes_opportunistes_3m"] == 0
