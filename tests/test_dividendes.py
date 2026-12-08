import numpy as np
import pandas as pd

from kit.backtest import rendements_totaux


def test_rendement_total_retombant_sur_le_panel():
    """Le résidu mensuel est porté par la dernière séance cotée, une seule fois."""
    dates = pd.date_range("2020-01-29", periods=4, freq="B")
    prix = np.array([[0.01, 0.02], [0.02, 0.01], [0.01, np.nan], [0.03, 0.01]], dtype=np.float32)
    panel = pd.DataFrame({"eom": pd.to_datetime(["2020-01-31", "2020-01-31"]),
                          "j": [0, 1], "ret": [0.08, 0.10]})
    total = rendements_totaux(dates, prix, panel)
    np.testing.assert_array_equal(total[:2], prix[:2])
    assert np.isclose(np.prod(1 + total[:3, 0]) - 1, 0.08, atol=1e-7)
    assert np.isnan(total[2, 1])  # sortie avant la clôture du mois : aucun second résidu
    np.testing.assert_array_equal(total[3], prix[3])


def test_verizon_dividende_date_et_deux_jambes():
    """VZ, 08/01/2021 : 0,6275 $ payé sur le cours de veille de 58,53 $."""
    dates = pd.to_datetime(["2021-01-07", "2021-01-08", "2021-01-29"])
    r_ex = 57.80 / 58.53 - 1
    r_reste = (1 - 0.068085134) / (1 + r_ex) - 1
    prix = np.array([[0.0], [r_ex], [r_reste]])
    r_total = (57.80 + 0.6275) / 58.53 - 1
    panel = pd.DataFrame({"eom": [pd.Timestamp("2021-01-31")], "j": [0], "ret": [-0.058094]})
    evenement = pd.DataFrame({"date": [dates[1]], "j": [0],
                              "montant": [0.6275], "prix_veille": [58.53]})
    total = rendements_totaux(dates, prix, panel, evenement)
    assert np.isclose(total[1, 0], r_total)
    assert np.isclose(total[1, 0] - prix[1, 0], 0.6275 / 58.53)
    assert np.isclose(np.prod(1 + total[:, 0]) - 1, panel["ret"].iloc[0])
    for poids in (0.01, -0.01):
        assert np.isclose(poids * (total[1, 0] - prix[1, 0]), poids * 0.6275 / 58.53)
