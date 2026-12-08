"""Tests du client MCP de Carbon Arc, sans réseau."""
import json

import pytest

from kit import carbon_arc_mcp as mcp
from kit import carbon_arc_mcp_telecharger as dl
from kit.carbon_arc import ErreurCarbonArc

TABLE = """### Detailed Results
| DATE       | ENTITY REPRESENTATION   |   ENTITY ID | ENTITY NAME   | TRANSACTION METHOD   |   CREDIT CARD SPEND |
|:-----------|:------------------------|------------:|:--------------|:---------------------|--------------------:|
| 2019-01-04 | ticker                  |          44 | AAPL          | Online               |         3.33839e+06 |
| 2019-01-04 | ticker                  |          44 | AAPL          | Physical             |         1.32336e+06 |
"""


class Faux:
    def __init__(self):
        self.appels = []

    def __call__(self, corps, entetes):
        self.appels.append((corps, entetes))
        m = corps["method"]
        if m == "initialize":
            return 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{}}\n', {"Mcp-Session-Id": "s1"}
        if m == "notifications/initialized":
            return "", {}
        rep = {"jsonrpc": "2.0", "id": corps["id"], "result": {"content": [{"type": "text", "text": json.dumps(
            {"data": TABLE, "metadata": {"price": 4.99}})}]}}
        return "event: message\ndata: " + json.dumps(rep) + "\n", {}


def client(tmp_path):
    f = Faux()
    c = mcp.ClientMCP(jeton="secret", transport=f, registre=tmp_path / "reg.jsonl")
    c.ouvrir()
    return c, f


def test_flux_sse_et_tableau():
    msg = mcp.lire_sse('event: message\ndata: {"a": 1}\n')
    assert msg == {"a": 1}
    t = mcp.tableau_markdown(TABLE)
    assert t.shape == (2, 6) and t.iloc[0, 3] == "AAPL"


def test_conversion_en_table(tmp_path):
    df = dl.convertir(json.dumps({"data": TABLE}))
    assert df["depense"].tolist() == [3338390.0, 1323360.0] and df["carc_id"].eq(44).all()


def test_session_et_en_tetes(tmp_path):
    c, f = client(tmp_path)
    c.framework("q", [{"carc_id": 44, "nom": "AAPL"}], 626, "2019-01-01", "2019-12-31", "week", devis=5.0)
    corps, ent = f.appels[-1]
    assert ent["Mcp-Session-Id"] == "s1" and ent["Authorization"] == "Bearer secret"
    assert corps["params"]["name"] == "framework_to_insight"
    assert corps["params"]["arguments"]["entities"] == [{"carc_id": 44, "representation": "ticker"}]


def test_outil_non_autorise_refuse(tmp_path):
    c, _ = client(tmp_path)
    with pytest.raises(ErreurCarbonArc):
        c.appeler("text_to_insight", {"question": "x"})


def test_devis_obligatoire_et_plafond(tmp_path):
    c, f = client(tmp_path)
    n = len(f.appels)
    with pytest.raises(ErreurCarbonArc):
        c.framework("q", [{"carc_id": 1}], 626, "2019-01-01", "2019-12-31", "week", devis=None)
    with pytest.raises(ErreurCarbonArc):
        c.framework("q", [{"carc_id": 1}], 626, "2019-01-01", "2019-12-31", "week", devis=100.5)
    assert len(f.appels) == n                          # rien n'est parti
    assert not (tmp_path / "reg.jsonl").exists()


def test_registre_ecrit_avant_l_appel(tmp_path):
    c, _ = client(tmp_path)
    c.framework("q", [{"carc_id": 44, "nom": "AAPL"}], 626, "2019-01-01", "2019-12-31", "week", devis=7.5, etiquette="essai")
    assert mcp.cumul_estime(tmp_path / "reg.jsonl") == 7.5


def test_cle_de_lot_stable_et_estimation():
    assert dl.cle_lot(["B", "A"]) == dl.cle_lot(["A", "B"])
    assert dl.estimation(60) < 100 and dl.estimation(60) > 43.95   # au-dessus du prix observé pour 60 tickers
