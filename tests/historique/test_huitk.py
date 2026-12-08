"""Index et textes des 8-K d'EDGAR (kit.historique.huitk), sans réseau."""
from kit.historique import huitk as H


def test_index_ne_garde_que_les_8k_de_2010_2014():
    f = {"form": ["8-K", "10-Q", "8-K/A", "8-K", "8-K"],
         "filingDate": ["2012-03-01", "2012-03-02", "2014-12-31", "2015-01-02", "2009-12-31"],
         "accessionNumber": ["a", "b", "c", "d", "e"], "acceptanceDateTime": ["2012-03-01T16:05:00.000Z"] * 5,
         "reportDate": ["2012-02-28", "", "", "", ""], "items": ["2.02,9.01", "", "5.02", "", ""],
         "primaryDocument": ["x.htm", "y.htm", "z.htm", "w.htm", "v.htm"], "size": [1, 2, 3, 4, 5]}
    lignes = H._lignes_8k(f, 123, "ACME")
    assert [l[2] for l in lignes] == ["a", "c"]
    assert lignes[0][7] == "2.02,9.01" and lignes[0][8] == "x.htm"


def test_nettoyage_du_html():
    brut = (b"<html><head><style>p {color:red}</style><script>var x=1;</script></head>"
            b"<body><p>Item&nbsp;2.02 Results</p><div>of   Operations &amp; Financial</div></body></html>")
    assert H.nettoyer(brut) == "Item 2.02 Results of Operations & Financial"


def test_url_du_document_principal():
    assert H.url_document(320193, "0001193125-14-383437", "d783162d8k.htm") == \
        "https://www.sec.gov/Archives/edgar/data/320193/000119312514383437/d783162d8k.htm"
