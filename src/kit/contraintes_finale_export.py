"""Export Arcana d'une ligne de contraintes_finale (test 2021-2026), même format que kit.pipeline_modeles (Delta, 28/10).

    .venv/Scripts/python.exe -m kit.contraintes_finale_export L10_b+0.040 L10
Écrit sorties/contraintes_finale_delta/rendu_<ligne>/ : serie_test.csv, positions_brutes.csv, positions.csv, positions_arcana.csv,
positions_arcana_dollars_<année>.csv, positions_arcana_derniere.csv, arcana_upload.csv (montants entiers des deux jambes, contrôlés).
"""
from __future__ import annotations

import sys

from . import config as C
from . import contraintes_finale as CF
from . import f04 as F4
from . import pipeline_modeles as PM
from . import positions as PO


def exporter(nom: str) -> str:
    lignes = []
    r = CF.simuler(nom, "test", lignes)
    res, prep = r["_res"], r["_prep"]
    d = CF.SORTIE / f"rendu_{nom.replace('+', 'p').replace('-', 'm')}"
    d.mkdir(parents=True, exist_ok=True)
    res["jour"].to_csv(d / "serie_test.csv", date_format="%Y-%m-%d", float_format="%.17g")
    pos, livres = PM.positions_executees(res, prep, lignes)
    pos.to_csv(d / "positions_brutes.csv", index=False)
    PO.ecrire_positions(pos, d / "positions.csv")
    PM.positions_arcana_simples(pos).to_csv(d / "positions_arcana.csv", index=False)
    fin_cycles = F4.positions_arcana(res, prep, livres)
    PM.ecrire_arcana(fin_cycles, d)
    PM.upload_arcana(fin_cycles, res, prep, livres).to_csv(d / "arcana_upload.csv", index=False)
    return str(d)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(exporter(n))
