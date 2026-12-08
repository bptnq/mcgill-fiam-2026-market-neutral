"""Télécharge les cours Yahoo des titres du fichier quotidien de 2014, plus un échantillon de radiées pour mesurer.

    PYTHONPATH=src uv run python -m kit.historique.telecharger_yahoo candidats   # écrit la liste, sans réseau
    PYTHONPATH=src uv run python -m kit.historique.telecharger_yahoo tout        # télécharge (reprend où il s'est arrêté)

Candidats : chaque permno présent dans le fichier quotidien officiel avant 2015, avec son dernier ticker du panel.
Yahoo ne garde que les titres cotés aujourd'hui ; on essaie quand même un échantillon tiré au hasard (graine fixe)
de 150 permnos sortis du panel entre 2015 et 2025, pour mesurer la couverture des radiées au lieu de la supposer.
"""
from __future__ import annotations

import sys

import duckdb
import pandas as pd

from .. import config as C
from . import yahoo as Y

LISTE = Y.DOSSIER / "candidats.csv"


def candidats() -> pd.DataFrame:
    con = duckdb.connect()
    dsf, pan = C.CACHE / "dsf.parquet", C.CACHE / "panel.parquet"
    df = con.execute(f"""
        with d as (select distinct permno from '{dsf}' where date < '2015-01-01'),
        l as (select permno, max(eom) as dernier_mois,
                     arg_max(ticker, case when ticker is null then null else eom end) as ticker
              from '{pan}' group by 1)
        select d.permno, l.ticker, l.dernier_mois from d left join l using (permno) order by d.permno
    """).df()
    df["vivant_2026"] = df["dernier_mois"] >= pd.Timestamp("2026-06-30")
    df["groupe"] = "vivant_2026"
    morts = df[(~df["vivant_2026"]) & df["ticker"].notna()]
    ech = morts.sample(n=min(150, len(morts)), random_state=20261024).index
    df.loc[ech, "groupe"] = "echantillon_radiees"
    df.loc[(~df["vivant_2026"]) & ~df.index.isin(ech), "groupe"] = "non_demande"
    return df


def main() -> int:
    action = sys.argv[1] if len(sys.argv) > 1 else "candidats"
    Y.DOSSIER.mkdir(parents=True, exist_ok=True)
    if action == "candidats" or not LISTE.exists():
        c = candidats()
        c.to_csv(LISTE, index=False)
        print(c["groupe"].value_counts().to_string())
        if action == "candidats":
            return 0
    c = pd.read_csv(LISTE)
    a_faire = c[c["groupe"].isin(["vivant_2026", "echantillon_radiees"]) & c["ticker"].notna()]
    n = 0
    liste = list(a_faire["ticker"].drop_duplicates())
    if "--inverse" in sys.argv:        # second processus en parallèle, parcourt la liste par l'autre bout
        liste = liste[::-1]
    for tk in liste:
        for s in Y.symbole_yahoo(tk):
            deja = Y.fichier_brut(s).exists()
            Y.telecharger(s)
            n += 0 if deja else 1
            if Y.lire(s) is not None:
                break
        if n and n % 100 == 0:
            print(f"{n} requêtes", flush=True)
    print(f"fini : {n} requêtes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
