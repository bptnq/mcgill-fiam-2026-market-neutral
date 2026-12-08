"""Rendus F04 et f-132 à partir de leurs prévisions et du moteur à tranches F04."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import f04 as F4
from . import positions as PO
from . import rapport as RP
from . import ridge_moyenne as RM
from . import moteur_rythmes as MR
from . import plafond_f271 as PL
from . import skfolio_f132 as SK

PERIODES = ("v1718", "v1920", "test")
EXCLURE_RADIES_F271 = True  # correction du gel ; False reproduit la simulation T71
DEPUIS_CONFIG = "config"    # plafond sectoriel de f-271 lu dans config.PLAFOND_SECTEUR_F271


def previsions(modele: str, periode: str, force: bool = False) -> pd.DataFrame:
    """Lit ou calcule les prévisions propres au modèle, sans changer leur calendrier."""
    if modele == "F04":
        return F4.predictions(periode)
    if modele == "f-132":
        return RM.previsions(periode, "f-132_estimations", force=force)
    if modele == "f-271":
        return RM.previsions(periode, "f-132_estimations", force=force)
    raise ValueError(modele)


def preparer(modele: str, periode: str, force: bool = False) -> dict:
    """Prépare les mêmes contextes et rendements que les dossiers T56 et T62."""
    return B.preparer(previsions(modele, periode, force), "ridge", debut=F4.PERIODES[periode][0])


def parametres_271() -> tuple[C.ParamsPortefeuille, dict]:
    """Paramètres gelés de F04 à 271 lignes et options ; refuse un fichier qui ne décrit pas les trois tranches."""
    pp, options = F4.charger_parametres(C.PARAMETRES_F04_271)
    if options["famille"] != "equilibre" or options["tranches"] != F4.TRANCHES or not options["rendement_total"]:
        raise ValueError("les paramètres F04 à 271 lignes ne décrivent pas les trois tranches au rendement total")
    return pp, options


def params_f271(plafond: float | None | str = DEPUIS_CONFIG,
                beta_vise: float | str = DEPUIS_CONFIG,
                agent_risque: str | None = DEPUIS_CONFIG) -> C.ParamsPortefeuille:
    """Paramètres de f-271 : plafond sectoriel, bêta ex ante visé et couche de risque (config.py par défaut).

    Le bêta visé passe par la cible plafonnée de equipe : sans plafond (None), il vaut 0 et l'on retrouve f-271
    publié ; un bêta visé non nul sans plafond est refusé. La couche de risque (kit.agent_risque) demande elle aussi
    le plafond ; None, la valeur de config.AGENT_RISQUE_F271, garde le gel.
    """
    L = C.PLAFOND_SECTEUR_F271 if plafond == DEPUIS_CONFIG else plafond
    if L is not None and not 0 < L < 1:
        raise ValueError(f"plafond sectoriel hors de ]0, 1[ : {L}")
    if beta_vise == DEPUIS_CONFIG:
        b = 0.0 if L is None else float(C.BETA_VISE_F271 or 0.0)
    else:
        b = float(beta_vise or 0.0)
    if L is None and b != 0.0:
        raise ValueError("le bêta ex ante visé demande le plafond sectoriel (cible plafonnée de kit.contraintes_finale)")
    if abs(b) >= C.TOLERANCE_NEUTRALITE:
        raise ValueError(f"bêta visé {b} hors de la tolérance de neutralité {C.TOLERANCE_NEUTRALITE}")
    a = C.AGENT_RISQUE_F271 if agent_risque == DEPUIS_CONFIG else agent_risque
    if a is not None and L is None:
        raise ValueError("la couche de risque demande le plafond sectoriel (cible plafonnée de kit.contraintes_finale)")
    return replace(parametres_271()[0], plafond_secteur=L, beta_vise=b, agent_risque=a)


def simuler(modele: str, periode: str, force: bool = False, lignes: list | None = None,
            exclure_radies: bool | None = None,
            plafond: float | None | str = DEPUIS_CONFIG,
            beta_vise: float | str = DEPUIS_CONFIG,
            agent_risque: str | None = DEPUIS_CONFIG) -> tuple[dict, object, dict]:
    """Applique les paramètres gelés, les coûts et les trois tranches équilibrées.

    f-271 : `plafond` (fraction de la VL) borne l'exposition nette de chaque secteur GICS et `beta_vise` fixe le bêta
    ex ante du livre (kit.plafond_f271) ; plafond None garde le chemin du gel publié, sans plafond ni bêta visé. T71
    (exclure_radies=False) se rejoue sans plafond.
    """
    pp, options = parametres_271()
    if modele == "f-271":
        corriger = EXCLURE_RADIES_F271 if exclure_radies is None else exclure_radies
        pp = params_f271(plafond, beta_vise, agent_risque)
        if not corriger and PL.plafond(pp) is not None:
            raise ValueError("T71 (exclure_radies=False) se rejoue sans plafond : passer plafond=None")
    prep = preparer(modele, periode, force)
    if modele == "f-271":
        livre = SK.avec_crochet({**prep, "exclure_radies": corriger}, SK.BUDGET, pp, [])
        if PL.plafond(pp) is not None:
            relevees = lignes if lignes is not None else []
            livre, poches, obj = PL.poches(periode, livre, pp, SK.cibler_avec_repli([]))
            res = MR.simuler(livre, poches, pp, C.ParamsCouts(), nom=SK.BUDGET,
                             fin=F4.PERIODES[periode][1], rendement_total=True, lignes=relevees)
            res["dates"] = livre["dates"]
            res["controle_plafond"] = PL.controler_livres(res, livre, relevees, obj)
            res["agent_risque"] = obj.couche          # None sans couche ; sinon journal des décisions
            return res, obj, livre
        poches, obj = SK.poches(periode, livre, SK.cibler_avec_repli([]))
        res = MR.simuler(livre, poches, pp, C.ParamsCouts(), nom=SK.BUDGET,
                         fin=F4.PERIODES[periode][1], rendement_total=True, lignes=lignes)
        res["dates"] = livre["dates"]
        reference = SK.serie(periode, SK.BUDGET)["jour"]
        if not corriger and not np.array_equal(res["jour"]["nav"].to_numpy(), reference["nav"].to_numpy()):
            raise AssertionError(f"f-271 {periode} : écart de VL avec T71")
        return res, obj, livre
    res, obj = F4.simuler(options["famille"], options["rendement_total"], periode, prep,
                          pp=pp, pc=C.ParamsCouts(), nom=modele, lignes=lignes)
    return res, obj, prep


def positions_executees(res: dict, prep: dict, lignes: list) -> tuple[pd.DataFrame, dict]:
    """Livre tenu après chaque tranche programmée, garde-fous de la séance inclus."""
    livres = F4.livres_quotidiens(lignes, len(prep["permnos"]))
    morceaux = []
    for f in res["formations"]:
        date = pd.Timestamp(f["date"])
        t = int(np.searchsorted(prep["dates"], date))
        w = livres[t]
        # Le moteur a contrôlé chaque tranche avec la capitalisation de sa dernière formation.
        K.verifier_livre(w, np.full(len(w), np.inf), date)
        j = np.flatnonzero(w)
        morceaux.append(pd.DataFrame({"date": date, "permno": prep["permnos"][j], "poids": w[j]}))
    return pd.concat(morceaux, ignore_index=True), livres


def ecrire_arcana(pos: pd.DataFrame, dossier: Path) -> None:
    """Écrit le format Arcana du jury, partagé en années si le fichier dépasse 1 Mo."""
    from . import jury as JU

    JU.ecrire_positions(pos, dossier, "positions_arcana_dollars")
    pos[pos["Date"] == pos["Date"].max()].to_csv(dossier / "positions_arcana_derniere.csv", index=False)


def positions_arcana_simples(pos: pd.DataFrame) -> pd.DataFrame:
    """Même table date, ticker, nom, permno, poids que le rendu F03."""
    ids = PO.identifiants(pos["date"])[["date", "permno", "ticker", "company_name"]]
    t = pos.merge(ids, on=["date", "permno"], how="left", validate="many_to_one")
    t["ticker"] = t["ticker"].fillna(t["permno"].astype(str))
    t["company_name"] = t["company_name"].fillna("")
    t["date"] = t["date"].dt.strftime("%Y-%m-%d")
    return t[["date", "ticker", "company_name", "permno", "poids"]].rename(columns={"poids": "weight"})


def upload_arcana(pos: pd.DataFrame, res: dict, prep: dict, livres: dict) -> pd.DataFrame:
    """Montants entiers des deux jambes à chaque formation, contrôlés contre le livre simulé."""
    t = pos[["Date", "Ticker", "Market Value (USD)"]].rename(columns={"Market Value (USD)": "Net Invested"}).copy()
    t["Ticker"] = t["Ticker"].astype(str) + " US"
    t["Net Invested"] = t["Net Invested"].astype("int64")
    t["Asset Class"] = "Equity"
    for date, g in t.groupby("Date"):
        w = livres[int(np.searchsorted(prep["dates"], pd.Timestamp(date)))]
        nav = float(res["jour"].loc[date, "nav"])
        for signe in (1, -1):
            dollars = g.loc[g["Net Invested"] * signe > 0, "Net Invested"].sum()
            attendu = w[w * signe > 0].sum() * nav
            if abs(dollars - attendu) > len(g) / 2 + 1:
                raise AssertionError(f"Arcana {date} : jambe {signe} différente du livre simulé")
    return t[["Date", "Ticker", "Net Invested", "Asset Class"]]


def tout(modele: str, sortie=None, force: bool = False) -> pd.DataFrame:
    """Rejoue les trois périodes et écrit le rendu du modèle dans un dossier propre."""
    if modele not in ("F04", "f-132", "f-271"):
        raise ValueError(modele)
    dossier = Path(sortie) if sortie is not None else C.SORTIES / ("rendu_f04" if modele == "F04" else f"rendu_{modele.replace('-', '')}")
    dossier.mkdir(parents=True, exist_ok=True)
    mesures, plafond = [], {}
    for periode in PERIODES:
        lignes = [] if periode == "test" else None
        res, obj, prep = simuler(modele, periode, force, lignes)
        jour = res["jour"]
        if "controle_plafond" in res:
            plafond[periode] = res["controle_plafond"]
        mesures.append({"periode": periode, "modele": modele, "IR_net": RP.stats_serie(jour["r_net"], jour)["ir"],
                        "valeur_finale_Md$": float(jour["nav"].iloc[-1] / 1e9), **F4.mesurer(res, obj)})
        jour.to_csv(dossier / f"serie_{periode}.csv", date_format="%Y-%m-%d", float_format="%.17g")
        if periode != "test":
            continue
        pos, livres = positions_executees(res, prep, lignes)
        pos.to_csv(dossier / "positions_brutes.csv", index=False)
        PO.ecrire_positions(pos, dossier / "positions.csv")
        from . import jury as JU

        positions_arcana_simples(pos).to_csv(dossier / "positions_arcana.csv", index=False)
        fin_cycles = F4.positions_arcana(res, prep, livres)
        ecrire_arcana(fin_cycles, dossier)
        if modele == "f-271":
            upload = upload_arcana(fin_cycles, res, prep, livres)
            reference = pd.read_csv(C.SORTIES / "rendu_f132" / "arcana_upload_f132.csv")
            if set(upload["Date"]) != set(reference["Date"]) or upload["Date"].nunique() != 68:
                raise AssertionError("Arcana f-271 : dates de formation différentes de f-132")
            upload.to_csv(dossier / "arcana_upload_f271.csv", index=False)
    table = pd.DataFrame(mesures)
    table.to_csv(dossier / "mesures.csv", index=False)
    controle = dossier / "controle_plafond.json"
    if plafond:
        controle.write_text(json.dumps(plafond, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    elif controle.exists():
        controle.unlink()              # rendu sans plafond : pas de contrôle sectoriel périmé à côté
    return table
