"""Étape 3, lecture : postes comptables tirés des faits XBRL d'EDGAR, tels que déposés (jamais une valeur restatée).

Source : `companyfacts.zip` (SEC, lecture seule dans le cache EDGAR de main). Chaque fait XBRL porte la période
(début, fin), la valeur, le dépôt (accession, formulaire, date de dépôt). Une période reparaît dans les dépôts
suivants (comparatifs), parfois restatée : on garde la valeur du PREMIER dépôt qui l'a publiée, et sa date de dépôt.

Les postes reprennent les noms de Compustat utilisés par JKP (`docs/historique/jkp/accounting_chars.sas`). Chaque
poste a une liste ordonnée de concepts US-GAAP : pour une période, le premier concept de la liste qui a une valeur
l'emporte. Les correspondances sont les nôtres ; la validation contre le panel officiel dira lesquelles tiennent.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

from .. import config as C
from . import lien as L

TRAVAIL = C.EXTERNES / "historique" / "xbrl"
FAITS = TRAVAIL / "faits_postes.parquet"
FORMES = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "10-KT/A", "10-QT/A"}

FLUX = {
    "sale": ["Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax",
             "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "SalesRevenueServicesNet",
             "RevenuesNetOfInterestExpense"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices",
             "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization"],
    "gp": ["GrossProfit"],
    "xsga": ["SellingGeneralAndAdministrativeExpense"],
    "xrd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "dp": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "Depreciation"],
    "oiadp": ["OperatingIncomeLoss"],
    "xint": ["InterestExpense", "InterestExpenseDebt"],
    "pi": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
           "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
           "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"],
    "txt": ["IncomeTaxExpenseBenefit"],
    "ib": ["IncomeLossFromContinuingOperations", "IncomeLossFromContinuingOperationsAttributableToParent"],
    "ni": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "oancf": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capx": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "dv": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock", "DividendsCommonStockCash", "Dividends"],
    "prstkc": ["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"],
    "sstk": ["ProceedsFromIssuanceOfCommonStock", "ProceedsFromIssuanceOrSaleOfEquity"],
    "dltis": ["ProceedsFromIssuanceOfLongTermDebt"],
    "dltr": ["RepaymentsOfLongTermDebt"],
    "dlcch": ["ProceedsFromRepaymentsOfShortTermDebt"],
    "fincf": ["NetCashProvidedByUsedInFinancingActivities"],
}
STOCKS = {
    "at": ["Assets"],
    "lt": ["Liabilities"],
    "lse": ["LiabilitiesAndStockholdersEquity"],
    "seq": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "seq_nci": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "pstk": ["PreferredStockValue", "PreferredStockValueOutstanding"],
    "txditc": ["DeferredTaxLiabilitiesNoncurrent", "DeferredIncomeTaxLiabilitiesNet"],
    "che": ["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalentsAtCarryingValue", "Cash"],
    "ivst": ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent"],
    "ivao": ["LongTermInvestments", "MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesNoncurrent"],
    "act": ["AssetsCurrent"],
    "lct": ["LiabilitiesCurrent"],
    "invt": ["InventoryNet"],
    "rect": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent", "AccountsNotesAndLoansReceivableNetCurrent"],
    "ppent": ["PropertyPlantAndEquipmentNet"],
    "ppegt": ["PropertyPlantAndEquipmentGross"],
    "intan_x": ["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"],
    "gdwl": ["Goodwill"],
    "ao": ["OtherAssetsNoncurrent"],
    "lo": ["OtherLiabilitiesNoncurrent"],
    "dltt": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtNoncurrentAndCapitalLeaseObligations",
             "LongTermNotesPayable", "SeniorLongTermNotes", "OtherLongTermDebtNoncurrent", "LongTermLineOfCredit",
             "ConvertibleNotesPayable", "SecuredLongTermDebt", "UnsecuredLongTermDebt"],
    "dlc": ["DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent", "LongTermDebtCurrent",
            "NotesPayableCurrent", "LinesOfCreditCurrent", "ConvertibleNotesPayableCurrent"],
    "stb": ["ShortTermBorrowings", "CommercialPaper"],
    "dtot": ["LongTermDebt", "DebtInstrumentCarryingAmount", "DebtAndCapitalLeaseObligations"],
    "ap": ["AccountsPayableCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"],
    "txp": ["TaxesPayableCurrent", "AccruedIncomeTaxesCurrent"],
    "mib": ["MinorityInterest"],
    "aco": ["OtherAssetsCurrent", "PrepaidExpenseAndOtherAssetsCurrent"],
    "lco": ["OtherLiabilitiesCurrent", "AccruedLiabilitiesCurrent"],
    "re": ["RetainedEarningsAccumulatedDeficit"],
}
CONCEPTS = {c for v in list(FLUX.values()) + list(STOCKS.values()) for c in v}


def _lire_cik(d: dict) -> list[tuple]:
    out = []
    ug = d.get("facts", {}).get("us-gaap", {})
    for c in CONCEPTS:
        x = ug.get(c)
        if not x:
            continue
        for e in x.get("units", {}).get("USD", []):
            if e.get("form") not in FORMES:
                continue
            out.append((c, e.get("start"), e["end"], float(e["val"]), e["accn"], e["form"], e["filed"]))
    return out


def lire(force: bool = False) -> pd.DataFrame:
    """Faits utiles des CIK reliés à un permno, premier dépôt de chaque (concept, période)."""
    if FAITS.exists() and not force:
        return pd.read_parquet(FAITS)
    ciks = set(L.lien_permno_cik()["cik"].dropna().astype(int))
    z = zipfile.ZipFile(L.EDGAR / "companyfacts.zip")
    morceaux = []
    for info in z.infolist():
        try:
            cik = int(info.filename[3:13])
        except ValueError:
            continue
        if cik not in ciks:
            continue
        lignes = _lire_cik(json.loads(z.read(info)))
        if lignes:
            f = pd.DataFrame(lignes, columns=["concept", "debut", "fin", "valeur", "accn", "form", "depose"])
            f["cik"] = cik
            morceaux.append(f)
    f = pd.concat(morceaux, ignore_index=True)
    for c in ("debut", "fin", "depose"):
        f[c] = pd.to_datetime(f[c])
    f = f.sort_values(["cik", "concept", "debut", "fin", "depose"]).drop_duplicates(["cik", "concept", "debut", "fin"], keep="first")
    f["concept"] = f["concept"].astype("category")
    f["form"] = f["form"].astype("category")
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FAITS, index=False)
    return f
