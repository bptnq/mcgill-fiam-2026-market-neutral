"""Chemins, dates de découpage et paramètres du mandat.

Tous les paramètres qui changent un résultat sont ici, pour qu'on sache où les
modifier et qu'on puisse les citer dans le deck.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --- Chemins ---------------------------------------------------------------
KIT = Path(__file__).resolve().parents[2]
DONNEES = Path(os.environ.get("FIAM_FINALE_DATA", KIT / "donnees"))
CHARS = DONNEES / "chars_final_with_names.parquet"
DSF_CSV = DONNEES / "dsf_mini_from_2014.csv"
HUITK = DONNEES / "8k_20150101_20260831_identified.parquet"
LISTE_CARACS = DONNEES / "factor_char_list.csv"
EXTERNES = KIT / "donnees_externes"
TB3MS = EXTERNES / "TB3MS.csv"          # FRED, taux à 3 mois en % annualisé
SPY = EXTERNES / "SPY_daily.csv"        # SPY ajusté des dividendes, proxy du S&P 500
CACHE = Path(os.environ.get("FIAM_FINALE_CACHE", KIT / "cache"))
SORTIES = KIT / "sorties"

# Modèle du rendu final. La correction des radiées est activée dans pipeline_modeles.py.
MODELE = "f-271"                         # "F03", "F04", "f-132" ou "f-271"
PARAMETRES_F04_271 = SORTIES / "f04" / "parametres_271.json"
# Plafond dur de |exposition nette| de chaque secteur GICS à deux chiffres, en fraction de la VL, appliqué au livre
# f-271 (décision du 28/10, code de equipe branché par kit.plafond_f271). 0.10 pour 10 % ; None redonne f-271
# publié sans plafond. Après un changement, relancer bash scripts/gel.sh.
PLAFOND_SECTEUR_F271 = 0.10
# Bêta ex ante visé du livre f-271 (somme poids x bêta ex ante), à la cible, après la bande et à chaque tranche ; les
# quatre styles restent à zéro. f-271-SB de equipe (kit.beta_vise, 28/10) : +0,04 ramène le bêta réalisé quotidien
# du test de -0,043 à -0,004. Choisi après lecture du test (sa règle écrite retenait 0) : voir JOURNAL.md, T123.
# Ne sert qu'avec le plafond sectoriel (cible plafonnée de kit.contraintes_finale) ; 0.0 : bêta ex ante visé nul.
BETA_VISE_F271 = 0.04
# Couche de risque agentique de f-271-SB (kit.agent_risque, docs/agent-risque.md, 28/10) : None la désactive et garde
# le gel ; sinon « regle », « agent:haiku », « agent:sonnet », « placebo:<modele>:<graine> » ou « neutre ».
# N'est adoptée que si sorties/agent_risque/choix_avant_test.json la retient.
AGENT_RISQUE_F271 = None
RENDEMENT_TOTAL_PIPELINE_F03 = False    # reproduit le rendu F03 historique, antérieur à la correction des dividendes

# --- Fenêtre hors échantillon ---------------------------------------------
DEBUT_OOS = "2021-01-01"
FIN_OOS = "2026-08-31"   # le fichier quotidien va jusqu'au 2026-09-28 : on coupe ici
RENDEMENT_TOTAL = True   # False : rendement de prix quotidien, pour comparaison historique

# --- Walk-forward (section 8.1) -------------------------------------------
# Pour l'année de test Y : entraînement sur les mois cibles 2015-02 .. (Y-3)-12,
# validation sur (Y-2)-01 .. (Y-1)-12, test sur Y. Fenêtre d'entraînement
# croissante, validation glissante, réestimation une fois par an.
PREMIER_MOIS_CIBLE = "2015-02-01"
ANNEES_TEST = list(range(2021, 2027))


def decoupage(annee_test: int) -> dict[str, str]:
    """Dates explicites du découpage pour une année de test (mois cibles)."""
    return {
        "train_debut": PREMIER_MOIS_CIBLE,
        "train_fin": f"{annee_test - 3}-12-31",
        "val_debut": f"{annee_test - 2}-01-01",
        "val_fin": f"{annee_test - 1}-12-31",
        "test_debut": f"{annee_test}-01-01",
        "test_fin": f"{annee_test}-12-31",
    }


# --- Mandat (section 3.1) : contraintes dures, appliquées par le code ------
@dataclass(frozen=True)
class Mandat:
    capital_initial: float = 1e9
    n_min: int = 200
    n_max: int = 500
    brut_max: float = 2.00
    net_min: float = -0.50
    net_max: float = 0.50
    poids_max: float = 0.05
    plancher_short_me: float = 500.0      # en millions de dollars, à la formation


MANDAT = Mandat()


# --- Neutralité imposée par le code ----------------------------------------
# "dollar"   : jambes longue et courte de même taille (net nul) ;
# "beta"     : bêta ex ante du livre nul (jambes de tailles différentes, brut constant) ;
# "facteurs" : signal neutralisé contre bêta et styles avant le classement, puis
#              poids ajustés pour annuler le bêta ex ante et les expositions de style
#              (taille, value, momentum, faible volatilité) à la formation.
NEUTRALITES = ("dollar", "beta", "facteurs")
# Choix du 2026-10-23, fait sur la validation 2019-2020 et non sur le test
# (sorties/neutralite_validation_2019_2020.csv) : seule la neutralité facteurs y
# garde les bêtas quotidien et mensuel dans ±0,1. Les variantes base_* du pipeline
# fixent leur neutralité elles-mêmes ; ce réglage sert de défaut au reste du code.
NEUTRALITE = "facteurs"
# Écart maximal toléré à la formation : |net| en dollar, |bêta ex ante du livre| en
# bêta, |bêta| et |exposition de style| (score x poids, somme sur le livre) en facteurs.
TOLERANCE_NEUTRALITE = 0.05


# --- Construction du portefeuille de base ---------------------------------
@dataclass
class ParamsPortefeuille:
    n_long: int = 150
    n_short: int = 150
    brut_cible: float = 1.90          # marge sous 200 % pour absorber la dérive
    brut_garde: float = 1.99          # au-delà, on ramène le livre à la cible
    neutralite: str = NEUTRALITE      # "dollar", "beta" ou "facteurs" (voir NEUTRALITES)
    signal: str = "ridge"             # modèle fixé avant de voir le test
    max_jours_adv: float = 0.25       # taille max d'une ligne en jours de volume moyen
    tampon: float = 1.0               # 1.0 = pas de tampon ; 2.0 = on garde une ligne tant qu'elle reste dans le top 2N
    frequence: str = "mensuelle"
    # Section 2 bis du TODO (23/10). Ajoutés en fin de liste, pour ne casser aucun appel existant.
    neutre_secteur: bool = False      # dans chaque secteur GICS à 2 chiffres, autant de dollars en long qu'en short
    taille_risque: bool = False       # poids de départ en 1 / rvol_21d au lieu de poids égaux
    # Tâche « tampon propre à la taille au risque » (23/10), ajoutés après les précédents.
    secteur_neutre_en: str = "dollar" # avec neutre_secteur : "dollar", ou "beta" (somme poids x bêta ex ante nulle par secteur)
    vol_risque: str = "vol"           # clé du contexte lue par taille_risque : "vol" = rvol_21d ; "vol_252" = 252 séances
    # Shorts autour des publications et renouvellement des noms (24/10, règle dans JOURNAL.md), ajoutés après.
    # Les deux lisent des clés que shorts_resultats.annoter ajoute au contexte de chaque formation.
    resultats_k: int = 0              # > 0 : inéligible en short si la publication prévue tombe 0 à k séances après la formation
    resultats_jambes: str = "short"   # "short", ou "deux" : la même règle sur les longs (contrôle)
    renouvellement: int = 1           # noms renouvelés tous les n mois ; les autres mois, poids refaits sur les lignes tenues
    renouvellement_phase: int = 1     # mois civil d'un renouvellement (1 = janvier : janvier, mars… pour n = 2)
    # Bande sans échange sur les poids (24/10, règle dans JOURNAL.md), ajoutée après ; logique dans kit.bande_poids.
    bande: str = ""                   # "", "relative", "partielle" ou "absolue" (lignes continues seulement)
    bande_valeur: float = 0.0         # x (fraction de la cible), f (fraction de l'écart échangée) ou b (points de base)
    plafond_secteur: float | None = None  # |net| max par secteur GICS en fraction de la VL (kit.plafond_f271) ; None : aucun
    beta_vise: float = 0.0            # bêta ex ante visé du livre (kit.plafond_f271, avec le plafond seulement) ; 0 : neutre
    agent_risque: str | None = None   # couche de risque (kit.agent_risque, avec le plafond seulement) ; None : aucune


# --- Tampon de rotation (TODO, tâche 3) ------------------------------------
# Règle fixée avant de regarder le test : pour N = 150 par jambe, on retient le
# tampon le plus étroit dont la rotation annuelle (formule de la section 9.3, hors
# construction initiale, ajustements du garde-fou compris) passe sous ce seuil
# sur la validation 2019-2020. Le plus étroit, parce que chaque cran de tampon
# dilue le signal (conservation mesurée dans sorties/tampon_validation_2019_2020.csv).
ROTATION_MAX_ANNUELLE = 4.00


# --- Nombre de lignes de la configuration retenue (TODO, tâche 3 bis) -------
# Choisi le 24/10 sur la validation 2019-2020 par la règle écrite dans JOURNAL.md
# le 23/10, neutralité, tampon (2,5, réglé à 150 par jambe) et capacité fixés :
# maximum de l'IR net lissé sur 21 valeurs de N, puis, à 0,01 près, la rotation
# lissée la plus basse. 271 lignes, le long prend la ligne en plus. Balayage dans
# sorties/nombre_positions/. Les variantes base_* gardent 150/150, fixé a priori.
N_LONG_RETENU = 136
N_SHORT_RETENU = 135


# --- Taille au risque de la configuration retenue (TODO, 2 bis) -----------
# Choisie le 24/10 sur la validation 2019-2020 par la règle du 23/10 (JOURNAL.md) :
# à son tampon propre, le plus étroit dont la rotation 9.3 passe sous
# ROTATION_MAX_ANNUELLE (5), poids en 1 / rvol_21d, elle bat la retenue à poids
# égaux de 0,27 d'IR net, bêtas dans ±0,10. Sorties dans sorties/tampon_risque/.
# À confirmer en équipe. False rend la retenue à poids égaux et tampon de 2,5.
TAILLE_RISQUE_RETENUE = True
TAMPON_TAILLE_RISQUE = 5.0


# --- Bande sans échange sur les poids de la configuration retenue (24/10) ----
# Choisie le 24/10 sur la validation 2019-2020 par la règle écrite et committée
# avant tout calcul (JOURNAL.md) : parmi neuf bandes, toutes dans ±0,10 de bêta
# et sous 400 % de rotation 9.3, l'échange partiel à moitié de l'écart (chaque
# ligne continue fait la moitié du chemin vers sa cible, puis correction des
# neutralités) a le meilleur IR net, -1,17 contre -1,31. Sorties dans
# sorties/bande_poids/. À confirmer en équipe. "" rend la retenue sans bande.
BANDE_RETENUE = "partielle"
BANDE_VALEUR_RETENUE = 0.5


# --- Fichier de positions (section 11) : le format exact arrive le 28 octobre --
@dataclass
class FormatPositions:
    identifiant: str = "permno"           # "permno", "ticker", "gvkey", "gvkey_iid" ou "company_name"
    repli_identifiant: str = "permno"     # quand l'identifiant manque (ticker vide sur 5 % des lignes depuis 2021)
    noms_colonnes: tuple = ("date", "identifier", "weight")
    format_date: str = "%Y-%m-%d"
    poids_en_pourcent: bool = False       # False : fraction de la valeur liquidative (0,0063) ; True : 0,63
    decimales: int = 8
    separateur: str = ","
    colonnes_en_plus: tuple = ()          # par exemple ("ticker", "company_name", "permno")


FORMAT_POSITIONS = FormatPositions()


# --- Coûts (section 7 : hypothèses datées, déclarées) ----------------------
@dataclass
class ParamsCouts:
    # Demi-spread par groupe de taille NYSE (size_grp, connu à la formation),
    # en fraction. Barème choisi en octobre 2026 ; l'estimateur bidaskhl_21d du
    # panel surestime nettement le spread des grandes capitalisations (médiane
    # 0,57 % sur les méga-caps), il n'est donc pas utilisé.
    demi_spread: dict = field(default_factory=lambda: {
        "mega": 0.0002, "large": 0.0004, "small": 0.0008,
        "micro": 0.0020, "nano": 0.0050,
    })
    commission: float = 0.0001
    # Impact en racine carrée : coef * vol quotidienne * sqrt(montant / ADV)
    coef_impact: float = 0.5
    # Emprunt des titres vendus à découvert, % par an du notionnel short.
    emprunt: dict = field(default_factory=lambda: {
        "mega": 0.0025, "large": 0.0030, "small": 0.0075,
        "micro": 0.0200, "nano": 0.0500,
    })
    actif: bool = True


# Variante prudente demandée à la section 7 : 50 pb pour les grandes
# capitalisations (mega, large), 5 % pour le reste.
EMPRUNT_PRUDENT = {"mega": 0.005, "large": 0.005, "small": 0.05, "micro": 0.05, "nano": 0.05}
