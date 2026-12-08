"""Construction du livre à une date de formation : prévisions -> poids cibles.

Séparé du calcul des coûts (couts.py) et de la simulation (backtest.py),
comme le demande la section 8.1 (point 4).

Règle fixe de la base :
1. univers long : tout titre qui a un signal, a coté le jour de la formation et
   passe le filtre de capacité ; univers short : idem, plus une capitalisation
   ≥ 500 M$ à la formation ;
2. les n_long meilleurs signaux en long, les n_short plus faibles en short ;
   avec un tampon > 1, une ligne déjà tenue reste tant qu'elle est dans le
   top tampon x n de sa jambe ;
3. poids égaux dans chaque jambe, puis neutralité (config.NEUTRALITE) :
   dollar, bêta ex ante, ou facteurs (signal neutralisé avant le classement,
   poids ajustés pour annuler bêta et styles à la formation) ;
4. plafond par ligne : min(5 % du capital, max_jours_adv x volume moyen) ;
   options (section 2 bis du TODO) : neutre_secteur, signal classé dans son
   secteur GICS puis autant de dollars en long qu'en short dans chaque secteur ;
   taille_risque, poids de départ en 1 / rvol_21d au lieu de poids égaux ;
   secteur_neutre_en="beta", somme poids x bêta ex ante nulle par secteur, net libre
   dans les bornes ; vol_risque, la volatilité lue par la taille au risque ;
   resultats_k (24/10), pas de short dont la publication prévue tombe dans les k séances qui suivent la
   formation ; renouvellement, noms renouvelés tous les n mois, poids refaits chaque mois sur les lignes tenues ;
   bande (24/10), une ligne continue dont la cible bouge peu garde son poids, ou ne fait qu'une partie du chemin,
   puis une correction minimale rend au livre les contraintes de la cible (voir kit.bande_poids) ;
   ctx["choix_jambes"] (24/10), absent par défaut : une étude remplace le choix des noms (voir kit.jambe_short) ;
   ctx["poids_depart"] (24/10), absent par défaut : une étude remplace les poids de départ (voir kit.paquet_signaux) ;
   ctx["cibles"] (24/10), absent par défaut : une étude remplace toute la construction (voir kit.optimisation) ;
5. contrôle des contraintes dures par controles.verifier_livre.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from . import config as C


def plafonner(poids: np.ndarray, plafond: np.ndarray, total: float, iterations: int = 50) -> np.ndarray:
    """Répartit `total` sur les lignes au prorata de `poids` sans dépasser `plafond`.

    Remplissage itératif : ce qui dépasse est redistribué aux lignes non saturées.
    Si la jambe ne peut pas absorber `total`, elle reste sous la cible (le brut
    baisse) plutôt que de violer un plafond.
    """
    w = np.zeros_like(poids, dtype=np.float64)
    libre = poids > 0
    reste = total
    for _ in range(iterations):
        if reste <= 1e-12 or not libre.any():
            break
        part = poids * libre
        w_add = reste * part / part.sum()
        nouveau = w + w_add
        sature = nouveau >= plafond - 1e-15
        nouveau = np.minimum(nouveau, plafond)
        reste = total - nouveau.sum()
        w = nouveau
        libre = libre & ~sature
    return w


def choisir_jambe(signal, eligible, deja, n, tampon, sens):
    """Indices retenus pour une jambe. sens=+1 : plus forts signaux ; -1 : plus faibles."""
    idx = np.where(eligible)[0]
    if len(idx) == 0:
        return idx
    ordre = idx[np.argsort(-sens * signal[idx], kind="stable")]
    if tampon <= 1.0:
        return ordre[:n]
    rang = np.empty(len(ordre), dtype=np.int64)
    rang[:] = np.arange(len(ordre))
    position = dict(zip(ordre.tolist(), rang.tolist()))
    gardes = [j for j in np.where(deja)[0].tolist() if j in position and position[j] < tampon * n]
    gardes = sorted(gardes, key=lambda j: position[j])[:n]
    pris = set(gardes)
    for j in ordre.tolist():
        if len(pris) >= n:
            break
        pris.add(j)
    return np.array(sorted(pris, key=lambda j: position[j]), dtype=np.int64)


def code_secteur(gics) -> np.ndarray:
    """Secteur GICS à 2 chiffres (10 à 60) depuis le code à 8 chiffres ; 0 quand il manque."""
    out = np.zeros(len(gics), dtype=np.int16)
    for i, g in enumerate(gics):
        if isinstance(g, str) and len(g) >= 2 and g[:2].isdigit():
            out[i] = int(g[:2])
    return out


def indicatrices_secteur(sect: np.ndarray) -> np.ndarray:
    """Une colonne 0/1 par secteur présent."""
    return (sect[:, None] == np.unique(sect)[None, :]).astype(np.float64)


def neutraliser_signal(s: np.ndarray, ctx: dict, styles: bool = True, secteur: bool = False) -> np.ndarray:
    """Résidu du signal après régression en coupe sur le bêta ex ante et les styles (univers de la formation).

    secteur=True ajoute une indicatrice par secteur : le signal est alors classé dans son secteur.
    """
    U = ctx["univers"] & ~np.isnan(s)
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    blocs = [b[U][:, None], ctx["styles"][U]] if styles else []
    if secteur:
        blocs.append(indicatrices_secteur(ctx["secteur"][U]))
    else:
        blocs.insert(0, np.ones((U.sum(), 1)))
    X = np.column_stack(blocs)
    coef, *_ = np.linalg.lstsq(X, s[U], rcond=None)
    out = np.full(len(s), np.nan)
    out[U] = s[U] - X @ coef
    return out


def completer_secteurs(longs, shorts, sect, s, elig_long, elig_short):
    """Donne aux deux jambes chaque secteur que l'une seule contient, quand l'autre a un candidat éligible.

    La ligne remplacée est la plus faible de sa jambe parmi les secteurs qui y ont au moins deux lignes.
    Renvoie aussi le nombre de secteurs restés d'un seul côté (aucun candidat).
    """
    longs, shorts = list(longs), list(shorts)
    seuls = 0
    for _ in range(2 * 12):
        sl, ss = set(sect[longs].tolist()), set(sect[shorts].tolist())
        manque = sorted((sl - ss) | (ss - sl))
        change = False
        for g in manque:
            court = g in sl                       # le secteur manque dans la jambe courte
            jambe, autre = (shorts, longs) if court else (longs, shorts)
            elig = (elig_short if court else elig_long) & (sect == g)
            elig[autre] = False
            elig[jambe] = False
            if not elig.any():
                continue
            cand = np.where(elig)[0]
            nouveau = cand[np.argmin(s[cand])] if court else cand[np.argmax(s[cand])]
            compte = {k: int((sect[jambe] == k).sum()) for k in set(sect[jambe].tolist())}
            sortables = [j for j in jambe if compte[sect[j]] >= 2]
            if not sortables:
                continue
            faible = max(sortables, key=lambda j: s[j]) if court else min(sortables, key=lambda j: s[j])
            jambe[jambe.index(faible)] = int(nouveau)
            change = True
        if not change:
            sl, ss = set(sect[longs].tolist()), set(sect[shorts].tolist())
            seuls = len((sl - ss) | (ss - sl))
            break
    return np.array(longs, dtype=np.int64), np.array(shorts, dtype=np.int64), seuls


def equilibrer_secteurs(w: np.ndarray, sect: np.ndarray, plafond: np.ndarray) -> np.ndarray:
    """Dans chaque secteur tenu des deux côtés, met longs et shorts au même montant, sans passer un plafond.

    Le montant visé est la moyenne des deux côtés (le brut ne bouge pas), réduit si une ligne
    agrandie toucherait son plafond. Chaque côté est mis à l'échelle en bloc, les rapports entre lignes restent.
    """
    w = w.copy()
    for g in np.unique(sect[w != 0]):
        lo, sh = (sect == g) & (w > 0), (sect == g) & (w < 0)
        L, S = w[lo].sum(), -w[sh].sum()
        if L <= 0 or S <= 0:
            continue
        k_l = np.min(plafond[lo] / w[lo])
        k_s = np.min(plafond[sh] / -w[sh])
        m_ = min((L + S) / 2, L * k_l, S * k_s)
        w[lo] *= m_ / L
        w[sh] *= m_ / S
    return w


def equilibrer_secteurs_beta(w: np.ndarray, sect: np.ndarray, b: np.ndarray, plafond: np.ndarray) -> np.ndarray:
    """Dans chaque secteur tenu des deux côtés, annule la somme poids x bêta, à brut du secteur constant.

    Les longs sont multipliés par a et les shorts par c, avec a x bêta long = c x bêta short et
    a x L + c x S = L + S ; les deux facteurs baissent ensemble si une ligne passerait son plafond.
    """
    w = w.copy()
    for g in np.unique(sect[w != 0]):
        lo, sh = (sect == g) & (w > 0), (sect == g) & (w < 0)
        L, S = w[lo].sum(), -w[sh].sum()
        BL, BS = w[lo] @ b[lo], -w[sh] @ b[sh]
        if L <= 0 or S <= 0 or BL <= 0 or BS <= 0:
            continue
        a = (L + S) * BS / (L * BS + S * BL)
        c = (L + S) * BL / (L * BS + S * BL)
        k = min(1.0, np.min(plafond[lo] / w[lo]) / a, np.min(plafond[sh] / -w[sh]) / c)
        w[lo] *= a * k
        w[sh] *= c * k
    return w


def jambes_beta(longs, shorts, b, plafond, brut, borne_net, iterations=5, base_l=None, base_s=None):
    """Poids des deux jambes à bêta ex ante nul, plafonds compris.

    Le brut reste à sa cible, sauf quand l'écart de bêta entre les jambes
    demanderait un net au-delà de `borne_net` : on garde alors le rapport des
    jambes (bêta nul) et on réduit les deux, donc le brut baisse ce mois-là.
    """
    base_l = np.ones(len(longs)) if base_l is None else base_l
    base_s = np.ones(len(shorts)) if base_s is None else base_s
    L = S = brut / 2
    for _ in range(iterations):
        wl = plafonner(base_l, plafond[longs], L)
        ws = plafonner(base_s, plafond[shorts], S)
        bl, bs = wl @ b[longs] / wl.sum(), ws @ b[shorts] / ws.sum()
        if bl <= 0 or bs <= 0:
            break
        L, S = brut * bs / (bl + bs), brut * bl / (bl + bs)
        if abs(L - S) > borne_net:
            L, S = L * borne_net / abs(L - S), S * borne_net / abs(L - S)
    return plafonner(base_l, plafond[longs], L), plafonner(base_s, plafond[shorts], S)


def ajuster_facteurs(w0: np.ndarray, A: np.ndarray, plafond: np.ndarray, brut: float,
                     plancher: float = 0.25, poids_contrainte: float = 1e3, vise: np.ndarray | None = None) -> np.ndarray:
    """Poids les plus proches de w0 qui annulent A @ w, à brut constant et sans changer de côté.

    Moindres carrés bornés : chaque ligne garde au moins `plancher` x son poids
    égal (le nombre de lignes ne bouge pas) et au plus son plafond.
    `vise` (facultatif, kit.expositions_arcana) : A @ w vaut `vise` au lieu de zéro ; absent, rien ne change.
    """
    sens = np.sign(w0)
    bas = np.where(sens > 0, plancher * np.abs(w0), -plafond)
    haut = np.where(sens > 0, plafond, -plancher * np.abs(w0))
    M = np.vstack([np.eye(len(w0)), poids_contrainte * A, poids_contrainte * sens[None, :]])
    cible_A = np.zeros(len(A)) if vise is None else poids_contrainte * np.asarray(vise, dtype=np.float64)
    d = np.concatenate([w0, cible_A, [poids_contrainte * brut]])
    return lsq_linear(M, d, bounds=(bas, haut), method="bvls").x


def exclure_publications(ctx: dict, pp, elig_long: np.ndarray, elig_short: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retire de l'éligibilité les titres dont la publication prévue tombe 0 à resultats_k séances après la formation.

    ctx["seances_avant_publication"] : séances entre la formation et la première séance de la prochaine
    publication prévue (date du même trimestre l'an dernier + 364 jours), NaN sans date prévue (titre non touché).
    """
    k = getattr(pp, "resultats_k", 0)
    if k <= 0:
        return elig_long, elig_short
    if "seances_avant_publication" not in ctx:
        raise ValueError("resultats_k > 0 : contexte sans seances_avant_publication (voir shorts_resultats.annoter)")
    jambes = getattr(pp, "resultats_jambes", "short")
    if jambes not in ("short", "deux"):
        raise ValueError(f"resultats_jambes inconnu : {jambes}")
    proche = np.nan_to_num(ctx["seances_avant_publication"], nan=np.inf) <= k
    return (elig_long & ~proche if jambes == "deux" else elig_long), elig_short & ~proche


def noms_figes(ctx: dict, pp, w_actuel: np.ndarray) -> bool:
    """Vrai un mois sans renouvellement des noms ; la première formation, sans ligne tenue, choisit toujours."""
    n = getattr(pp, "renouvellement", 1)
    if n <= 1 or not (w_actuel != 0).any():
        return False
    if "mois_formation" not in ctx:
        raise ValueError("renouvellement > 1 : contexte sans mois_formation (voir shorts_resultats.annoter)")
    return (int(ctx["mois_formation"]) - getattr(pp, "renouvellement_phase", 1)) % n != 0


def cibles(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT) -> tuple[np.ndarray, dict]:
    """Poids cibles en fraction de la valeur liquidative.

    ctx contient, alignés sur l'index global des titres : signal, me_formation,
    adv (dollars par jour), beta_ex_ante, cote (bool : a coté le jour de formation).
    """
    if "cibles" in ctx:
        # une étude (kit.optimisation) remplace toute la construction ; absent du contexte par défaut
        return ctx["cibles"](ctx, w_actuel, nav, pp, m)
    if pp.neutralite not in C.NEUTRALITES:
        raise ValueError(f"neutralité inconnue : {pp.neutralite}")
    secteur = getattr(pp, "neutre_secteur", False)
    risque = getattr(pp, "taille_risque", False)
    mode_secteur = getattr(pp, "secteur_neutre_en", "dollar")
    if mode_secteur not in ("dollar", "beta"):
        raise ValueError(f"neutralité secteur inconnue : {mode_secteur}")
    en_beta = secteur and mode_secteur == "beta"
    if pp.neutralite == "facteurs" or secteur:
        s = neutraliser_signal(ctx["signal"], ctx, styles=pp.neutralite == "facteurs", secteur=secteur)
    else:
        s = ctx["signal"]
    a_signal = ~np.isnan(s)
    base = a_signal & ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
    # Filtre de capacité : la ligne à poids égal ne doit pas dépasser max_jours_adv x ADV.
    pos_long = pp.brut_cible / 2 / pp.n_long * nav
    pos_short = pp.brut_cible / 2 / pp.n_short * nav
    cap_long = base & (ctx["adv"] * pp.max_jours_adv >= pos_long)
    cap_short = base & (ctx["adv"] * pp.max_jours_adv >= pos_short)
    plancher = (ctx["me_formation"] >= m.plancher_short_me) & (ctx["me_eom"] >= m.plancher_short_me)
    elig_long = cap_long
    elig_short = cap_short & plancher
    elig_long, elig_short = exclure_publications(ctx, pp, elig_long, elig_short)
    if noms_figes(ctx, pp, w_actuel):
        # mois sans renouvellement : les lignes tenues encore éligibles, rien d'autre ; seuls les poids sont refaits
        longs = np.flatnonzero(elig_long & (w_actuel > 0))
        elig_short[longs] = False
        shorts = np.flatnonzero(elig_short & (w_actuel < 0))
    elif "choix_jambes" in ctx:
        # une étude (kit.jambe_short) remplace le choix des noms ; absent du contexte par défaut. Elle reçoit le
        # signal neutralisé et les masques d'éligibilité, et retire elle-même les longs de elig_short.
        longs, shorts = ctx["choix_jambes"](s, elig_long, elig_short, w_actuel, ctx, pp)
    else:
        longs = choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
        elig_short[longs] = False
        shorts = choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    seuls = 0
    if secteur and len(longs) and len(shorts):
        longs, shorts, seuls = completer_secteurs(longs, shorts, ctx["secteur"], s, elig_long, elig_short)

    # Taille des lignes selon la neutralité ; un bêta inconnu (moins de 120 séances) compte pour 1.
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    plafond = np.minimum(m.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
    borne_net = min(m.net_max, -m.net_min) - 0.05
    # Poids de départ : égaux, ou en 1 / volatilité pour que chaque ligne porte le même risque.
    inv_vol = 1.0 / np.maximum(ctx[getattr(pp, "vol_risque", "vol")], 1e-4) if risque else np.ones(len(s))
    if "poids_depart" in ctx:
        # une étude (kit.paquet_signaux) remplace les poids de départ ; absent du contexte par défaut. Elle reçoit le
        # signal neutralisé et les deux jambes, et rend des poids strictement positifs pour leurs lignes.
        inv_vol = ctx["poids_depart"](s, longs, shorts, ctx)
    w = np.zeros(len(s))
    if pp.neutralite == "beta" and len(longs) and len(shorts):
        w[longs], ws = jambes_beta(longs, shorts, b, plafond, pp.brut_cible, borne_net,
                                   base_l=inv_vol[longs], base_s=inv_vol[shorts])
        w[shorts] = -ws
    else:
        if len(longs):
            w[longs] = plafonner(inv_vol[longs], plafond[longs], pp.brut_cible / 2)
        if len(shorts):
            w[shorts] = -plafonner(inv_vol[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    if pp.neutralite == "facteurs" and len(longs) and len(shorts):
        A = np.vstack([b[tenus], ctx["styles"][tenus].T])
        if secteur:
            ind = indicatrices_secteur(ctx["secteur"][tenus]).T
            A = np.vstack([A, ind * b[tenus][None, :] if en_beta else ind])
        w[tenus] = ajuster_facteurs(w[tenus], A, plafond[tenus], float(np.abs(w[tenus]).sum()))
    if en_beta and len(longs) and len(shorts):
        w = equilibrer_secteurs_beta(w, ctx["secteur"], b, plafond)
        if abs(w.sum()) > borne_net:              # net libre, mais dans les bornes : tout le livre baisse
            w *= borne_net / abs(w.sum())
    elif secteur and len(longs) and len(shorts):
        w = equilibrer_secteurs(w, ctx["secteur"], plafond)
    info_bande = {}
    if getattr(pp, "bande", ""):
        from .bande_poids import appliquer      # bande vide par défaut : rien ne change
        w, info_bande = appliquer(w, w_actuel, ctx, plafond, pp)
    info = {
        "n_elig_long": int(elig_long.sum()), "n_elig_short": int(elig_short.sum()),
        "n_long": int(len(longs)), "n_short": int(len(shorts)),
        "jambe_long": float(w[w > 0].sum()), "jambe_short": float(-w[w < 0].sum()),
        "beta_ex_ante_livre": float(w @ b),
        "secteurs_d_un_seul_cote": int(seuls),
        **info_bande,
    }
    return w, info
