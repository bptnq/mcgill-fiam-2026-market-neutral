"""Expérience A : tri des ordres anonymisés sur le livre f-271-SB."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import agent as AG
from . import config as C
from . import controles as K
from . import couts as CO
from . import f04 as F4
from . import facteurs_f132 as FF
from . import moteur_rythmes as MR
from . import optimisation as O
from . import pipeline_modeles as PM
from . import plafond_f271 as PL
from . import portefeuille as PF
from . import rapport as RP
from . import skfolio_f132 as SK

MODELE = "claude-haiku-4-5-20251001"
SYSTEME = ("Tu tries des ordres d'un portefeuille actions anonyme. Réponds uniquement en JSON : "
           '{"retirer":[{"id": entier, "raison": "courte raison"}]}. '
           "Tu peux répondre avec une liste vide. Examine coût, taille et variation de rang. "
           "N'infère aucun nom ni date. Maximum 30 retraits.")
NEUTRE = Path('/tmp/tmp/scratchpad/neutre')
CACHE = Path('./cache/agent_tri_ordres')
SORTIE = C.SORTIES / 'agent_tri_ordres'


def appel(entrees: dict) -> tuple[list[dict], dict]:
    """Appelle Haiku une fois et valide strictement sa réponse."""
    commande = ['claude', '-p', '--safe-mode', '--model', MODELE, '--system-prompt', SYSTEME,
                '--tools', '', '--strict-mcp-config', '--no-session-persistence', '--output-format', 'json',
                '--max-budget-usd', '0.05']
    env = {k: os.environ[k] for k in ('HOME', 'USER', 'LOGNAME', 'PATH', 'TMPDIR', 'SHELL', 'LANG') if k in os.environ}
    env.update(NILA_SANS_VEILLE='1', MAX_THINKING_TOKENS='0')
    resultat = subprocess.run(commande, input=json.dumps(entrees, separators=(',', ':')),
                             capture_output=True, text=True, timeout=120, cwd=NEUTRE, env=env)
    if resultat.returncode:
        raise RuntimeError(f'CLI code {resultat.returncode}: {resultat.stderr[:160]}')
    enveloppe = json.loads(resultat.stdout)
    if enveloppe.get('is_error'):
        raise ValueError(str(enveloppe.get('result'))[:160])
    usages = enveloppe.get('modelUsage') or {}
    if MODELE not in usages:
        raise ValueError(f'modèle non confirmé : {list(usages)}')
    texte = enveloppe['result'].strip()
    if texte.startswith('```json') and texte.endswith('```'):
        texte = texte[7:-3].strip()
    decision = json.loads(texte)
    if not isinstance(decision, dict) or set(decision) != {'retirer'} or not isinstance(decision['retirer'], list):
        raise ValueError('format de décision invalide')
    if len(decision['retirer']) > 30:
        raise ValueError('plus de 30 retraits')
    ids = {x['id'] for x in entrees['ordres']}
    vus = set()
    for x in decision['retirer']:
        if not isinstance(x, dict) or set(x) != {'id', 'raison'} or type(x['id']) is not int or x['id'] not in ids:
            raise ValueError('ordre de retrait invalide')
        if x['id'] in vus or not isinstance(x['raison'], str) or not 0 < len(x['raison']) <= 160:
            raise ValueError('raison ou doublon invalide')
        vus.add(x['id'])
    return decision['retirer'], {'modele': MODELE, 'usage': usages[MODELE]}


def rangs(signal: np.ndarray) -> np.ndarray:
    """Rang fractionnaire du score dans l'univers fini."""
    x = np.nan_to_num(signal, nan=-np.inf)
    r = np.empty(len(x), dtype=float)
    r[np.argsort(x, kind='stable')] = np.arange(len(x)) / max(len(x) - 1, 1)
    return r


def entrees_ordres(ctx: dict, cible: np.ndarray, actuel: np.ndarray, nav: float,
                   precedent: np.ndarray | None, numero: int) -> tuple[dict, np.ndarray]:
    """Produit les seuls champs numériques transmis au modèle."""
    dw = cible - actuel
    indices = np.flatnonzero(np.abs(dw) > 1e-10)
    montant = np.abs(dw[indices]) * nav
    adv = np.nan_to_num(ctx['adv'][indices], nan=0.0)
    vol = np.nan_to_num(ctx['vol'][indices], nan=0.0)
    groupe = np.nan_to_num(ctx['groupe'][indices], nan=4).astype(int)
    cout = CO.cout_ordres(montant, adv, vol, groupe, C.ParamsCouts())
    score = rangs(np.asarray(ctx['signal']))
    avant = rangs(precedent) if precedent is not None else score
    ordres = []
    for k, j in enumerate(indices):
        ordres.append({'id': k, 'taille_pct_vl': round(float(100 * abs(dw[j])), 4),
                       'cout_pb': round(float(1e4 * cout[k] / max(montant[k], 1)), 2),
                       'variation_rang': round(float(score[j] - avant[j]), 4),
                       'jours_volume': round(float(montant[k] / max(adv[k], 1)), 4),
                       'cote': 'long' if cible[j] > 0 else 'short' if cible[j] < 0 else 'sortie'})
    return {'formation': numero, 'ordres': ordres}, indices


def projeter(ctx: dict, cible: np.ndarray, actuel: np.ndarray, retirer: np.ndarray, nav: float, pp) -> np.ndarray:
    """Retient les poids courants puis remet jambes, bêta, styles et secteurs aux bornes."""
    w = cible.copy()
    w[retirer] = actuel[retirer]
    for masque, taille in ((w > 0, float(cible[cible > 0].sum())),
                          (w < 0, float(-cible[cible < 0].sum()))):
        s = float(np.abs(w[masque]).sum())
        if s:
            w[masque] *= taille / s
    j = np.flatnonzero(w)
    plafond = np.minimum(C.MANDAT.poids_max, pp.max_jours_adv * np.nan_to_num(ctx['adv'], nan=0.0) / nav)
    b = np.nan_to_num(ctx['beta_ex_ante'], nan=1.0)
    A = np.vstack([b[j], ctx['styles'][j].T])
    vise = np.zeros(len(A))
    vise[0] = pp.beta_vise
    brut = float(np.abs(cible).sum())
    x = PF.ajuster_facteurs(w[j], A, plafond[j], brut, vise=vise)
    sect = ctx['secteur'][j]
    base = w[j].copy()
    def reproj(S, bornes):
        return PF.ajuster_facteurs(base, np.vstack([A, S]), plafond[j], brut,
                                   vise=np.concatenate([vise, bornes]))
    x, _ = FF.plafonner_secteurs(x, sect, pp.plafond_secteur, reproj)
    w[:] = 0
    w[j] = x
    K.verifier_livre(w, np.where(w < 0, ctx['me_formation'], np.inf), ctx['date'])
    K.verifier_neutralite(w, ctx, pp.neutralite, ctx['date'])
    if FF.max_secteur(w, ctx['secteur']) > pp.plafond_secteur + 1e-6:
        raise K.Violation('plafond sectoriel après tri')
    return w


class Tri:
    """État d'une variante, journal et cache déterministe par formation."""
    def __init__(self, variante: str, periode: str, formations: dict, permnos: np.ndarray):
        self.variante, self.periode = variante, periode
        self.formations = sorted(formations)
        self.permnos = permnos
        self.signaux = {f: formations[f]['signal'] for f in self.formations}
        self.journal = []
        self.appels = 0
        self.base = SK.cibler_avec_repli([])

    def __call__(self, ctx, actuel, nav, pp):
        cible, info = self.base(ctx, actuel, nav, pp)
        f = int(ctx['seance'])
        if f not in self.signaux or self.variante == 'A0':
            return cible, info
        numero = self.formations.index(f) + 1
        precedent = self.signaux[self.formations[numero - 2]] if numero > 1 else None
        e, indices = entrees_ordres(ctx, cible, actuel, nav, precedent, numero)
        if self.variante == 'A2':
            with (CACHE / f'identites_{self.periode}.jsonl').open('a') as sortie:
                sortie.write(json.dumps({'formation': numero, 'date': str(ctx['date']),
                                         'permnos': self.permnos[indices].tolist()}) + '\n')
        empreinte = hashlib.sha256(json.dumps(e, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        horodatage = datetime.now().astimezone().isoformat()
        statut, decision, meta = 'ok', [], {}
        if self.variante == 'A1':
            fixe = AG.triage_regle_fixe(seuil=0.002)
            # La règle existante assure elle-même la remise à taille des jambes.
            w, raison = fixe(ctx['date'], cible, actuel, ctx, {'jambe_long': float(cible[cible > 0].sum()),
                                                               'jambe_short': float(-cible[cible < 0].sum())})
            try:
                K.verifier_livre(w, np.where(w < 0, ctx['me_formation'], np.inf), ctx['date'])
                w = projeter(ctx, w, actuel, np.array([], dtype=int), nav, pp)
            except (K.Violation, ValueError) as err:
                statut, w = f'repli: {err}', cible
            self.journal.append({'formation': numero, 'heure': horodatage, 'statut': statut,
                                 'raison': raison, 'empreinte': empreinte})
            return w, info
        fichier = CACHE / f'{empreinte}.json'
        try:
            if fichier.exists():
                cache = json.loads(fichier.read_text())
                decision, meta = cache['decision'], cache['meta']
                statut = 'cache'
            else:
                self.appels += 1
                decision, meta = appel(e)
                fichier.write_text(json.dumps({'entrees': e, 'decision': decision, 'meta': meta}, ensure_ascii=False))
            retirer = indices[[x['id'] for x in decision]]
            w = projeter(ctx, cible, actuel, retirer, nav, pp) if len(retirer) else cible
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, K.Violation) as err:
            statut, w, decision = f'repli: {type(err).__name__}: {err}', cible, []
            if not fichier.exists():
                fichier.write_text(json.dumps({'entrees': e, 'decision': [],
                                               'meta': {'modele': MODELE, 'erreur': statut}}, ensure_ascii=False))
        ligne = {'formation': numero, 'heure': horodatage, 'entrees': e, 'decision': decision,
                 'raison': [x['raison'] for x in decision], 'empreinte': empreinte,
                 'modele': meta.get('modele', MODELE), 'statut': statut}
        self.journal.append(ligne)
        with (CACHE / f'journal_{self.periode}.jsonl').open('a') as sortie:
            sortie.write(json.dumps(ligne, ensure_ascii=False) + '\n')
        return w, info


def simuler(periode: str, variante: str) -> tuple[dict, dict, list]:
    """Rejoue un bloc sur f-271-SB sans modifier son gel."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pp = PM.params_f271(agent_risque=None)
    prep = PM.preparer('f-271', periode)
    livre = SK.avec_crochet({**prep, 'exclure_radies': True}, SK.BUDGET, pp, [])
    tri = Tri(variante, periode, livre['formations'], livre['permnos'])
    livres = []
    p, poches, obj = PL.poches(periode, livre, pp, tri)
    res = MR.simuler(p, poches, pp, C.ParamsCouts(), nom=variante, fin=F4.PERIODES[periode][1],
                     rendement_total=True, lignes=livres)
    res['dates'] = p['dates']
    res['controle_plafond'] = PL.controler_livres(res, p, livres, obj)
    return res, {'tri': tri, 'obj': obj, 'prep': p}, livres


def mesures(res: dict, obj, livres, prep) -> dict:
    """Calcule les mesures du gel et les contrôles sectoriels exécutés."""
    j = res['jour']
    stats = RP.stats_serie(j['r_net'], j)
    controle = PL.controler_livres(res, prep, livres, obj)
    return {'IR_net': stats['ir'], 'IR_avant_couts': RP.stats_serie(j['r_brut'], j)['ir'],
            'VL_Md': float(j['nav'].iloc[-1] / 1e9), 'vol_%': stats['vol'] * 100,
            'beta_jour': stats['beta_j'], 'beta_mois': stats['beta_m'],
            'frais_%VL_an': 100 * (j['cout_trading'].sum() + j['emprunt'].sum()) / (len(j) / 252),
            'rotation_%_an': F4.mesurer(res, obj)['rotation_9.3_%/an'],
            'pire_secteur_%': 100 * controle['secteur_max'],
            'secteurs_min': controle['secteurs_detenus_min'], 'livres': controle['livres']}
