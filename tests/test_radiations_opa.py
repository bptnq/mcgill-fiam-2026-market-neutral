"""Contrôle des conventions de la variante OPA des radiations f-271."""

from kit.radiations_opa import SCENARIOS


def test_variante_opa_est_plus_dure_que_le_moteur_des_deux_cotes():
    (l_moteur, s_moteur), (l_opa, s_opa) = SCENARIOS["moteur"], SCENARIOS["prudente_opa"]
    assert l_opa < l_moteur            # le long perd tout
    assert s_opa > s_moteur            # le prix du short monte : perte pour le short
