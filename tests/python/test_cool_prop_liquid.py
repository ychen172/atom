from dataclasses import asdict

import pytest
from atom.cool_prop_liquid import CoolPropLiquid

FLUID = 'n-Dodecane'
T, P = 500.0, 2e5
T_ABOVE_BOILING, P_ABOVE_SUPCRI = 530.0, 3e6

# Reference: CoolProp 6.7.0 PropsSI(key, 'T', T, 'P', P, FLUID)
LIQUID_REF = {
    'T': 500.0,
    'rho': 584.2410722571934,
    'cp': 3008.7458782888293,
    'h': 31565.284817724205,
    'drho_dT': -0.9678634326851241,
    'k': 0.0931127705555677,
    'mu': 0.00018007502240124294,
}

# Reference: NIST
LIQUID_REF_NIST = {
    'T': 500.0,
    'rho': 584.241073198,
    'cp': 3008.74146067	,
    'h': 31565.0557429	,
    'drho_dT': -0.9678634326851241, #No ref
    'k': 0.0931127703390,
    'mu': 0.000180075690293,
}

# Reference: CoolProp 6.7.0 PropsSI(key, 'T', T, 'Q', 1, FLUID)
SATURA_REF = {
    'T_surf': 500.0,
    'P_vap': 129424.16614582713,
    'h_vap': 280954.82007799484,
    'sig': 0.00908846186413825,
}

# Reference: NIST
SATURA_REF_NIST = {
    'T_surf': 500.0,
    'P_vap': 129423.976236,
    'h_vap': 280954.224983,
    'sig': 0.00908846186414,
}

@pytest.fixture(scope='module')
def cpl():
    return CoolPropLiquid(FLUID)

def test_liquid_state(cpl):
    assert asdict(cpl.liquid_update(T,P)) == pytest.approx(LIQUID_REF, rel=1e-6)

def test_satura_state(cpl):
    assert asdict(cpl.satura_update(T)) == pytest.approx(SATURA_REF, rel=1e-6)

def test_liquid_state_NIST(cpl):
    assert asdict(cpl.liquid_update(T,P)) == pytest.approx(LIQUID_REF_NIST, rel=1e-5)

def test_satura_state_NIST(cpl):
    assert asdict(cpl.satura_update(T)) == pytest.approx(SATURA_REF_NIST, rel=1e-5)

def test_liquid_is_vapor_raises(cpl):
    with pytest.raises(ValueError, match='phase'):
        cpl.liquid_update(T_ABOVE_BOILING,P)

def test_pressure_above_supercritical_raises(cpl):
    with pytest.raises(ValueError, match='supercritical'):
        cpl.liquid_update(T,P_ABOVE_SUPCRI)
