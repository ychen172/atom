from dataclasses import asdict

import CoolProp as cpr
import pytest
from pathlib import Path
from atom.providers.cool_prop_liquid import CoolPropLiquid
from atom.providers.cantera_gas import CanteraGas
from atom.data.constants import T_H_DATUM, P_H_DATUM

FLUID = 'n-Dodecane'
FLUID_CTG = 'NC12H26:1' #Molar
AIR_CTG = 'O2:1,N2:3.76' #Molar
MECH_CTG = str(Path(__file__).parent/'reac_mech'/'TOT_HT_NOX_413_14922_wTrans.yaml')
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

def test_liquid_state_hP(cpl):
    assert asdict(cpl.liquid_update_hP(LIQUID_REF['h'],P)) == pytest.approx(LIQUID_REF, rel=1e-6)

def test_satura_state(cpl):
    assert asdict(cpl.satura_update(T)) == pytest.approx(SATURA_REF, rel=1e-6)

def test_liquid_state_NIST(cpl):
    assert asdict(cpl.liquid_update(T,P)) == pytest.approx(LIQUID_REF_NIST, rel=1e-5)

def test_satura_state_NIST(cpl):
    assert asdict(cpl.satura_update(T)) == pytest.approx(SATURA_REF_NIST, rel=1e-5)

def test_liquid_is_vapor_raises(cpl):
    with pytest.raises(ValueError, match='phase'):
        cpl.liquid_update(T_ABOVE_BOILING,P)

def test_liquid_is_vapor_hP_raises(cpl):
    with pytest.raises(ValueError, match='phase'):
        cpl.liquid_update_hP(SATURA_REF['h_vap'],P)

def test_pressure_above_supercritical_raises(cpl):
    with pytest.raises(ValueError, match='supercritical'):
        cpl.liquid_update(T,P_ABOVE_SUPCRI)

def test_pressure_above_supercritical_hP_raises(cpl):
    with pytest.raises(ValueError, match='supercritical'):
        cpl.liquid_update_hP(LIQUID_REF['h'],P_ABOVE_SUPCRI)

# Test common h and s datum with cantera
@pytest.fixture(scope='module')
def ctg():
    return CanteraGas(MECH_CTG,FLUID_CTG,AIR_CTG)

@pytest.fixture(scope='module')
def cpl_datum(ctg):
    yield CoolPropLiquid.construct_with_ctg_datum(FLUID,ctg)
    # Return the constructed cpl but pass here so that after all the cpl_datum's tests, original class datum can be reset
    cpr.CoolProp.set_reference_state(FLUID,'DEF')

def test_datum_h_matches_ctg(cpl_datum, ctg):
    """
    Test that the reset of datum enthalpy really make datum point enthalpy same between ctg and cpl
    """
    cpl_datum.liq.update(cpr.PT_INPUTS, P_H_DATUM, T_H_DATUM)
    ctg.gas.TPY = T_H_DATUM, P_H_DATUM, ctg.Y_pure_fuel
    assert cpl_datum.liq.hmass() == pytest.approx(ctg.gas.enthalpy_mass, rel=1e-4) # Large difference primarily due to molar weight assumption and also due to equation of state from density to P is different

def test_datum_h_s_molar_exact(cpl_datum, ctg):
    """
    Test that at the exact state the datum was set with (T, molar density), molar h and s are the same between ctg and cpl
    """
    ctg.gas.TPY = T_H_DATUM, P_H_DATUM, ctg.Y_pure_fuel
    cpl_datum.liq.update(cpr.DmolarT_INPUTS, ctg.gas.density_mole*1e3, T_H_DATUM) # kmol/m3 -> mol/m3
    assert cpl_datum.liq.hmolar() == pytest.approx(ctg.gas.enthalpy_mole/1e3, rel=1e-12) # J/kmol -> J/mol
    assert cpl_datum.liq.smolar() == pytest.approx(ctg.gas.entropy_mole/1e3, rel=1e-12) # J/kmol/K -> J/mol/K

def test_datum_only_shifts_h(cpl_datum):
    """
    Test compare to previous state, a datum shift only shift h properties while others are unchanged.
    """
    liquid_state = cpl_datum.liquid_update(T,P)
    satura_state = cpl_datum.satura_update(T)
    h_shift = satura_state.h_vap - SATURA_REF['h_vap']
    assert asdict(liquid_state) == pytest.approx(LIQUID_REF | {'h': LIQUID_REF['h'] + h_shift}, rel=1e-6) #Except for h shifting, other properties stay unchanged
    assert asdict(satura_state) == pytest.approx(SATURA_REF | {'h_vap': SATURA_REF['h_vap'] + h_shift}, rel=1e-6) # the | only swap out one attribute

def test_datum_not_gas_raises(cpl_datum, ctg, monkeypatch):
    """
    Test that if a liquid datum phase is selected for datum matching, the constructor correctly error out.
    """
    monkeypatch.setattr('atom.providers.cool_prop_liquid.P_H_DATUM', 101325.) #Temporarily change the P_H_DATUM cool_prop_liquid see for this scope, and return back to old value when this test is over
    with pytest.raises(ValueError, match='phase'):
        CoolPropLiquid.construct_with_ctg_datum(FLUID,ctg)
