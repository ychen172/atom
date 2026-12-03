import pytest
from atom.cool_prop_liquid import CoolPropLiquid

FLUID = 'n-Dodecane'
P = 2e5
P_ABOVE_SUPCRI = 3e6
TEMPS = [500.0]

@pytest.fixture(scope='module')
def cpl():
    return CoolPropLiquid(FLUID)

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_T(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.T == pytest.approx(500.0, rel=1e-12) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_P(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.P == pytest.approx(P, rel=1e-12) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_rho(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.rho == pytest.approx(584.2410722571934, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_cp(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.cp == pytest.approx(3008.7458782888293, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_h(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.h == pytest.approx(31565.284817724205, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_drho_dT(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.drho_dT == pytest.approx(-0.9678634326851241, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_k(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.k == pytest.approx(0.0931127705555677, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_liquid_mu(T,cpl):
    liquid_state = cpl.liquid_update(T,P)
    assert liquid_state.mu == pytest.approx(0.00018007502240124294, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_saturation_T(T,cpl):
    satura_state = cpl.satura_update(T)
    assert satura_state.T == pytest.approx(500.0, rel=1e-12) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_saturation_P(T,cpl):
    satura_state = cpl.satura_update(T)
    assert satura_state.P_vap == pytest.approx(129424.16614582713, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_saturation_h(T,cpl):
    satura_state = cpl.satura_update(T)
    assert satura_state.h_vap == pytest.approx(280954.82007799484, rel=1e-6) #Reference at 500K

@pytest.mark.parametrize('T', TEMPS)
def test_saturation_sig(T,cpl):
    satura_state = cpl.satura_update(T)
    assert satura_state.sig == pytest.approx(0.00908846186413825, rel=1e-6) #Reference at 500K

def test_liquid_is_vapor_raises(cpl):
    with pytest.raises(ValueError):
        cpl.liquid_update(1500.0,P)

def test_pressure_above_supercritical_raises(cpl):
    with pytest.raises(ValueError):
        cpl.liquid_update(TEMPS[0],P_ABOVE_SUPCRI)