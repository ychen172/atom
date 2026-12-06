import pytest
from atom.providers.cantera_gas import CanteraGas

@pytest.fixture(scope='module')
def ctg():
    ctg = CanteraGas('gri30.yaml',"CH4:1","O2:1,N2:3.76")
    ctg.gas.set_equivalence_ratio(phi=1.0, fuel='CH4', oxidizer='O2:1.0, N2:3.76',basis='mole')
    ctg.gas.TP = 700.0, 1013250.
    return ctg

def test_viscosity(ctg):
    assert ctg.gas.viscosity == pytest.approx(3.287172424972061e-05, rel=1e-4)

def test_density_mass(ctg):
    assert ctg.gas.density_mass == pytest.approx(4.810830696304996, rel=1e-5)

def test_thermal_conductivity(ctg):
    assert ctg.gas.thermal_conductivity == pytest.approx(0.05605084725310559, rel=1e-3)

def test_cp_mass(ctg):
    assert ctg.gas.cp_mass == pytest.approx(1222.4883693818808, rel=1e-5)

def test_mix_diff_coeffs(ctg):
    assert ctg.gas.mix_diff_coeffs[ctg.idx_pure_fuel_comp] == pytest.approx(1.0216260582404763e-05, rel=1e-4)
