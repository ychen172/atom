import pytest
from pathlib import Path
from atom.providers.film_calculator import FilmCalculator
from atom.providers.cantera_gas import CanteraGas
from atom.data.data_group import FlowState, SaturaState
from dataclasses import asdict

# Reference: Cantera
FILM_STATE_REF = {
    'frac_from_surf': 1./3,
    'Xi_vap_surf': 0.9154486965056677,
    'T': 566.6666666666666,
    'Xi_vap': 0.6102991310037785,
    'B_M': 10.827138774590662,
    'mu': 1.7544238362743257e-05,
    'rho': 2.4838247483274674,
    'k': 0.04101405157128185,
    'cp': 2068.7532310032216,
    'D': 8.025421639206494e-06,
    'Pr': 0.8849332950034479,
    'Sc': 0.8801277424805087,
    'cp_vap': 2718.1623246468203,
}

@pytest.fixture(scope='module')
def ctg():
    reac_mech = str(Path(__file__).parent/'reac_mech'/'TOT_HT_NOX_413_14922_wTrans.yaml')
    ctg = CanteraGas(reac_mech,"NC12H26:1","O2:1,N2:3.76")
    return ctg

@pytest.fixture(scope='module')
def flc(ctg):
    flc = FilmCalculator(ctg)
    return flc

@pytest.fixture(scope='module')
def flow_state():
    flow_state = FlowState(T=700.0, P=2e5, Xi_vap=0.0, u=None, v=None, w=None)
    return flow_state

@pytest.fixture(scope='module')
def satu_state():
    satu_state = SaturaState(T_surf=500.0, P_vap=129423.976236, h_vap=280954.224983, sig=0.00908846186414)
    return satu_state

def test_film_state_one_third(flc,flow_state,satu_state):
    film_state = flc.get_film_state(satu_state, flow_state, 1./3)
    assert asdict(film_state) == pytest.approx(FILM_STATE_REF, rel=1e-8, abs=0)
