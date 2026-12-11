import pytest

from atom.models.film_transfer import FilmTransferBase, FilmTransferSpalding
from atom.data.data_group import FilmState, DropletState, FlowState, SaturaState
from dataclasses import asdict
from atom.data.constants import FILM_1_3,FILM_FRAC_VALUE_MATCH

#Reference results
TRANSFER_RATES_BM7_BASE = {'mdot_vs_out':313.57239700371866,
                           'Qdot_s_in':45.94467355365845,
                           'Hdot_s_net_in':-894.7725174574975,
                           'B_T':4094.999999999997}

TRANSFER_RATES_BM0_BASE = {'mdot_vs_out':0.,
                           'Qdot_s_in':22619.46710584651,
                           'Hdot_s_net_in':22619.46710584651,
                           'B_T':0.}

TRANSFER_RATES_BM7_SPALDING = {'mdot_vs_out':749.633673677491,
                               'Qdot_s_in':76.47752755582614,
                               'Hdot_s_net_in':-2172.4234934766464,
                               'B_T':5881.207441992283}

TRANSFER_RATES_BM0_SPALDING = {'mdot_vs_out':0.,
                               'Qdot_s_in':51819.86219285893,
                               'Hdot_s_net_in':51819.86219285893,
                               'B_T':0.}

#Test conditions
FILM_STATE_BM7_DICT = {FILM_1_3:FilmState(frac_from_surf=FILM_FRAC_VALUE_MATCH[FILM_1_3],
                                            Xi_vap_surf=None,
                                            T=None,
                                            Xi_vap=None,
                                            B_M=7.,
                                            mu=4.,
                                            rho=2.,
                                            k=2.,
                                            cp=None,
                                            D=2.,
                                            Pr=4.,
                                            Sc=5.,
                                            cp_vap=2.)}

FILM_STATE_BM0_DICT = {FILM_1_3:FilmState(frac_from_surf=FILM_FRAC_VALUE_MATCH[FILM_1_3],
                                            Xi_vap_surf=None,
                                            T=None,
                                            Xi_vap=None,
                                            B_M=0.,
                                            mu=4.,
                                            rho=2.,
                                            k=2.,
                                            cp=None,
                                            D=2.,
                                            Pr=4.,
                                            Sc=5.,
                                            cp_vap=2.)}

DROPLET_STATE = DropletState(r_s=3.,
                             u=1.,
                             v=2.,
                             w=3.,
                             m_tot=None,
                             x=None,
                             y=None,
                             z=None)

DROPLET_STATE_ZERO_SLIP = DropletState(r_s=3.,
                                       u=2.,
                                       v=3.,
                                       w=5.,
                                       m_tot=None,
                                       x=None,
                                       y=None,
                                       z=None)

DROPLET_STATE_NEG_SLIP = DropletState(r_s=3.,
                                      u=3.,
                                      v=4.,
                                      w=3.,
                                      m_tot=None,
                                      x=None,
                                      y=None,
                                      z=None)

FLOW_STATE = FlowState(T=700.,
                       P=None,
                       Xi_vap=None,
                       u=2.,
                       v=3.,
                       w=5.)

SATURA_STATE = SaturaState(T_surf=400.,
                           P_vap=None,
                           h_vap=3.,
                           sig=None)

@pytest.fixture(scope='module')
def ft_base():
    return FilmTransferBase()

@pytest.fixture(scope='module')
def ft_spalding():
    return FilmTransferSpalding()

def test_film_transfer_base_BM7_validation(ft_base):
    transfer_rates = ft_base.film_transfer(DROPLET_STATE, FLOW_STATE, SATURA_STATE, FILM_STATE_BM7_DICT)
    assert asdict(transfer_rates) == pytest.approx(TRANSFER_RATES_BM7_BASE, rel=1e-8, abs=0)

def test_film_transfer_base_BM0_validation(ft_base):
    transfer_rates = ft_base.film_transfer(DROPLET_STATE, FLOW_STATE, SATURA_STATE, FILM_STATE_BM0_DICT)
    assert asdict(transfer_rates) == pytest.approx(TRANSFER_RATES_BM0_BASE, rel=1e-8, abs=0)

def test_film_transfer_spalding_BM7_validation(ft_spalding):
    transfer_rates = ft_spalding.film_transfer(DROPLET_STATE, FLOW_STATE, SATURA_STATE, FILM_STATE_BM7_DICT)
    assert asdict(transfer_rates) == pytest.approx(TRANSFER_RATES_BM7_SPALDING, rel=1e-8, abs=0)

def test_film_transfer_spalding_BM0_validation(ft_spalding):
    transfer_rates = ft_spalding.film_transfer(DROPLET_STATE, FLOW_STATE, SATURA_STATE, FILM_STATE_BM0_DICT)
    assert asdict(transfer_rates) == pytest.approx(TRANSFER_RATES_BM0_SPALDING, rel=1e-8, abs=0)

def test_film_transfer_spalding_zero_slip_equals_base(ft_spalding):
    transfer_rates = ft_spalding.film_transfer(DROPLET_STATE_ZERO_SLIP, FLOW_STATE, SATURA_STATE, FILM_STATE_BM7_DICT)
    assert asdict(transfer_rates) == pytest.approx(TRANSFER_RATES_BM7_BASE, rel=1e-8, abs=0)

def test_film_transfer_spalding_negative_slip(ft_spalding):
    transfer_rates = ft_spalding.film_transfer(DROPLET_STATE_NEG_SLIP, FLOW_STATE, SATURA_STATE, FILM_STATE_BM7_DICT)
    assert asdict(transfer_rates) == pytest.approx(TRANSFER_RATES_BM7_SPALDING, rel=1e-8, abs=0)

@pytest.mark.parametrize('cls', [FilmTransferBase, FilmTransferSpalding])
def test_film_fracs(cls):
    assert cls().film_fracs == (FILM_1_3,) # 1/3 always first for _stefan_transfer
