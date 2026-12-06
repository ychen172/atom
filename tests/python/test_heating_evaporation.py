"""
Test the heating and evaporation module: Spalding film transfer + uniform-T droplet variation
    - hand-made RHSContext, no Cantera or CoolProp
    - film, droplet, flow and saturation states as in test_film_transfer (B_M = 7, slip (1,1,2))
"""

import pytest

from atom.data.constants import FILM_1_3, FILM_FRAC_VALUE_MATCH, STATE_MTOT, state_T_build
from atom.data.data_group import DropletState, FilmState, FlowState, LiquidState, RHSContext, SaturaState
from atom.models.droplet_variation import DropletVariationBase
from atom.models.film_transfer import FilmTransferSpalding
from atom.modules.heating_evaporation import HeatingEvaporation

#Reference results
MDOT_VS_OUT_REF = 749.633673677491        # Spalding, B_M = 7, |slip| = sqrt(6): TRANSFER_RATES_BM7_SPALDING
HDOT_S_NET_IN_REF = -2172.4234934766464   # Qdot_s_in - h_vap*mdot_vs_out, h_vap = 3
M_TOT = 100.
CP = 2.
H = 5.
RATES_REF = {STATE_MTOT: -MDOT_VS_OUT_REF,
             state_T_build(0): (HDOT_S_NET_IN_REF + H*MDOT_VS_OUT_REF)/(M_TOT*CP)} # = 7.8787...

#Test conditions
LIQUID_STATE_LST = (LiquidState(T=None,
                           rho=None,
                           cp=CP,
                           h=H,
                           drho_dT=None,
                           k=None,
                           mu=None),)

DROPLET_STATE = DropletState(r_s=3.,
                             m_tot=M_TOT,
                             u=1.,
                             v=2.,
                             w=3.)

SATURA_STATE = SaturaState(T_surf=400.,
                           P_vap=None,
                           h_vap=3.,
                           sig=None)

FILM_STATE_1_3 = FilmState(frac_from_surf=FILM_FRAC_VALUE_MATCH[FILM_1_3],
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
                           cp_vap=2.)

FLOW_STATE = FlowState(T=700.,
                       P=None,
                       Xi_vap=None,
                       u=2.,
                       v=3.,
                       w=5.)

RHS_CONTEXT = RHSContext(t=0.,
                         liquid_state_lst=LIQUID_STATE_LST,
                         droplet_state=DROPLET_STATE,
                         satura_state=SATURA_STATE,
                         film_state_dict={FILM_1_3: FILM_STATE_1_3},
                         flow_state=FLOW_STATE)

@pytest.fixture(scope='module')
def heating_evaporation(): #Spalding + uniform droplet temperature model
    return HeatingEvaporation(FilmTransferSpalding(), DropletVariationBase())

def test_interface(heating_evaporation):
    """
    Test expected parameters by the top-level ODE system for context building
    """
    assert heating_evaporation.state_names == (STATE_MTOT, state_T_build(0))
    assert heating_evaporation.film_fracs == (FILM_1_3,)

def test_calculate_rhs(heating_evaporation):
    """
    Value verification of the rates computed
    """
    rates = heating_evaporation.calculate_rhs(RHS_CONTEXT)
    assert rates == pytest.approx(RATES_REF, rel=1e-12, abs=0)
