"""
Test the heating and evaporation module: Spalding film transfer + uniform-T droplet variation
    - hand-made RHSContext, no Cantera; CoolProp only for the top-level state round trip
    - film, droplet, flow and saturation states as in test_film_transfer (B_M = 7, slip (1,1,2))
"""

from dataclasses import replace

import pytest
import numpy as np

from atom.data.constants import FILM_1_3, FILM_FRAC_VALUE_MATCH, STATE_MTOT, state_T_build
from atom.data.data_group import DropletState, FilmState, FlowState, LiquidState, RHSContext, SaturaState, ParcelState
from atom.models.droplet_variation import DropletVariationBase
from atom.models.film_transfer import FilmTransferSpalding
from atom.modules.heating_evaporation import HeatingEvaporation
from atom.providers.cool_prop_liquid import CoolPropLiquid

#Reference results
FLUID = 'n-Dodecane' #With pure cool-prop baseline datum enthalpy
MDOT_VS_OUT_REF = 749.633673677491        # Spalding, B_M = 7, |slip| = sqrt(6): TRANSFER_RATES_BM7_SPALDING
HDOT_S_NET_IN_REF = -2172.4234934766464   # Qdot_s_in - h_vap*mdot_vs_out, h_vap = 3
M_TOT = 100.
T, P = 500., 2e5 # Round trip liquid condition
CP = 2.
H = 5.
RATES_REF = (-MDOT_VS_OUT_REF, (HDOT_S_NET_IN_REF + H*MDOT_VS_OUT_REF)/(M_TOT*CP)) # = 7.8787...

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
                             w=3.,
                             x=None,
                             y=None,
                             z=None)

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
def cpl():
    return CoolPropLiquid.construct_without_ctg_datum(FLUID)

MIN_DROPLET_MASS_THRESHOLD = 10.0
@pytest.fixture(scope='module')
def heating_evaporation(cpl): #Spalding + uniform droplet temperature model
    return HeatingEvaporation(DropletVariationBase(MIN_DROPLET_MASS_THRESHOLD), FilmTransferSpalding(), cpl)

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
    rates = heating_evaporation.get_rates_of_change(RHS_CONTEXT)
    assert rates == pytest.approx(RATES_REF, rel=1e-12, abs=0)

def test_top_level_round_trip(heating_evaporation, cpl):
    """
    Top-level state -> initial state -> context -> top-level state recovers the same m_tot and T
    """
    parcel_state = ParcelState(t=0., module_keys=(), n_drops=1., m_tot=M_TOT, T=T, x=None, y=None, z=None, u=None, v=None, w=None)
    initial_state = heating_evaporation.get_initial_state(parcel_state)
    rhs_context = replace(RHS_CONTEXT,
                          liquid_state_lst=(cpl.liquid_update(initial_state[1], P),),
                          flow_state=replace(FLOW_STATE, P=P))
    assert heating_evaporation.get_top_level_state(rhs_context) == pytest.approx({'m_tot': M_TOT, 'T': T}, rel=1e-10, abs=0)

def test_event_wrapper_for_droplet_variation(heating_evaporation):
    """Test the ability of this module to collect events from its model, specifically droplet variation's catch small droplet event."""
    events = heating_evaporation.get_events()
    assert len(events) == 1
    assert events[0](0, np.array([MIN_DROPLET_MASS_THRESHOLD+1]), None) == 1
    assert (events[0].terminal, events[0].direction) == (True, -1)

def test_event_handler_wrapper_for_droplet_variation(heating_evaporation):
    """Test the module wraps its model handlers in event order, running the film transfer on the given context."""
    event_handlers = heating_evaporation.get_event_handlers()
    assert len(event_handlers) == len(heating_evaporation.get_events()) == 1
    parcel_state_fin = ParcelState(t=0., module_keys=(), n_drops=1., m_tot=M_TOT, T=T, x=None, y=None, z=None, u=None, v=None, w=None)
    assert event_handlers[0](0., np.array([M_TOT, T]), parcel_state_fin, RHS_CONTEXT) == ()
