"""
Test the droplet mass and shell temperature rates of change
    - hand-made states, no Cantera or CoolProp
    - dT/dt = (Hdot_s_net_in - h*dm/dt)/(m*cp) = (Qdot_s_in - mdot*(h_vap - h))/(m*cp)
"""

from dataclasses import replace

import pytest

from atom.data.constants import STATE_MTOT, state_T_build
from atom.data.data_group import DropletState, FlowState, LiquidState, ParcelState, TransferRates
from atom.models.droplet_variation import DropletVariationBase
import numpy as np

#Test conditions: m_tot = 4, cp = 2, h = 5 (h_vap = 11 used to build Hdot_s_net_in = Qdot_s_in - 11*mdot)
DROPLET_STATE = DropletState(r_s=None,
                             m_tot=4.,
                             u=None,
                             v=None,
                             w=None,
                             x=None,
                             y=None,
                             z=None)

LIQUID_STATE = LiquidState(T=None,
                           rho=None,
                           cp=2.,
                           h=5.,
                           drho_dT=None,
                           k=None,
                           mu=None)

TRANSFER_RATES_HEATING = TransferRates(mdot_vs_out=3.,     # Qdot_s_in = 40
                                       Qdot_s_in=None,
                                       Hdot_s_net_in=7.,   # 40 - 11*3
                                       B_T=None)

TRANSFER_RATES_WET_BULB = TransferRates(mdot_vs_out=3.,    # Qdot_s_in = 18 = mdot*(h_vap - h)
                                        Qdot_s_in=None,
                                        Hdot_s_net_in=-15., # 18 - 11*3
                                        B_T=None)

TRANSFER_RATES_NO_EVAP = TransferRates(mdot_vs_out=0.,     # Qdot_s_in = 40, pure heating
                                       Qdot_s_in=None,
                                       Hdot_s_net_in=40.,
                                       B_T=None)

PARCEL_STATE = ParcelState(t=0., module_keys=(), n_drops=1., m_tot=2., T=300., x=None, y=None, z=None, u=None, v=None, w=None)

FLOW_STATE = FlowState(T=None, P=None, Xi_vap=None, u=None, v=None, w=None)

MASS_FRAC_LST_TWO_SHELLS = (0.25, 0.75) # inner, outer

MIN_DROPLET_MASS_THRESHOLD = 10.0

class LinearLiquidStub:
    """
    Stand-in for CoolPropLiquid: T = h, so the averaged T is the mass averaged h
    """
    def liquid_update_hP(self, h, P):
        return LiquidState(T=h, rho=None, cp=None, h=h, drho_dT=None, k=None, mu=None)

@pytest.fixture(scope='module')
def droplet_variation_base():
    return DropletVariationBase(MIN_DROPLET_MASS_THRESHOLD)

@pytest.mark.parametrize(
        'transfer_rates, dmtot_dt_ref, dT_dt_ref',
        [(TRANSFER_RATES_HEATING, -3., 2.75), # (7 + 5*3)/(4*2)
         (TRANSFER_RATES_WET_BULB, -3., 0.),  # heat in balances latent heat
         (TRANSFER_RATES_NO_EVAP, 0., 5.)],   # Qdot_s_in/(m*cp) = 40/8
        ids=['heating', 'wet_bulb', 'no_evap']
)
def test_uniform_droplet_variation(droplet_variation_base, transfer_rates, dmtot_dt_ref, dT_dt_ref):
    droplet_rates = droplet_variation_base.get_rates_of_change(DROPLET_STATE, transfer_rates, (LIQUID_STATE,))
    assert droplet_rates[0] == pytest.approx(dmtot_dt_ref, rel=1e-12, abs=0)
    assert droplet_rates[1] == pytest.approx(dT_dt_ref, rel=1e-12, abs=0)

def test_liquid_state_length_mismatch(droplet_variation_base):
    with pytest.raises(ValueError, match='Number of shell liquid states'):
        droplet_variation_base.get_rates_of_change(DROPLET_STATE, TRANSFER_RATES_HEATING, (LIQUID_STATE,)*2)

def test_net_heat_length_mismatch():
    class TwoValueHook(DropletVariationBase):
        def _get_list_of_net_heat_transfer_in(self, droplet_state, transfer_rates, liquid_state_lst):
            return (1., 2.) # two values for one shell
    with pytest.raises(ValueError, match='Number of computed shell net heat'):
        TwoValueHook(MIN_DROPLET_MASS_THRESHOLD).get_rates_of_change(DROPLET_STATE, TRANSFER_RATES_HEATING, (LIQUID_STATE,))

def test_state_names(droplet_variation_base):
    assert droplet_variation_base.get_state_names() == (STATE_MTOT, state_T_build(0)) # one shell

def test_initial_state(droplet_variation_base):
    assert droplet_variation_base.get_initial_state(PARCEL_STATE) == (2., 300.)

def test_initial_state_multi_shell():
    droplet_variation = DropletVariationBase(MIN_DROPLET_MASS_THRESHOLD)
    droplet_variation.mass_frac_lst = MASS_FRAC_LST_TWO_SHELLS
    assert droplet_variation.get_initial_state(PARCEL_STATE) == (2., 300., 300.) # uniform T

def test_top_level_state_multi_shell():
    droplet_variation = DropletVariationBase(MIN_DROPLET_MASS_THRESHOLD)
    droplet_variation.mass_frac_lst = MASS_FRAC_LST_TWO_SHELLS
    liquid_state_lst = (replace(LIQUID_STATE, h=300.), replace(LIQUID_STATE, h=400.))
    top_level_state = droplet_variation.get_top_level_state(LinearLiquidStub(), DROPLET_STATE, liquid_state_lst, FLOW_STATE)
    assert top_level_state == pytest.approx({'m_tot': 4., 'T': 375.}, rel=1e-12, abs=0) # 0.25*300 + 0.75*400

def test_event_catch_small_droplet(droplet_variation_base):
    """Test the droplet variation event, catch small droplet."""
    assert droplet_variation_base.event_catch_small_droplet(0, np.array([MIN_DROPLET_MASS_THRESHOLD+1]), None) == 1
    assert (droplet_variation_base.event_catch_small_droplet.terminal,
            droplet_variation_base.event_catch_small_droplet.direction) == (True, -1)

def test_event_handler_small_droplet(droplet_variation_base):
    """Test the small droplet handler: one handler per event, nothing to restart."""
    event_handlers = droplet_variation_base.get_event_handlers()
    assert len(event_handlers) == len(droplet_variation_base.get_events())
    assert event_handlers[0](0., np.array([MIN_DROPLET_MASS_THRESHOLD-1, 300.]), PARCEL_STATE, DROPLET_STATE, TRANSFER_RATES_HEATING, (LIQUID_STATE,)) == ()

def test_negative_min_droplet_mass_error():
    with pytest.raises(ValueError, match='larger than 0'):
        DropletVariationBase(-10.0)
