"""
Test the droplet mass and shell temperature rates of change
    - hand-made states, no Cantera or CoolProp
    - dT/dt = (Hdot_s_net_in - h*dm/dt)/(m*cp) = (Qdot_s_in - mdot*(h_vap - h))/(m*cp)
"""

import pytest

from atom.data.constants import STATE_MTOT, state_T_build
from atom.data.data_group import DropletState, LiquidState, TransferRates
from atom.models.droplet_variation import DropletVariationBase

#Test conditions: m_tot = 4, cp = 2, h = 5 (h_vap = 11 used to build Hdot_s_net_in = Qdot_s_in - 11*mdot)
DROPLET_STATE = DropletState(r_s=None,
                             m_tot=4.,
                             u=None,
                             v=None,
                             w=None)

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

@pytest.fixture(scope='module')
def droplet_variation_base():
    return DropletVariationBase()

@pytest.mark.parametrize(
        'transfer_rates, dmtot_dt_ref, dT_dt_ref',
        [(TRANSFER_RATES_HEATING, -3., 2.75), # (7 + 5*3)/(4*2)
         (TRANSFER_RATES_WET_BULB, -3., 0.),  # heat in balances latent heat
         (TRANSFER_RATES_NO_EVAP, 0., 5.)],   # Qdot_s_in/(m*cp) = 40/8
        ids=['heating', 'wet_bulb', 'no_evap']
)
def test_uniform_droplet_variation(droplet_variation_base, transfer_rates, dmtot_dt_ref, dT_dt_ref):
    droplet_rates = droplet_variation_base.calculate_droplet_variation(DROPLET_STATE, transfer_rates, (LIQUID_STATE,))
    assert droplet_rates.dmtot_dt == pytest.approx(dmtot_dt_ref, rel=1e-12, abs=0)
    assert droplet_rates.dT_dt_lst == pytest.approx((dT_dt_ref,), rel=1e-12, abs=0)

def test_liquid_state_length_mismatch(droplet_variation_base):
    with pytest.raises(ValueError, match='Number of shell liquid states'):
        droplet_variation_base.calculate_droplet_variation(DROPLET_STATE, TRANSFER_RATES_HEATING, (LIQUID_STATE,)*2)

def test_net_heat_length_mismatch():
    class TwoValueHook(DropletVariationBase):
        def _get_list_of_net_heat_transfer_in(self, droplet_state, transfer_rates, liquid_state_lst):
            return (1., 2.) # two values for one shell
    with pytest.raises(ValueError, match='Number of computed shell net heat'):
        TwoValueHook().calculate_droplet_variation(DROPLET_STATE, TRANSFER_RATES_HEATING, (LIQUID_STATE,))

def test_state_names(droplet_variation_base):
    assert droplet_variation_base.get_state_names() == (STATE_MTOT, state_T_build(0)) # one shell

def test_state_rates_order(droplet_variation_base):
    droplet_rates = droplet_variation_base.calculate_droplet_variation(DROPLET_STATE, TRANSFER_RATES_HEATING, (LIQUID_STATE,))
    assert droplet_variation_base.get_state_rates(droplet_rates) == (-3., 2.75) # same order as get_state_names: (m_tot, T_0)
