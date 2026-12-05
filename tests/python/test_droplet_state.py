"""
Test the mass-construct method in droplet state
"""

import pytest
from atom.data_group import DropletState, LiquidState

@pytest.mark.parametrize(
        'rho_lst, r_s_ref',
        [((3,2,1.),0.9001893247130374),
         ((1,1,1.), 1.0607844179470554)]
)
def test_construct_by_mass(rho_lst, r_s_ref):
    m_tot = 5.
    T_lst = (None,None,None)
    mass_frac_lst = (1/3,1/3,1/3)
    u,v,w = None, None, None
    liquid_state_lst = tuple(LiquidState(T=None, rho=rho, cp=None, h=None, drho_dT=None, k=None, mu=None)
                             for rho in rho_lst)
    droplet_state = DropletState.construct_from_mass(m_tot, T_lst, liquid_state_lst, mass_frac_lst, u, v, w)
    assert droplet_state.r_s == pytest.approx(r_s_ref, rel=1e-8, abs=0)
    
def test_construct_by_mass_length_mismatch():
    with pytest.raises(ValueError, match='matching dimension'):
        DropletState.construct_from_mass(5., (None,)*2, (None,)*3, (1/3,)*3, None, None, None)
