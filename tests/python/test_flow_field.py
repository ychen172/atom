"""
Test the flow field providers
    - Setup and sampling of flow state verification
"""

import pytest

from atom.data.data_group import FlowState
from atom.providers.flow_field import FlowFieldBase

#Test conditions
FLOW_STATE = FlowState(T=700.,
                       P=2e5,
                       Xi_vap=0.1,
                       u=2.,
                       v=3.,
                       w=5.)

@pytest.mark.parametrize(
        't, x, y, z',
        [(0., 0., 0., 0.),
         (1., -2., 3., 4.)],
        ids=['Location 1', 'Location 2']
)
def test_base_constant_flow_state(t, x, y, z):
    """
    Base class returns the same constant flow state at any time and location
    """
    assert FlowFieldBase(constant_flow_state=FLOW_STATE).get_flow_state(t, x, y, z) == FLOW_STATE
