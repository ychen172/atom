"""
Provide flow field velocity and properties information at a provided time and location
"""

from atom.data.data_group import FlowState

class FlowFieldBase:
    """
    Setup flow field framework and provide method to extract local flow field information provided a location and time
        - Base class only outputs a constant flow field
    
    Attributes:
        - flow_state: specifically for base class. A constant flow field.
    """

    def __init__(self, *, constant_flow_state: FlowState):
        """
        Setup flow field data for later sampling
            - Base class utilizes a constant flow field
        
        Inputs:
            - constant_flow_state: *: constant flow state to be returned by sampling
        """
        self.flow_state = constant_flow_state

    def get_flow_state(self, t: float, x: float, y: float, z: float) -> FlowState:
        """
        Obtain flow state at a given location and time
            - Base class always output a constant flow state

        Inputs:
            - t: [s] time
            - x, y, z: [m] location to sample
       
        Outputs:
            - flow state: constant flow state over time and location
        """
        return self.flow_state
