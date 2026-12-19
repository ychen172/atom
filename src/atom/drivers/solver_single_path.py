"""
Top-level solver class handling the interface with user and running simulation
    - For single path simulation
"""

import numpy as np
from atom.providers.cool_prop_liquid import CoolPropLiquid
from atom.providers.cantera_gas import CanteraGas
from atom.drivers.registry import MODELS_LOOKUP, MODULES_LOOKUP, FLOWFIELD_LOOKUP

class SolverSinglePath:
    """
    Solver class taking in model and module configurations
        - Then perform the simulation over single path of time
    """

    def __init__(self, fuel_type_cpl: str, reac_mech_ctg: str, X_pure_fuel_ctg: str|np.ndarray, X_pure_oxid_ctg: str|np.ndarray,\
                 flow_field_key: str|None = None, flow_field_args: dict[str, object]|None = None):
        """
        Setup basic data providers
        
        Inputs:
            - fuel_type_cpl: fuel type used for the liquid-property provider
            - reac_mech_ctg: full reaction mechanism yaml file for gas-property provider
            - X_pure_fuel_ctg,X_pure_oxid_ctg: str: pure fuel and oxidizer mole fraction for gas-property provider
            Optional only at the state of construction (Needed for simulation):
            - flow_field_key: name of the flow field class name (case sensitive)
            - flow_field_args: arguments to make the flow field instance (keyword to keyword argument matching)

        """

        #### Initialize providers
        self.ctg = CanteraGas(reac_mech_ctg, X_pure_fuel_ctg, X_pure_oxid_ctg)
        self.cpl = CoolPropLiquid(fuel_type_cpl, self.ctg) # match the liquid enthalpy datum with ctg
        # Optional flow field initialization
        if (flow_field_key is not None) and (flow_field_args is not None):
            self.setup_flow(flow_field_key=flow_field_key, flow_field_args=flow_field_args) # construct a flow field provider
        elif (flow_field_key is None) != (flow_field_args is None):
            raise ValueError('flow_field_key and flow_field_args must be given together')

    def setup_flow(self, *, flow_field_key: str, flow_field_args: dict[str, object]):
        """
        Setup flow field provider

        Inputs:
            - flow_field_key: *: name of the flow field class name (case sensitive)
            - flow_field_args: *: arguments to make the flow field instance (keyword to keyword argument matching)
        """
        self.flow_field = FLOWFIELD_LOOKUP[flow_field_key](**flow_field_args)
