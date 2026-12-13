"""
Module for state-rate pairs for droplet heating and evaporation process
"""

from atom.data.data_group import RHSContext, TopLevelDropletState
from atom.models.film_transfer import FilmTransferBase
from atom.models.droplet_variation import DropletVariationBase
from atom.providers.cool_prop_liquid import CoolPropLiquid

class HeatingEvaporation:
    """
    Module for droplet heating and evaporation
        - combining droplet variation and film transfer
    
    Attributes:
        - film_transfer, droplet_variation: models
        - cpl: liquid properties provider
        - film_fracs: [tuple[string]] fractions from surfaces for films
        - state_names: [tuple[strings]] state names corresponding to the time rates of change computed
        - mass_frac_lst: tuple[float, ...]  droplet shells' mass fractions from inside out
    """

    def __init__(self, droplet_variation: DropletVariationBase, film_transfer: FilmTransferBase, cpl: CoolPropLiquid):
        """
        Module resolves droplet evolution from heating and evaporation processes

        Inputs:
            droplet_variation: govern state. droplet properties changes
            film_transfer: compute transfer processes
            cpl: calculate liquid properties for converting back to top-level state
        """
        #### Store models
        self.droplet_variation = droplet_variation
        self.film_transfer = film_transfer
        self.cpl = cpl
        #### Parameters for context
        self.state_names = self.droplet_variation.get_state_names() #[tuple[str, ...]] state names
        self.mass_frac_lst = self.droplet_variation.mass_frac_lst #tuple[float, ...] droplet shells' mass fractions from inside out
        self.film_fracs = self.film_transfer.film_fracs #[tuple[str, ...]] weighting fractions from surfaces for films

    def get_rates_of_change(self, rhs_context: RHSContext) -> tuple[float, ...]:
        """
        Rates of change of the solutions states
        
        Inputs:
            - rhs_context: Context or expanded derived state at the current RHS call
        
        Outputs:
            - time rates of change: tuple[float, ...] time rates of change matching the state vector
        """
        #### Get film mass and heat transfer rates
        transfer_rates = self.film_transfer.film_transfer(rhs_context.droplet_state, rhs_context.flow_state, rhs_context.satura_state, rhs_context.film_state_dict) #[TransferRates]

        #### Get rates of changes
        return self.droplet_variation.get_rates_of_change(rhs_context.droplet_state, transfer_rates, rhs_context.liquid_state_lst)

    def get_initial_state(self, top_level_droplet_state: TopLevelDropletState) -> tuple[float, ...]:
        """
        Based on an universal top-level droplet state, create current model-specific initial condition for the current share of solution state

        Inputs:
            - top_level_droplet_state: top-level droplet state to derive initial condition
        
        Outputs:
            - Initial conditions: tuple[float, ...] initial conditions for the state vector, same order
        """
        return self.droplet_variation.get_initial_state(top_level_droplet_state)

    def get_top_level_state(self, rhs_context: RHSContext) -> dict[str, float]:
        """
        Convert the context back into the top-level state

        Inputs:
            - rhs_context: Context or expanded derived state at the current RHS call
        
        Outputs:
            - Part of top-level droplet state: dict[str, float], key mapping
        """
        return self.droplet_variation.get_top_level_state(self.cpl, rhs_context.droplet_state, rhs_context.liquid_state_lst, rhs_context.flow_state)
