"""
Module for state-rate pairs for droplet heating and evaporation process
"""

from atom.data.data_group import RHSContext
from atom.models.film_transfer import FilmTransferBase
from atom.models.droplet_variation import DropletVariationBase

class HeatingEvaporation:
    """
    Module for droplet heating and evaporation process solution state and RHS
    
    Attributes:
        - film_transfer, droplet_variation: models
        - film_fracs: [tuple[string]] fractions from surfaces for films
        - state_names: [tuple[strings]] state names corresponding to the time rates of change computed
    """

    def __init__(self, film_transfer: FilmTransferBase, droplet_variation: DropletVariationBase):
        """
        Setup solution states to be used by the ODE system
        """
        #### Models used for RHS calculation
        self.film_transfer = film_transfer
        self.droplet_variation = droplet_variation
        #### Parameters needed for context construction
        self.film_fracs = self.film_transfer.film_fracs #[tuple[string]] fractions from surfaces for films
        self.state_names = self.droplet_variation.get_state_names() #[tuple[strings]] state names

    def calculate_rhs(self, rhs_context: RHSContext) -> dict[str, float]:
        """
        Compute rhs (time rates of change) for the states
            - RHSContext constructed by the top-level ODE system
        
        Inputs:
            - rhs_context: Top-level ODE's rhs context
        
        Outputs:
            - droplet_rates_dict: time rates of change of the states
        """
        #### Get film mass and heat transfer rates
        transfer_rates = self.film_transfer.film_transfer(rhs_context.droplet_state, rhs_context.flow_state, rhs_context.satura_state, rhs_context.film_state_dict) #[TransferRates]

        #### Get rates of changes
        droplet_rates = self.droplet_variation.calculate_droplet_variation(rhs_context.droplet_state, transfer_rates, rhs_context.liquid_state_lst) #[DropletRates]
        droplet_rates_flattened = self.droplet_variation.get_state_rates(droplet_rates)

        return {key: value for (key,value) in zip(self.state_names, droplet_rates_flattened, strict=True)}