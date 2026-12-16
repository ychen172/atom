"""
Module for state-rate pairs for droplet heating and evaporation process
"""

from atom.data.data_group import RHSContext, ParcelState
from atom.models.film_transfer import FilmTransferBase
from atom.models.droplet_variation import DropletVariationBase
from atom.providers.cool_prop_liquid import CoolPropLiquid
import numpy as np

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
        self.state_names = self.droplet_variation.get_state_names() #tuple[str, ...] state names. In this modules, state is fully from the droplet variation model.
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
        transfer_rates = self.film_transfer.film_transfer(rhs_context.droplet_state, rhs_context.flow_state, rhs_context.satura_state, rhs_context.film_state_dict) #[TransferRates] keep in sync with get_event_handlers

        #### Get rates of changes
        return self.droplet_variation.get_rates_of_change(rhs_context.droplet_state, transfer_rates, rhs_context.liquid_state_lst)

    def get_initial_state(self, parcel_state: ParcelState) -> tuple[float, ...]:
        """
        Based on a universal parcel state, create current model-specific initial condition for the current share of solution state

        Inputs:
            - parcel_state: parcel state to derive initial condition
        
        Outputs:
            - Initial conditions: tuple[float, ...] initial conditions for the state vector, same order
        """
        return self.droplet_variation.get_initial_state(parcel_state)

    def get_top_level_state(self, rhs_context: RHSContext) -> dict[str, float]:
        """
        Convert the context back into the top-level state

        Inputs:
            - rhs_context: Context or expanded derived state at the current RHS call
        
        Outputs:
            - Part of parcel state: dict[str, float], key mapping
        """
        return self.droplet_variation.get_top_level_state(self.cpl, rhs_context.droplet_state, rhs_context.liquid_state_lst, rhs_context.flow_state)

    def get_events(self) -> tuple:
        """
        Collect the events from all models used

        Outputs:
            - Module events: all events from the current module
        """
        #### Create wrappers around each model event (Only droplet variation in this module)
        events = [] # All module events
        model = self.droplet_variation
        for event_raw_cur in model.get_events():
            # process raw event to take module-level state
            def event_cur(t: float, state: np.ndarray, parcel_state_ini: ParcelState, event_raw_cur=event_raw_cur) -> float:
                """
                Wrapper around event of each model to accept module-level state
                
                Inputs:
                    - t: current simulation time.
                    - state: current module-level solution state.  Same order and size as self.state_names.
                    - parcel_state_ini: initial parcel state from the start of ode integration.
                    Stored function parameters
                    - event_raw_cur: base function

                Outputs:
                    - Event threshold: value returned by the wrapped model event (crossing direction set by its direction attribute)
                """
                #### Wrapper using split-up solution state
                return event_raw_cur(t, state[:], parcel_state_ini) # For this module, module level state is same as droplet variation state
            event_cur.terminal = event_raw_cur.terminal
            event_cur.direction = event_raw_cur.direction
            events.append(event_cur)
        return tuple(events)

    def get_event_handlers(self) -> tuple:
        """
        Collect the event handlers from all models used
            - Each event handler takes the same model inputs as the model-level get_rates_of_change, along with the state share and parcel state.
            - The order of handlers has to match exactly with the order of events or else the wrong handler will be called.

        Outputs:
            - Module event handlers: all event handlers from the current module
        """
        #### Create wrappers around each model event handler (Only droplet variation in this module)
        event_handlers = [] # All module event handlers
        model = self.droplet_variation # The only event containing model at this point
        for event_handler_raw_cur in model.get_event_handlers():
            # process raw event handler to take module-level state and context
            def event_handler_cur(t_fin: float, state_fin: np.ndarray, parcel_state_fin: ParcelState, rhs_context_fin: RHSContext, event_handler_raw_cur=event_handler_raw_cur) -> tuple[ParcelState, ...]:
                """
                Wrapper around event handler of each model to accept module-level state and context
                
                Inputs: (All states are consistently at the time of event caught)
                    - t_fin: Simulation time.
                    - state_fin: Module-level solution state. Same order and size as self.state_names.
                    - parcel_state_fin: Parcel state.
                    - rhs_context_fin: Context or expanded derived state.
                    Stored function parameters
                    - event_handler_raw_cur: Base function.

                Outputs:
                    - parcel_state_new_lst: New parcels to be put into restart list. Empty if no restart.
                """
                #### Wrapper using split-up solution state and context
                transfer_rates_fin = self.film_transfer.film_transfer(rhs_context_fin.droplet_state, rhs_context_fin.flow_state, rhs_context_fin.satura_state, rhs_context_fin.film_state_dict) #[TransferRates] keep in sync with get_rates_of_change
                return event_handler_raw_cur(t_fin, state_fin, parcel_state_fin, rhs_context_fin.droplet_state, transfer_rates_fin, rhs_context_fin.liquid_state_lst)
            event_handlers.append(event_handler_cur)
        return tuple(event_handlers)
