"""
Compute droplet variation due to film transfer of mass and enthalpy
"""

from atom.data.data_group import LiquidState, TransferRates, DropletState, ParcelState, FlowState
from atom.data.constants import STATE_MTOT, state_T_build
from atom.providers.cool_prop_liquid import CoolPropLiquid
import numpy as np

class DropletVariationBase:
    """
    Droplet process class holding the methods to compute droplet evolution
        - Only size and temperature, but not velocity and location
        - Assume fixed mass fraction distribution for the shells throughout the simulation
        - Base class contain method for a single shell uniform temperature model

    Attributes:
        - mass_frac_lst: instance attributes: match with number of shells
    """

    def __init__(self, m_tot_min: float):
        """
        Initialize the mass fraction list for the ode system to create context (e.g. how many shell liquid states are needed)
            - Multi-shell version need special design
            - Current model is only for single shell with no additional number of shell input

        Inputs:
            - m_tot_min: minimum droplet mass to trigger the stopping event for the integrator
        """
        #### Single shell uniform temperature model in this base class
        self.mass_frac_lst = (1.0,) #per-shell mass fraction: single shell takes full mass
        #### Log in minimum droplet mass threshold
        self.m_tot_min = m_tot_min # float: minimum droplet mass to trigger the stopping event for the integrator [kg]
        if self.m_tot_min <= 0.0:
            raise ValueError(f'Minimum droplet mass {self.m_tot_min} has to be larger than 0')

    def _get_total_mass_change_rate(self, mdot_out_net: float) -> float:
        """
        Get dmtot/dt for the full droplet
            - Generalized to multi-shell

        Inputs:
            mdot_out_net: Net mass flow rate leaving the full droplet surface [kg/s]
        
        Outputs:
            dmtot_dt: [kg/s] time rate of change of droplet mass
        """
        return -mdot_out_net

    def _get_shell_temperature_change_rate(self, liquid_state_i: LiquidState, mi: float, Hdot_in_net_i: float, dmi_dt: float) -> float:
        """
        Get dTi/dt for a single droplet shell
            - Generalized to multi-shell
        
        Inputs:
            - liquid_state_i: liquid state of the current shell i
            - mi: [kg]: mass of the current shell i
            - Hdot_in_net_i: [J/s] net inward enthalpy into shell i
            - dmi_dt: [kg/s] time rate of change of shell i
            
        Outputs:
            - dTi_dt: [K/s] time rate of change of temperature for a single shell
        """
        return (Hdot_in_net_i - liquid_state_i.h * dmi_dt)/(mi * liquid_state_i.cp) #[K/s]

    def get_rates_of_change(self, droplet_state: DropletState, transfer_rates: TransferRates, liquid_state_lst: tuple[LiquidState, ...]) -> tuple[float, ...]:
        """
        Get dmtot/dt and dTi/dt rates of change for the droplet and shells
            - Generalized to multi-shell
            - Assume a fixed mass fraction distribution
        
        Inputs:
            droplet_state: contains current droplet mass
            transfer_rates: contains current droplet surface heat transfer and mass transfer
            liquid_state_lst: tuple of liquid states for each shell of the droplet
        
        Outputs:
            time rates of change: tuple[float, ...] time rates of change of the state vector, same order
        """
        #### Sanity check
        if not(len(liquid_state_lst)==len(self.mass_frac_lst)):
            raise ValueError('Number of shell liquid states provided does not match with the modeled number of shell')
        
        #### Compute rates of changes of mass and temperature
        # Total mass
        dmtot_dt = self._get_total_mass_change_rate(transfer_rates.mdot_vs_out) #[float]: kg/s: time rate of change of the whole droplet mass
        # Get heat transfer in profile
        Hdot_in_net_lst = self._get_list_of_net_heat_transfer_in(droplet_state, transfer_rates, liquid_state_lst) #[tuple]: W, net heat into each shell
        if not(len(Hdot_in_net_lst)==len(self.mass_frac_lst)):
            raise ValueError('Number of computed shell net heat transfer in does not match with the modeled number of shell')
        # Temperature rate of change
        dT_dt_lst = []
        for i_shell in range(len(self.mass_frac_lst)):
            dT_dt_lst.append(self._get_shell_temperature_change_rate(liquid_state_lst[i_shell], self.mass_frac_lst[i_shell]*droplet_state.m_tot,\
                                                                     Hdot_in_net_lst[i_shell], self.mass_frac_lst[i_shell]*dmtot_dt))

        #### Return rhs corresponding to the state
        return (dmtot_dt,)+tuple(dT_dt_lst) #tuple[float, ...] Time rates of change of the state vector

    def get_state_names(self) -> tuple[str, ...]:
        """
        Construct solution state with total mass and layers of temperature matching with mass fraction list
            - Generalized to multi-shell
            - Although variable names are strings, they have to be declared inside 'constants'
        
        Outputs:
            - state_names: [tuple[string]]: names of solution state variables
        """
        return (STATE_MTOT,) + tuple(state_T_build(i) for i in range(len(self.mass_frac_lst)))

    def get_initial_state(self, parcel_state: ParcelState) -> tuple[float, ...]:
        """
        Based on a universal parcel state, create current model-specific initial condition for the current share of solution state
            - Generalized to multi-shell
            - Use top-level single average droplet temperature to create an uniform temperature profile

        Inputs:
            - parcel_state: parcel state to derive initial condition
        
        Outputs:
            - Initial condition: tuple[float, ...]: initial conditions matching the state vector
        """

        #### Return total mass and uniform temperature split
        return (parcel_state.m_tot,) + (parcel_state.T,)*len(self.mass_frac_lst) #tuple[float, ...] Initial state vector

    def get_top_level_state(self, cpl: CoolPropLiquid, droplet_state: DropletState, liquid_state_lst: tuple[LiquidState, ...], flow_state: FlowState) -> dict[str, float]:
        """
        Convert the context back into the parcel state
            - Generalized to multi-shell
            - Compute average droplet temperature by mass averaging across shells

        Inputs:
            - cpl: liquid properties calculator to combine enthalpies
            - droplet_state: contains current droplet mass
            - liquid_state_lst: tuple of liquid states for each shell of the droplet
            - flow_state: only used to extract pressure for the liquid properties calculation
        
        Outputs:
            - Part of parcel state: dict: key-value
              Only part of it because we cannot construct the full state here by this model or module alone
        """
        #### Calculate an average T
        h_droplet_ave = sum(mass_frac_i*liquid_state_i.h for (mass_frac_i, liquid_state_i) in zip(self.mass_frac_lst, liquid_state_lst, strict=True)) / sum(self.mass_frac_lst) # [float]:[J/kg]:average droplet enthalpy
        average_liquid_state = cpl.liquid_update_hP(h_droplet_ave, flow_state.P)
        return {'m_tot': droplet_state.m_tot, 'T': average_liquid_state.T}

    #### Customized functions likely varied for derived class beside constructor
    def _get_list_of_net_heat_transfer_in(self, droplet_state: DropletState, transfer_rates: TransferRates, liquid_state_lst: tuple[LiquidState, ...]) -> tuple[float, ...]:
        """
        Get the list of net heat transfer in into each shell of the droplet
            - Multi-shell versions need special design
            - Current model simulate single shell uniform temperature case
              Film net heat transfer in all goes into that one single shell/body
            - Shells are order from inside(first) out(last)

        Inputs:
            droplet_state: contains current droplet mass
            transfer_rates: contains current droplet surface heat transfer and mass transfer
            liquid_state_lst: tuple of liquid states for each shell of the droplet
        
        Outputs:
            Hdot_in_net_lst: [W]: net heat transfer into each droplet shell
        """
        return (transfer_rates.Hdot_s_net_in,)

    def event_catch_small_droplet(self, t: float, state: np.ndarray, parcel_state_ini: ParcelState) -> float:
        """
        Integration event: when droplet mass lower than certain threshold, terminate the solution process.
            - Multi-shell versions may need special design
            - state[0] is the current droplet mass

        Inputs:
            - t: current simulation time.
            - state: current model-level solution state.  Same order and size as self.get_state_names.
            - parcel_state_ini: initial parcel state from the start of ode integration.
            
        Output:
            - Event threshold: Crossing from positive to negative means droplet mass drops below threshold value.
        """
        return state[0] - self.m_tot_min
    event_catch_small_droplet.terminal = True
    event_catch_small_droplet.direction = -1

    def event_handler_small_droplet(self, t_fin: float, state_fin: np.ndarray, parcel_state_fin: ParcelState,
                                    droplet_state_fin: DropletState, transfer_rates_fin: TransferRates, liquid_state_lst_fin: tuple[LiquidState, ...]) -> tuple[ParcelState, ...]:
        """
        Event handler for event_catch_small_droplet
            - Multi-shell versions may need special design
            - Treatment of the small droplet once integration is intercepted

        Inputs: (Standard input format when an event is caught. None are used in the current case) 
                (All states are consistently at the time the event is caught.)
            - t_fin: time when the event is caught
            - state_fin: Model-level solution state.  Same order and size as self.get_state_names.
            - parcel_state_fin: Parcel state.
            - droplet_state_fin: Contains droplet mass
            - transfer_rates_fin: Contains droplet surface heat transfer and mass transfer
            - liquid_state_lst_fin: Tuple of liquid states for each shell of the droplet

        Outputs: (Standard output format for child parcels to be restarted)
            - parcel_state_new_lst: New parcels to be put into restart list
                - Empty: in this case, nothing needs to restart and simulation ends.
        """
        return ()

    def get_events(self) -> tuple:
        """
        Collect all model-level events used
            - Multi-shell versions may need different events for collection
            - All events take the same three-element inputs as the ode-system-level rate-of-change calculation
            
        Outputs:
            - model events: all events from the current model
        """
        return (self.event_catch_small_droplet, )

    def get_event_handlers(self) -> tuple:
        """
        Collect all model-level event handlers
            - Multi-shell versions may need different events for collection
            - All event handlers take the same context as the model-level get rates of change, along with solution state share and parcel state. All states at the time of event caught.
                - This is because, after an event got caught, final solution state can be used to generate detailed context to allow detailed event post treatments.
            - handlers has to be arranged in the same order as get_events
                
        Outputs:
            - model event handlers: all event handlers from the current model
        """
        return (self.event_handler_small_droplet,)
