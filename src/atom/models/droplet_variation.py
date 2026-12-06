"""
Compute droplet variation due to film transfer of mass and enthalpy
"""

from atom.data.data_group import LiquidState, TransferRates, DropletState, DropletRates
from atom.data.constants import STATE_MTOT,state_T_build

class DropletVariationBase:
    """
    Droplet process class holding the methods to compute droplet evolution
        - Only size and temperature, but not velocity and location
        - Assume fixed mass fraction distribution for the shells throughout the simulation
        - Base class contain method for a single shell uniform temperature model
    """

    # Single shell uniform temperature model in this base class
    mass_frac_lst = (1.0,) #per-shell mass fraction: single shell takes full mass

    def _get_total_mass_change_rate(self, mdot_out_net: float) -> float:
        """
        Get dmtot/dt for the full droplet

        Inputs:
            mdot_out_net: Net mass flow rate leaving the full droplet surface [kg/s]
        
        Outputs:
            dmtot_dt: [kg/s] time rate of change of droplet mass
        """
        return -mdot_out_net

    def _get_shell_temperature_change_rate(self, liquid_state_i: LiquidState, mi: float, Hdot_in_net_i: float, dmi_dt: float) -> float:
        """
        Get dTi/dt for a single droplet shell
        
        Inputs:
            - liquid_state_i: liquid state of the current shell i
            - mi: [kg]: mass of the current shell i
            - Hdot_in_net_i: [J/s] net inward enthalpy into shell i
            - dmi_dt: [kg/s] time rate of change of shell i
            
        Outputs:
            - dTi_dt: [K/s] time rate of change of temperature for a single shell
        """
        return (Hdot_in_net_i - liquid_state_i.h * dmi_dt)/(mi * liquid_state_i.cp) #[K/s]

    def calculate_droplet_variation(self, droplet_state: DropletState, transfer_rates: TransferRates, liquid_state_lst: tuple[LiquidState, ...]) -> DropletRates:
        """
        Get dmtot/dt and dTi/dt for the droplet and shells
            - Assume a fixed mass fraction distribution
        
        Inputs:
            droplet_state: contains current droplet mass
            transfer_rates: contains current droplet surface heat transfer and mass transfer
            liquid_state_lst: tuple of liquid states for each shell of the droplet
        
        Outputs:
            droplet_rates: time rates of change of current droplet temperatures profile and total mass
        """
        #### Sanity check
        if not(len(liquid_state_lst)==len(self.mass_frac_lst)):
            raise ValueError('Number of shell liquid states provided does not match with the modeled number of shell')
        
        #### Compute rates of changes of mass and temperature
        # Total mass
        dmtot_dt = self._get_total_mass_change_rate(transfer_rates.mdot_vs_out)
        # Get heat transfer in profile
        Hdot_in_net_lst = self._get_list_of_net_heat_transfer_in(droplet_state, transfer_rates, liquid_state_lst)
        if not(len(Hdot_in_net_lst)==len(self.mass_frac_lst)):
            raise ValueError('Number of computed shell net heat transfer in does not match with the modeled number of shell')
        # Temperature rate of change
        dT_dt_lst = []
        for i_shell in range(len(self.mass_frac_lst)):
            dT_dt_lst.append(self._get_shell_temperature_change_rate(liquid_state_lst[i_shell], self.mass_frac_lst[i_shell]*droplet_state.m_tot,\
                                                                     Hdot_in_net_lst[i_shell], self.mass_frac_lst[i_shell]*dmtot_dt))
        return DropletRates(dmtot_dt=dmtot_dt, dT_dt_lst=tuple(dT_dt_lst))

    def _get_list_of_net_heat_transfer_in(self, droplet_state: DropletState, transfer_rates: TransferRates, liquid_state_lst: tuple[LiquidState, ...]) -> tuple[float, ...]:
        """
        Get the list of net heat transfer in into each shell of the droplet
            - Current model simulate single shell uniform temperature case

        Inputs:
            droplet_state: contains current droplet mass
            transfer_rates: contains current droplet surface heat transfer and mass transfer
            liquid_state_lst: tuple of liquid states for each shell of the droplet
        
        Outputs:
            Hdot_in_net_lst: [W]: net heat transfer into each droplet shell
        """
        return (transfer_rates.Hdot_s_net_in,)

    #### Data interfaces with modules

    def get_state_names(self) -> tuple[str, ...]:
        """
        Construct solution state with total mass and layers of temperature matching with mass fraction list
        
        Outputs:
            - state_names: [tuple[string]]: names of solution state variables
        """
        return (STATE_MTOT,) + tuple(state_T_build(i) for i in range(len(self.mass_frac_lst)))

    def get_state_rates(self, droplet_rates: DropletRates) -> tuple[float, ...]:
        """
        Organize the rates of changes into a tuple corresponding to the state names
            
        Inputs:
            - droplet_rates: rates of changes from the current model

        Outputs:
            - droplet_rates_lst: [tuple[float]]: flattened rates of change positionally corresponding to the state names
        """
        return (droplet_rates.dmtot_dt,) + droplet_rates.dT_dt_lst
