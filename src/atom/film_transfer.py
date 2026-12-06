"""
Compute mass and enthalpy transfer rates in the film
"""

from atom.data_group import FilmState, DropletState, FlowState, SaturaState, TransferRates
import math as mh

class FilmTransferBase:
    """
    Part of the evaporation and heating calculation for droplet
        - compute the rates of transfer of mass and enthalpy
        - contain a baseline no-slip(No forced convection) Stefan setup
    """

    def _stefan_transfer(self, droplet_state: DropletState, flow_state: FlowState, satura_state: SaturaState, film_state_1_3: FilmState, Sh: float, Nu: float) -> TransferRates:
        """
        Base Stefan framework to compute mass and heat conduction transfer rate at the droplet surface
            - provided Sh and Nu are known

        Inputs:
            - droplet_state: droplet state at the time of transfer properties evaluation
            - flow_state: flow state at the far field
            - satura_state: droplet surface saturation state
            - film_state_1_3: film state properties at the 1/3 frac_from_surf
            - Sh: 2R/delta_m: with or without blowing thickening effect
            - Nu: 2R/delta_T: ...
        
        Outputs:
            - transfer_rates: transfer rates in film
        """

        #### Sanity checks
        if not mh.isclose(film_state_1_3.frac_from_surf, 1/3, rel_tol=1e-6):
            raise ValueError(f'film_state_1_3 is at {film_state_1_3.frac_from_surf} fraction from surface')
        #### Surface vapor mass transfer
        mdot_vs_out = 2*mh.pi*droplet_state.r_s * Sh * film_state_1_3.rho*film_state_1_3.D * mh.log1p(film_state_1_3.B_M)
        #### Surface heat conduction
        if mdot_vs_out == 0:
            Qdot_s_in = 2*mh.pi*droplet_state.r_s * Nu * film_state_1_3.k * (flow_state.T - satura_state.T_surf)
            B_T = 0.0 #Thermal transfer number
        else:
            B_T = mh.expm1((mdot_vs_out * film_state_1_3.cp_vap) / (2*mh.pi*film_state_1_3.k * droplet_state.r_s * Nu))
            Qdot_s_in = (mdot_vs_out * film_state_1_3.cp_vap * (flow_state.T - satura_state.T_surf))/B_T
        #### Compute also the net heat transfer in, not just the conduction part
        Hdot_s_net_in = Qdot_s_in - mdot_vs_out*satura_state.h_vap # [J/s] net surface heat transfer in
        return TransferRates(mdot_vs_out=mdot_vs_out, Qdot_s_in=Qdot_s_in, Hdot_s_net_in=Hdot_s_net_in, B_T=B_T)

    def film_transfer(self, droplet_state: DropletState, flow_state: FlowState, satura_state: SaturaState, film_state_1_3: FilmState) -> TransferRates:
        """
        Wrapper around _stefan_transfer to implement film theory with special model
            - Stefan model with no slip

        Inputs:
            - droplet_state: droplet state at the time of transfer properties evaluation
            - flow_state: flow state at the far field
            - satura_state: droplet surface saturation state
            - film_state_1_3: film state properties at the 1/3 frac_from_surf
        
        Outputs:
            - transfer_rates: transfer rates in film
        """
        #### Sh and Nu for no slip
        Sh, Nu = 2., 2.
        return self._stefan_transfer(droplet_state, flow_state, satura_state, film_state_1_3, Sh, Nu)

class FilmTransferSpalding(FilmTransferBase):
    """
    Part of the evaporation and heating calculation for droplet
        - compute the rates of transfer of mass and enthalpy
        - contain Spalding setup with correlation based forced convection with no film thickening effects
    """

    def film_transfer(self, droplet_state: DropletState, flow_state: FlowState, satura_state: SaturaState, film_state_1_3: FilmState) -> TransferRates:
        """
        Wrapper around _stefan_transfer to implement film theory with special model
            - Spalding model with correlation based forced convection with no film thickening effects

        Inputs:
            - droplet_state: droplet state at the time of transfer properties evaluation
            - flow_state: flow state at the far field
            - satura_state: droplet surface saturation state
            - film_state_1_3: film state properties at the 1/3 frac_from_surf
        
        Outputs:
            - transfer_rates: transfer rates in film
        """
        #### Sh and Nu Correlations
        vel_rel_mag = mh.hypot(flow_state.u-droplet_state.u, flow_state.v-droplet_state.v, flow_state.w-droplet_state.w)
        Re = (vel_rel_mag* 2*droplet_state.r_s * film_state_1_3.rho) / film_state_1_3.mu
        Nu = 2.0 + 0.6 * mh.sqrt(Re) * film_state_1_3.Pr**(1/3)
        Sh = 2.0 + 0.6 * mh.sqrt(Re) * film_state_1_3.Sc**(1/3)
        return self._stefan_transfer(droplet_state, flow_state, satura_state, film_state_1_3, Sh, Nu)