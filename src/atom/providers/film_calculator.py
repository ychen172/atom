"""Compute droplet film properties"""

from atom.providers.cantera_gas import CanteraGas
from atom.data.data_group import SaturaState, FlowState, FilmState
from atom.data.constants import EPS_XI

class FilmCalculator:
    """
    Calculator to compute averaged film properties

    Attributes: 
        - ctg: reference to CanteraGas for gas phase calculation

    (Model)
    """

    def __init__(self, ctg: CanteraGas):
        """
        Construct with cantera gas thermtrans calculator wrapper
        
        Inputs:
            - ctg: reference to cantera thermtrans solution wrapper (CanteraGas)
        """
        self.ctg = ctg

    def get_film_state(self, sat_state: SaturaState, flo_state: FlowState, frac_from_surf: float) -> FilmState:
        """
        Obtain the film state

        Inputs:
            - sat_state: Liquid saturation state at the surface
            - flo_state: Flow state at the far field
            - frac_from_surf: Fraction from the surface to inf to define average film state
        
        Outputs:
            - film_state: Film state properties at the frac_from_surf
        """
        # Get surface vapor mass fraction (repeated each call)
        mole_frac_vap_surf = sat_state.P_vap/flo_state.P # surface molar fraction. Raoult: pure liquid, ideal gas (Psi = 1)
        mole_frac_vap_surf = min(mole_frac_vap_surf,1.0-EPS_XI) # clipping for over boiling
        Xi_vap_surf = mole_frac_vap_surf/(mole_frac_vap_surf + (1.0-mole_frac_vap_surf)*(self.ctg.MW_pure_oxid/self.ctg.MW_pure_fuel)) #float. vapor mass fraction at the surface
        # Use surface vapor mass fraction to get a film state for average vapor and mixture transport and thermal properties
        T_film = sat_state.T_surf + (flo_state.T - sat_state.T_surf) * frac_from_surf
        Xi_vap_film = Xi_vap_surf + (flo_state.Xi_vap - Xi_vap_surf) * frac_from_surf
        Y_film = Xi_vap_film * self.ctg.Y_pure_fuel + (1.0 - Xi_vap_film) * self.ctg.Y_pure_oxid #[array] the average mixture mass fraction at reference location
        B_M_film = (Xi_vap_surf - flo_state.Xi_vap)/(1.0 - Xi_vap_surf) # Mass transfer number across the film
        # First-level derived film properties
        self.ctg.gas.TPY = T_film, flo_state.P, Y_film
        mu_film = self.ctg.gas.viscosity #[Pa*s]
        rho_film = self.ctg.gas.density_mass #[kg/m3]
        k_film = self.ctg.gas.thermal_conductivity #[W/m/K]
        cp_film = self.ctg.gas.cp_mass #[J/kg/K]
        D_film = self.ctg.gas.mix_diff_coeffs_mass[self.ctg.idx_pure_fuel_comp] #[m2/s] _mass: pairs with the mass-fraction gradient (B_M)
        self.ctg.gas.TPY = T_film, flo_state.P, self.ctg.Y_pure_fuel
        cp_vap_film = self.ctg.gas.cp_mass #[J/kg/K] Vapor average cp value across the film for heat transfer calculation
        # Second-level derived film properties
        Pr_film = cp_film * mu_film / k_film
        Sc_film = mu_film / (rho_film * D_film)
        return FilmState(frac_from_surf=frac_from_surf,Xi_vap_surf=Xi_vap_surf,T=T_film,Xi_vap=Xi_vap_film,B_M=B_M_film\
                         ,mu=mu_film,rho=rho_film,k=k_film,cp=cp_film,D=D_film,Pr=Pr_film,Sc=Sc_film,cp_vap=cp_vap_film)
