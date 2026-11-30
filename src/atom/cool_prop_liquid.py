"""coolprop abstract state wrapper supplying liquid and saturation phase data"""

import CoolProp as cpr
from dataclasses import dataclass

@dataclass
class LiquidProps:
    """Liquid properties at TP, SI"""
    rho: float #[kg/m3]
    cp: float #[J/kg/K]
    h: float #[J/kg] specific enthalpy
    drho_dT: float #[kg/m3/K] for liquid density term in heating and evaporation calculation
    k: float #[W/m/K] liquid thermal conductivity
    mu: float #[Pa*s] dynamic viscosity

@dataclass
class SaturaProps:
    """Liquid saturation state properties at T, SI"""
    P: float #[Pa] surface vapor saturation partial pressure [Q1 quantity]
    h: float #[J/kg] surface vapor specific enthalpy [Q1 quantity]
    sig: float #[N/m] surface tension at saturation state [Q0 or Q1 does not matter]

class CoolPropLiquid:
    """
    Coolprop abstract class wrapper for droplet liquid and saturation properties:

    Attributes:
        - fuel_type: str: fuel type used for the liquid
        - liq: coolprop liquid abstract state
        - P: constant pressure

    """

    STATE_EQ_MODEL = 'HEOS'

    def __init__(self,fuel_type,P):
        """
        Create abstract state
            fuel_type: str: single component, Ex: 'n-Dodecane', 'Ethanol'
            P: float: Pa: constant thermodynamic pressure
        """
        self.fuel_type = fuel_type
        self.liq = cpr.AbstractState(self.STATE_EQ_MODEL,fuel_type)
        self.P = P
        # check for supercritical condition
        if self.P >= self.liq.p_critical():
            raise ValueError(f'P={self.P} Pa -> supercritical condition')

    def liquid_update(self, T):
        """
        Set and obtain liquid form properties
            T: float: K: droplet temperature
        """
        self.liq.update(cpr.PT_INPUTS, self.P, T) #Droplet liquid form
        # check to make sure droplet is still liquid phase
        if self.liq.phase() != cpr.iphase_liquid:
            raise ValueError(f'T={T} K P={self.P} Pa -> phase: {self.liq.phase()}')
        return LiquidProps(rho=self.liq.rhomass(),cp=self.liq.cpmass(),h=self.liq.hmass(),drho_dT=self.liq.first_partial_deriv(cpr.iDmass, cpr.iT, cpr.iP),k=self.liq.conductivity(),mu=self.liq.viscosity())

    def satura_update(self, T):
        """
        Set and obtain liquid saturation state properties
            T: float: K: droplet surface temperature
        """
        self.liq.update(cpr.QT_INPUTS, 1.0, T) #Droplet saturation state
        return SaturaProps(P=self.liq.p(),h=self.liq.hmass(),sig=self.liq.surface_tension())
