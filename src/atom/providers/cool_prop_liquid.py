"""coolprop abstract state wrapper supplying liquid and saturation phase data"""

import CoolProp as cpr
from atom.data.data_group import LiquidState, SaturaState
from atom.data.constants import T_H_DATUM, P_H_DATUM

class CoolPropLiquid:
    """
    Coolprop abstract class wrapper for droplet liquid and saturation properties:

    Attributes:
        - fuel_type: str: fuel type used for the liquid
        - liq: coolprop liquid abstract state

    """

    STATE_EQ_MODEL = 'HEOS'

    def __init__(self,fuel_type):
        """
        Create abstract state
            fuel_type: str: single component, Ex: 'n-Dodecane', 'Ethanol'
        """
        self.fuel_type = fuel_type
        self.liq = cpr.AbstractState(self.STATE_EQ_MODEL,fuel_type)

    @classmethod
    def construct_with_ctg_datum(cls, fuel_type, ctg):
        """
        Create current class instance with the abstract state sharing the same h and s datums as cantera gas
            - Change coolProp's datum for the whole process
            - Leave ctg.gas at the datum state
        Inputs:
            - fuel_type: str: single component, Ex: 'n-Dodecane', 'Ethanol'
            - ctg: CanteraGas: use to generate datums h and s only
        
        Output:
            - cpl: CoolPropLiquid instance: with corrected abstract state for cool prop
        """
        # Set the common datum
        ctg.gas.TPY = T_H_DATUM, P_H_DATUM, ctg.Y_pure_fuel
        cpr.CoolProp.set_reference_state(fuel_type, ctg.gas.T, ctg.gas.density_mole*1e3, ctg.gas.enthalpy_mole/1e3, ctg.gas.entropy_mole/1e3)
        # Initialize instance
        cpl = cls(fuel_type)
        # Double check the datum is actually gas
        cpl.liq.update(cpr.PT_INPUTS, P_H_DATUM, T_H_DATUM)
        if cpl.liq.phase() != cpr.iphase_gas:
            raise ValueError(f'T_H_DATUM={T_H_DATUM} K P_H_DATUM={P_H_DATUM} Pa -> phase: {cpl.liq.phase()}')
        return cpl

    def liquid_update(self, T, P):
        """
        Set and obtain liquid form properties
            T: float: K: droplet temperature
            P: float: Pa: ambient thermodynamic pressure
        """
        # check to make sure pressure is subcritical
        if P >= self.liq.p_critical():
            raise ValueError(f'P={P} Pa -> supercritical condition')
        self.liq.update(cpr.PT_INPUTS, P, T) #Droplet liquid form
        # check to make sure droplet is still liquid phase
        if self.liq.phase() != cpr.iphase_liquid:
            raise ValueError(f'T={T} K P={P} Pa -> phase: {self.liq.phase()}')
        return LiquidState(T=T,rho=self.liq.rhomass(),cp=self.liq.cpmass(),h=self.liq.hmass(),drho_dT=self.liq.first_partial_deriv(cpr.iDmass, cpr.iT, cpr.iP),k=self.liq.conductivity(),mu=self.liq.viscosity())

    def liquid_update_hP(self, h, P):
        """
        Set and obtain liquid form properties from h and P
            h: float: J/kg: droplet enthalpy
            P: float: Pa: ambient thermodynamic pressure
        """
        # check to make sure pressure is subcritical
        if P >= self.liq.p_critical():
            raise ValueError(f'P={P} Pa -> supercritical condition')
        self.liq.update(cpr.HmassP_INPUTS, h, P) #Droplet liquid form
        # check to make sure droplet is still liquid phase
        if self.liq.phase() != cpr.iphase_liquid:
            raise ValueError(f'h={h} J/kg P={P} Pa -> phase: {self.liq.phase()}')
        return LiquidState(T=self.liq.T(),rho=self.liq.rhomass(),cp=self.liq.cpmass(),h=self.liq.hmass(),drho_dT=self.liq.first_partial_deriv(cpr.iDmass, cpr.iT, cpr.iP),k=self.liq.conductivity(),mu=self.liq.viscosity())

    def satura_update(self, T_surf):
        """
        Set and obtain liquid saturation state properties
            T_surf: float: K: droplet surface temperature
        """
        self.liq.update(cpr.QT_INPUTS, 1.0, T_surf) #Droplet saturation state
        return SaturaState(T_surf=T_surf,P_vap=self.liq.p(),h_vap=self.liq.hmass(),sig=self.liq.surface_tension())
