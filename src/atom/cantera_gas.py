"""Simplified cantera gas phase solution with only transport+thermal and only the species needed for film transport calculation. SI units """

import cantera as ct
import numpy as np

class CanteraGas:
    """
    Transport+thermal gas phase solutions:
        - Reduced size with only species involved in non-reacting process
        - Only accept single component fuel

    Attributes:
        - gas: simplified cantera solution
        - Y_pure_fuel,Y_pure_oxid: arr: mass fractions
        - MW_pure_fuel,MW_pure_oxid: double: molecular weights
        - idx_pure_fuel_comp: int: Index of the single fuel component used to extract diffusivity

    """
    
    #### Class settings
    TRANSPORT_MODEL = 'mixture-averaged'
    THERMO = 'ideal-gas'
    TREF = 298.15
    PREF = 101325.0

    #### Construct simplified cantera gas solution
    def __init__(self,reac_mech,X_pure_fuel,X_pure_oxid):
        """
            Construct simplified cantera gas solution
            - reac_mech: full reaction mechanism yaml file, can contain extra species to be reduced
            - X_pure_fuel,X_pure_oxid: str: pure fuel and oxidizer mole fraction
        """
        #### Extract nontrivial species
        gas = ct.Solution(reac_mech)
        gas.TPX = self.TREF , self.PREF , X_pure_fuel
        Y_pure_fuel = gas.Y
        # Ensure single component fuel
        if np.count_nonzero(Y_pure_fuel) != 1:
            raise ValueError('X_pure_fuel must be a single component fuel in the current model')
        fuel_spe_str = gas.species_names[np.flatnonzero(Y_pure_fuel)[0]] #[str] fuel component name
        # Get oxidizer composition
        gas.TPX = self.TREF , self.PREF , X_pure_oxid
        Y_pure_oxid = gas.Y
        # Get nontrivial components
        idx_nontrivial_spe = np.nonzero(Y_pure_fuel+Y_pure_oxid)[0]
        species_reduced = [gas.species(gas.species_names[i]) for i in idx_nontrivial_spe]
        #### Contruct simplified gas solution
        self.gas = ct.Solution(thermo=self.THERMO, transport_model=self.TRANSPORT_MODEL, species=species_reduced)
        self.Y_pure_fuel = Y_pure_fuel[idx_nontrivial_spe]
        self.Y_pure_oxid = Y_pure_oxid[idx_nontrivial_spe]
        self.gas.TPY = self.TREF, self.PREF, self.Y_pure_fuel
        self.MW_pure_fuel = self.gas.mean_molecular_weight
        self.gas.TPY = self.TREF, self.PREF, self.Y_pure_oxid
        self.MW_pure_oxid = self.gas.mean_molecular_weight
        self.idx_pure_fuel_comp = self.gas.species_index(fuel_spe_str) #Index of the single fuel component used to extract diffusivity
