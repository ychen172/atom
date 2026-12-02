"""Module holding data classes needed"""

from dataclasses import dataclass

@dataclass(frozen=True)
class LiquidProps:
    """Liquid properties at TP, SI"""
    rho: float #[kg/m3]
    cp: float #[J/kg/K]
    h: float #[J/kg] specific enthalpy
    drho_dT: float #[kg/m3/K] for liquid density term in heating and evaporation calculation
    k: float #[W/m/K] liquid thermal conductivity
    mu: float #[Pa*s] dynamic viscosity

@dataclass(frozen=True)
class SaturaProps:
    """Liquid saturation state properties at T, SI"""
    P: float #[Pa] surface vapor saturation partial pressure [Q1 quantity]
    h: float #[J/kg] surface vapor specific enthalpy [Q1 quantity]
    sig: float #[N/m] surface tension at saturation state [Q0 or Q1 does not matter]