"""Module holding data classes needed"""

from dataclasses import dataclass
import math as mh
import numpy as np

@dataclass(frozen=True)
class LiquidState:
    """Liquid properties at TP, SI"""
    T: float #[K] at what temperature is liquid state defined
    rho: float #[kg/m3]
    cp: float #[J/kg/K]
    h: float #[J/kg] specific enthalpy
    drho_dT: float #[kg/m3/K] for liquid density term in heating and evaporation calculation
    k: float #[W/m/K] liquid thermal conductivity
    mu: float #[Pa*s] dynamic viscosity

@dataclass(frozen=True)
class SaturaState:
    """Liquid saturation state properties at T, SI"""
    T_surf: float #[K] at what temperature is the saturation state defined
    P_vap: float #[Pa] surface vapor saturation partial pressure [Q1 quantity]
    h_vap: float #[J/kg] surface vapor specific enthalpy [Q1 quantity]
    sig: float #[N/m] surface tension at saturation state [Q0 or Q1 does not matter]

@dataclass(frozen=True)
class FlowState:
    """Flow or far-field state at a location"""
    T: float #[K] far-field gas temperature
    P: float #[Pa] far-field gas pressure (uniform at the current location)
    Xi_vap: float #Mass fraction or mixture fraction of vapor in the far field
    u: float #[m/s] local flow velocity in x
    v: float #[m/s] ... in y
    w: float #[m/s] ... in z

@dataclass(frozen=True)
class FilmState:
    """
    Film state between liquid surface and far field
        - Also contain derived surface/vapor state that need information about far field
    """
    # Requested weighting
    frac_from_surf: float #Fraction from the surface to inf to define average film state
    # Derived surface properties
    Xi_vap_surf: float #vapor mass fraction at the surface
    # Film properties
    T: float #[K] film temperature
    Xi_vap: float #Mass fraction of vapor at the average film
    B_M: float #Mass transfer number across the film
    mu: float #[Pa*s] Dynamic viscosity
    rho: float #[kg/m3]
    k: float #[W/m/K] thermal conductivity
    cp: float #[J/kg/K] average film specific heat
    D: float #[m2/s] diffusivity by mass fraction gradient
    Pr: float # Film Prandtl number
    Sc: float # Film Schmidt number
    # Vapor-only properties
    cp_vap: float #[J/kg/K] Vapor average cp value across the film for heat transfer calculation

@dataclass(frozen=True)
class DropletState:
    """
    State containing droplet information derive from the solution state
        - contain geometry, mass, location and velocity
    """
    r_s: float #[m] droplet surface radius
    m_tot: float #[kg] total droplet mass, need to be consistent with radius
    u: float #[m/s] local droplet velocity in x
    v: float #[m/s] ... in y
    w: float #[m/s] ... in z
    x: float #[m] droplet location
    y: float #[m]
    z: float #[m]

    @classmethod
    def construct_from_mass(cls, m_tot: float, liquid_state_lst: tuple[LiquidState, ...], mass_frac_lst: tuple[float, ...], *, u: float, v: float, w: float, x: float, y: float, z: float):
        """
        Construct the state directly from mass of droplet and shell density
            
        Inputs:
            - m_tot: total droplet mass
            - liquid_state_lst: tuple[LiquidState, ...], multi-shell properties (list, or other iterable container also works)
            - mass_frac_lst: tuple[float, ...],          ordered from the innermost to the outermost layer
            Key args below
            - u,v,w: droplet velocity
            - x,y,z: droplet location
        """
        if not (len(liquid_state_lst) == len(mass_frac_lst)):
            raise ValueError('liquid_state_lst and mass_frac_lst need to have matching dimension')
        r_s = ((3/(4*mh.pi))*sum((m_tot * mass_frac_cur)/liquid_state_cur.rho for (mass_frac_cur,liquid_state_cur) in zip(mass_frac_lst,liquid_state_lst)))**(1/3)
        return cls(r_s=r_s, m_tot=m_tot, u=u, v=v, w=w, x=x, y=y, z=z)

@dataclass(frozen=True)
class TransferRates:
    """
    Mass and heat flow rates through the film at the droplet surface
    """
    mdot_vs_out: float #[kg/s] vapour leaving the surface
    Qdot_s_in: float #[W] heat conducted into the surface
    Hdot_s_net_in: float #[W] net heat transfer into the surface, combining both vapor out and heat conduction effects above
    B_T: float # heat transfer number, exp(mdot_out_vs*cpv/(2*pi*kg*rs*Nu))-1

@dataclass(frozen=True)
class RHSContext:
    """
    All the state attributes shared at each call of RHS
        - One construction per call
        - film state dict is mutable so ensure no modules construct new film state to avoid an inconsistent state
    """
    t: float # [s] Current solution time
    liquid_state_lst: tuple[LiquidState, ...] # Multi-shell liquid states (corresponding to the modelled mass fraction list)
    droplet_state: DropletState # Droplet geometry, total mass, location, velocity ... etc
    satura_state: SaturaState # Surface state of the droplet
    film_state_dict: dict[str, FilmState] # average film properties at different abstract location (corresponding to the number of fracs from surface requested)
    flow_state: FlowState # Far-field flow thermal and velocity at the droplet location and current time (if applicable)

@dataclass(frozen=True)
class ParcelState:
    """
    A number of same-property droplets
        - Model and module independent
        - Minimum parameters required to define droplets
        - Pass into ode solver for initialization into more model specific solution state
        - Parcel information (n_drops, module_keys) is not solved by the ode and carried over unchanged by get_top_level_state, while maybe modified by system's events.
    """
    t: float #[s] simulation time stamp of this droplet
    module_keys: tuple[str, ...] # keys of the modules used to build the ode system integrating this parcel (hashable, picklable; only changed by event handlers)
    n_drops: float # number of physical droplets represented by this parcel (constant within an integration segment, only changed by event handlers)
    m_tot: float #[kg] total droplet mass, need to be consistent with radius
    T: float #[K] enthalpy averaged droplet temperature (loss multi-layer temperature information)
    x: float #[m] droplet location
    y: float #[m]
    z: float #[m]
    u: float #[m/s] droplet velocity
    v: float #[m/s]
    w: float #[m/s]

@dataclass(frozen=True)
class SegmentLog:
    """
    Solution log for each segment
        - include a starting and an ending parcel state
        - the evolution of module-layout-specific solutions state
    """
    t: np.ndarray #[s] simulation time stamps
    y: np.ndarray # solution states
    parcel_start: ParcelState # starting parcel state
    parcel_end: ParcelState # ending parcel state

    def __post_init__(self):
        self.t.flags.writeable = False
        self.y.flags.writeable = False
