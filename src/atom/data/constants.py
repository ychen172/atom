"""Shared constants"""

import operator

EPS_XI = 1e-7 # small mass or mole fraction
T_H_DATUM, P_H_DATUM = 400, 1000 # [K], [Pa]: Use to set common gas phase enthalpy datum between cantera and coolprop. If error raise due to non-gas-phase resulted, just lower pressure or raise temperature.

#### ODE state variables
STATE_MTOT = 'm_tot' #Total mass of the droplet
STATE_X, STATE_Y, STATE_Z = 'x', 'y', 'z'
STATE_U, STATE_V, STATE_W = 'u', 'v', 'w'
# Prefix functions
_STATE_T_PREFIX = 'T_' #Temperature in different shell. e.g. T_0 for the innermost layer
def state_T_build(i:int)->str:
    return f'{_STATE_T_PREFIX}{operator.index(i)}' # operator.index: accept int and numpy int, raise TypeError for float

#### Film calculation: fractions from surface
FILM_1_3 = '1_3'
FILM_1_2 = '1_2'
FILM_FRAC_VALUE_MATCH = {FILM_1_3: 1/3,\
                         FILM_1_2: 1/2,\
                        }

#### ODE integration
RTOL_SOL = 1e-6
ATOL_TO_RTOL_RATIO = 1e-1
_A2RT = ATOL_TO_RTOL_RATIO*RTOL_SOL # Proportional to reference state value
# Absolute tolerance: atol = _A2RT*reference state value
ATOL_SOL_DICT = {_STATE_T_PREFIX: _A2RT*300.,\
                 STATE_MTOT: _A2RT*4.3e-13, # [kg] 10 um diameter jet fuel droplet (821 kg/m^3): 821*(pi/6)*(10e-6)^3
                 STATE_X: _A2RT*1e-2, STATE_Y: _A2RT*1e-2, STATE_Z: _A2RT*1e-2,\
                 STATE_U: _A2RT*10., STATE_V: _A2RT*10., STATE_W: _A2RT*10.,\
                } # every state must have an entry (get_atol_sol raises otherwise). T_i [K]: keyed by prefix, 300 K. m_tot [kg]: near-extinction droplet, 10 um jet fuel (821 kg/m^3), rtol controls above ~4.6 um. x, y, z [m]: 1 cm (venturi radius). u, v, w [m/s]: 10 m/s

def get_atol_sol(state_map: dict[str, int]) -> tuple[float, ...]:
    """
    Absolute tolerance of each solution state, in solution state order
        - Temperatures T_i read from temperature prefix
        - Other state read from state variable as key

    Inputs:
        - ODESystem.state_map: Mapping from state name to solution state index

    Outputs:
        - atol_sol_lst: absolute tolerance list matching with solution state
    """
    atol_sol = [0.]*len(state_map) # list[float], every entry set below
    for (state_name, idx_state) in state_map.items():
        if state_name.startswith(_STATE_T_PREFIX):
            atol_sol[idx_state] = ATOL_SOL_DICT[_STATE_T_PREFIX]
        elif state_name in ATOL_SOL_DICT:
            atol_sol[idx_state] = ATOL_SOL_DICT[state_name]
        else:
            raise KeyError(f"no absolute tolerance reference for state '{state_name}'; add it to ATOL_SOL_DICT")
    return tuple(atol_sol)

#### Integration used parameters
MAX_DDT_CALLS = 1e5
