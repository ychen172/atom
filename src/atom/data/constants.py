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

#### Top-level droplet state fields: must match TopLevelDropletState field names (checked in test_constants)
TOP_TIME = 't' #Simulation time stamp
TOP_MTOT = 'm_tot' #Total mass of the droplet
TOP_T = 'T' #Enthalpy averaged droplet temperature
TOP_X, TOP_Y, TOP_Z = 'x', 'y', 'z' #Droplet location
TOP_U, TOP_V, TOP_W = 'u', 'v', 'w' #Droplet velocity

#### Film calculation: fractions from surface
FILM_1_3 = '1_3'
FILM_1_2 = '1_2'
FILM_FRAC_VALUE_MATCH = {FILM_1_3: 1/3,\
                         FILM_1_2: 1/2,\
                        }
