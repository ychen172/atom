"""Shared constants"""

EPS_XI = 1e-7 # small mass or mole fraction
T_H_DATUM, P_H_DATUM = 400, 1000 # [K], [Pa]: Use to set common gas phase enthalpy datum between cantera and coolprop. If error raise due to non-gas-phase resulted, just lower pressure or raise temperature.