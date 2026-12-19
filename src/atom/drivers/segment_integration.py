"""
Driver: integrate one parcel segment with solve_ivp
"""

import numpy as np
from scipy.integrate import solve_ivp
from atom.assemblies.ode_system import ODESystem
from atom.data.data_group import ParcelState, SegmentLog
from atom.data.constants import RTOL_SOL, get_atol_sol
from atom.data.error_handle import SegmentIntegrationError
from atom.providers.flow_field import FlowFieldBase
from atom.providers.cantera_gas import CanteraGas
from atom.providers.cool_prop_liquid import CoolPropLiquid

def ode_integration(t_end: float, parcel_state: ParcelState, all_modules_dict: dict[str, object],\
                    flow_field: FlowFieldBase, cpl: CoolPropLiquid, ctg: CanteraGas, 
                    ode_system_cache: dict[tuple[str, ...], tuple[ODESystem, tuple[object, ...], tuple[object, ...]]]) -> tuple[SegmentLog, tuple[ParcelState, ...]]:
    """
    Integrate one parcel over one segment, from parcel_state.t until t_end or a terminal event
        - The ode system is built fresh from the parcel's module_keys that will be sorted, or reused if the same module layout has been recorded inside ode_system_cache.
        - ode_system_cache will collect the current type of ode system if freshly built.
        - Accept parcel violating events before the integration even starts. Handler will be called without integration with a placeholder start-end points state log. Logging a zero integration time duration.
        - Pre-integration check requires event.direction != 0 (an event with direction 0 is never caught before integration).
        - LSODA solver with tolerances recorded in 'constants'
        - Ends by time limit assumes no new parcel, while that by terminal event might have new parcels.
        - If two events simultaneously fire the termination, the first one from the event list is activated.
        - The caller must catch 'SegmentIntegrationError' (raised when LSODA fails) and log the starting parcel state it carries, so no mass disappears silently.
        - Other errors raised are treated as bug.

    Inputs:
        - t_end: [s] Simulation final time to stop the segment (Typically used as a maximum time limit for the whole multi-parcels simulation)
        - parcel_state: starting parcel state
        - all_modules_dict: every available modules, keyed by module key. Need to pre-construct all modules needed for the whole multi-parcels simulation once upfront to be shared here.
        - flow_field: gas flow field provider
        - cpl: liquid property provider
        - ctg: gas property provider
        - ode_system_cache: previously constructed ode systems that are stored using sorted module keys(A layout).
                            dict[ tuple[sorted module layout] -> (the ode system, (event, ...), (event handler, ...)) ]
                            The key the whole tuple. ODE system already exists can be reused here. Newly make system will be cached in too.

    Outputs:
        - segment_log: SegmentLog: Evolution, starting, and ending points of the current segment
        - parcel_state_new_lst: tuple[ParcelState, ...]: New parcels to be put back into the queue for pool running. If empty then nothing need to be restarted.
    """
    #### Check time span (backward integration would silently return a normal-looking log)
    if t_end < parcel_state.t:
        raise ValueError(f't_end = {t_end} is before the parcel start t = {parcel_state.t}. Starting parcel: {parcel_state}')

    #### Construct ODE system from the parcel information
    module_keys = tuple(sorted(parcel_state.module_keys)) # tuple[str, ...] ordered modules keys
    if module_keys in ode_system_cache:
        (ode_system, events, event_handlers) = ode_system_cache[module_keys] # Directly reuse the ode system from cache
    else:
        # Create new system
        modules = tuple(all_modules_dict[module_key] for module_key in module_keys) # tuple[object, ...] list of modules used by this parcel to build a new system
        ode_system = ODESystem(modules, flow_field, cpl, ctg) # An ode system specifically for this parcel's module layout
        # Create new event and handler
        events = ode_system.get_events() # tuple[function, ...] with Event signature: (t: float, state: np.ndarray, parcel_state_ini: ParcelState) -> float)
        event_handlers = ode_system.get_event_handlers() # tuple[function, ...] with Handler signature: (t_fin: float, state_fin: np.ndarray, parcel_state_fin: ParcelState) -> tuple[ParcelState, ...]
        # Cache the new system
        ode_system_cache[module_keys] = (ode_system, events, event_handlers)
    # construct the initial solution state
    initial_state = np.array(ode_system.get_initial_state(parcel_state)) # np.ndarray[float], initial state corresponding to the state variables
    initial_state.flags.writeable = False # avoid overwritten

    #### Collect events for pre-integration checks
    for (event, event_handler) in zip(events, event_handlers, strict=True):
        if event.terminal and (event(parcel_state.t, initial_state, parcel_state) * event.direction) > 0: # Event fired before integration (Need restart)
            # Record down a final parcel state and a placeholder segment (to be returned)
            segment_log = SegmentLog(t=np.array([parcel_state.t,parcel_state.t]), y=np.array([initial_state, initial_state]).T, parcel_start=parcel_state, parcel_end=parcel_state)
            # Fire the handler
            parcel_state_new_lst = event_handler(parcel_state.t, initial_state, parcel_state) # tuple[ParcelState, ...] new parcels to be continuously simulated
            return (segment_log, parcel_state_new_lst) # New parcels: Not empty then collect into total pool. Empty then terminate and no additional treatment

    #### Absolute tolerance per solution state (same order as the solution state)
    atol_sol_lst = get_atol_sol(ode_system.state_map) # tuple[float, ...] Absolute tolerance list

    #### Integrate through the system
    ode_system.count_calls = 0 # Reset call counts to 0 for catching stuck integration
    sol = solve_ivp(ode_system.get_rates_of_change,
                    (parcel_state.t, t_end),
                    initial_state,
                    method='LSODA',
                    t_eval=None, # solver decides on time stamps
                    dense_output=False, # not computing continous solution
                    events=events,
                    args=(parcel_state,),
                    rtol=RTOL_SOL,
                    atol=atol_sol_lst)
    ode_system.count_calls = 0 # Reset call counts to 0 for catching stuck integration

    #### Results collection
    if sol.status == -1 or not np.all(np.isfinite(sol.y[:, -1])):
        # Report integration error (Remember to catch this through exception and log the failed parcel)
        raise SegmentIntegrationError(f'ODE system integration error: {sol.message} Final state: {sol.y[:, -1]} at t = {sol.t[-1]} (target t_end = {t_end}). Starting parcel: {parcel_state}' , parcel_state)
    else:
        # Always log the current segment regardless
        parcel_state_fin = ode_system.get_top_level_state(sol.t[-1], sol.y[:, -1], parcel_state)
        segment_log = SegmentLog(t=sol.t, y=sol.y, parcel_start=parcel_state, parcel_end=parcel_state_fin)
        if sol.status == 0:
            # Solution finished by time limit
            return (segment_log, ()) # () for no new parcel to restart
        else: # sol.status == 1 assumed
            # Solution finished by catching an event
            # check on which event fire and use its event handler
            for (t_sol_event_lst, event, event_handler) in zip(sol.t_events, events, event_handlers, strict=True):
                if event.terminal and t_sol_event_lst.size > 0 and t_sol_event_lst[-1] == sol.t[-1]:
                    # handle the event
                    parcel_state_new_lst = event_handler(sol.t[-1], sol.y[:,-1], parcel_state_fin) # tuple[ParcelState, ...] new parcels to be continuously simulated
                    return (segment_log, parcel_state_new_lst)
            else:
                raise RuntimeError(f'Cannot find which event got fired. Fired at t = {sol.t[-1]} (target t_end = {t_end}). Starting parcel: {parcel_state}')
