"""
Top-level ODE system to be intergrated over time
"""

from atom.data.constants import STATE_MTOT, state_T_build, STATE_X, STATE_Y, STATE_Z, STATE_U, STATE_V, STATE_W, FILM_FRAC_VALUE_MATCH, MAX_DDT_CALLS
from atom.data.data_group import DropletState, RHSContext, ParcelState
from atom.data.error_handle import SegmentIntegrationError
from atom.providers.flow_field import FlowFieldBase
from atom.providers.cool_prop_liquid import CoolPropLiquid
from atom.providers.cantera_gas import CanteraGas
from atom.models.film_calculator import FilmCalculator
import numpy as np
import warnings
from dataclasses import replace

class ODESystem:
    """
    Top-level ODE system incorporating the physics from different modules
        - Create a solution state and update function for integration
        - Does not allow overlapping in state variables and their rates of change between different modules
        - At least one module is needed
        - Only one module is allowed to define mass_frac_lst
        - Ensure that each top-level state attribute can only be regenerated from one module
        - cpl must be constructed with construct_with_ctg_datum from the same ctg to ensure passing of vapor to gas enthalpy

    Attributes:
        - flow_field: FlowField instance to allow sampling of flow state
        - cpl, ctg: Liquid and gas data providers (cpl must be constructed with same datum. As above.)
        - film_calculator: Derived film data provider
        - modules: list or tuple of modules: The different modules utilized
        - state_index_breakpoints: tuple[int, ...] breakpoint indices from the state vector to extract per module slice of solution state. E.g. 2 var + 3 var -> [0, 2, 5]. Ordered.
        - state_map: dict[str, int]: mapping the state variable names to the positions in the state vector
        - film_fracs: tuple[str, ...]: union of film fractions needed by all modules used. Default to empty.
        - mass_frac_lst: tuple[float, ...] droplet shells' mass fractions from inside out. Default to None for uniform droplet.
        - T_indices: np.ndarray[intp]: indices of temperature shell layers from inside out. Empty for mass_frac_lst is None. If defined must match with the temperature attributes in the solution state.
        - count_calls: int: number of calls already done to rates of change to avoid stuck integration. Reset by driver.
        
    Modules requirements:
        - state_names: required: tuple[str, ...]
        - film_fracs: optional: tuple[str, ...]
        - mass_frac_lst: optional: tuple[float, ...]
        - get_rates_of_change(RHSContext) -> tuple[float, ...]: required. Match with state_names.
        - get_initial_state(ParcelState) -> tuple[float, ...]: required. Match with state_names.
        - get_top_level_state(RHSContext) -> dict[str, float]: required. At least an empty dictionary.
        - get_events() -> tuple[event function, ...]: required. At least return an empty tuple if no event from the current module.
        - get_event_handlers() -> tuple[event handler, ...]: required. Same length and order as get_events(). Each handler(t_fin, state_fin, parcel_state_fin, rhs_context_fin) -> tuple[ParcelState, ...].

    """

    def __init__(self, modules: tuple, flow_field: FlowFieldBase, cpl: CoolPropLiquid, ctg: CanteraGas):
        """
        Based on the modules used, collect data providers, modules, state information, needed parameters for context creation (e.g. film and droplet shells)

        Inputs:
            - modules: The modules needed for the current ode solution
            - flow_field: provides flow state sampling at a given location and time
            - cpl, ctg: provide liquid and gas property data
            - cpl: must be constructed with construct_with_ctg_datum from the same ctg to ensure passing of vapor to gas enthalpy
        """
        #### Collect providers
        self.flow_field = flow_field # Allow runtime sampling of flow state around the droplet
        self.cpl = cpl # Liquid data provider
        self.ctg = ctg # Gas data provider
        # Create data providing models
        self.film_calculator = FilmCalculator(self.ctg) # Combine liquid and gas data
        
        #### Collect modules and solution state information
        # Ensure at least one module is provided (Module by default has state)
        self.modules = modules # A list or tuple of modules to be used for this system
        if len(modules) <= 0:
            raise ValueError('At least one module needs to be provided for ODE system')
        # Create state name -> position index mapping (No state-attribute overlapping allowed)
        state_names = ()
        self.state_index_breakpoints = [int(0)] # tuple[int, ...] breakpoint indices from the total state vector to extract per-module state vector
        for module in modules:
            state_names += module.state_names # tuple[str, ...]
            self.state_index_breakpoints.append(int(self.state_index_breakpoints[-1]+len(module.state_names)))
        self.state_index_breakpoints = tuple(self.state_index_breakpoints) # E.g. 2 vars + 3 vars -> [0, 2, 5]
        if len(state_names) != len(set(state_names)): #Check for no overlapping
            raise ValueError(f'There are state names overlapping between modules: {state_names}')
        self.state_map = dict(zip(state_names, range(len(state_names)))) #dict[str,int] Mapping from state name (str) to the index in the state vector (Used to build context)
        
        #### Collect film fractions
        self.film_fracs = () # Default empty film fraction will lead to no film state generated (Ensure modules request what they need)
        for module in modules:
            if hasattr(module, 'film_fracs'):
                self.film_fracs += module.film_fracs # get film fractions if this module has one
        self.film_fracs = tuple(set(self.film_fracs)) # tuple[str, ...]: union film fractions
        # Check the film fractions are valid
        for film_frac in self.film_fracs:
            if film_frac not in FILM_FRAC_VALUE_MATCH:
                raise ValueError(f'Film fraction {film_frac} not declared in FILM_FRAC_VALUE_MATCH')
        
        #### Get droplet shell mass fractions and temperature indices for liquid state creation (Only one module is allowed to define the droplet shell mass fraction needed)
        # Get mass fraction list (Default None will be interpreted as (1,) for uniform droplet)
        self.mass_frac_lst = None # tuple[float, ...] droplet shells' mass fractions from inside out
        for module in modules:
            if hasattr(module, 'mass_frac_lst'):
                if self.mass_frac_lst is None:
                    self.mass_frac_lst = module.mass_frac_lst # This can only be declared by one module and one module only
                else:
                    raise ValueError('Droplet shell mass fractions are defined by more than one module')
        # Get corresponding temperature indices
        self.T_indices = []
        if self.mass_frac_lst is not None:
            # Need to ensure the mass fractions are the same size as the state temperatures declared
            if state_T_build(len(self.mass_frac_lst)) in self.state_map: # Test temperature state too long
                raise ValueError('State seems to consist of more shell temperature states than the shell mass fractions defined')
            for i_T in range(len(self.mass_frac_lst)):
                T_name = state_T_build(i_T)
                if T_name not in self.state_map: # Test temperature state too short
                    raise ValueError(f'{T_name} is not in state_map while shell mass fractions have length {len(self.mass_frac_lst)}')
                self.T_indices.append(self.state_map[T_name])
        # If no mass fraction then default to empty array for temperature index list. Single temperature will be read from top level instead.
        self.T_indices = np.array(self.T_indices, dtype=np.intp)
        self.T_indices.flags.writeable = False # np.ndarray[intp]: indices of temperature shell layers from inside out
        
        #### Report if defaults parameters for context were triggered
        if len(self.film_fracs) == 0:
            warnings.warn('No film fraction request. No film state will be generated in context', stacklevel=2)
        if self.mass_frac_lst is None: # T index list also empty for this case
            warnings.warn('No droplet shell mass fraction provided. Temperature read from top-level state directly for an uniform droplet by default.', stacklevel=2)

        #### Integration counter to catch integration got stuck
        self.count_calls = 0 #Reset this by driver before and after lsoda call

    def get_context(self, t: float, state: np.ndarray, parcel_state_def: ParcelState) -> RHSContext:
        """
        For each rhs call, create the solution context
            - Assume saturation state always computed from the outermost droplet shell temperature
            - Still use the parcel state to provide default information not provided by the solution state
        
        Inputs:
            - t: current simulation time
            - state: current solutions state vector
            - parcel_state_def: Default top-level state used to supply parameters not actively being solved by the ode but needed for context
        
        Outputs:
            - rhs_context: current derived context for rhs calculation
        """

        #### Collect current or default state attributes required to create the context
        if STATE_X in self.state_map: # Assume Y Z are consistent with X
            (x, y, z) = (state[self.state_map[STATE_X]], state[self.state_map[STATE_Y]], state[self.state_map[STATE_Z]])
        else:
            (x, y, z) = (parcel_state_def.x, parcel_state_def.y, parcel_state_def.z)
        if STATE_U in self.state_map: # Assume V W are consistent with U
            (u, v, w) = (state[self.state_map[STATE_U]], state[self.state_map[STATE_V]], state[self.state_map[STATE_W]])
        else:
            (u, v, w) = (parcel_state_def.u, parcel_state_def.v, parcel_state_def.w)
        if STATE_MTOT in self.state_map:
            m_tot = state[self.state_map[STATE_MTOT]]
        else:
            m_tot = parcel_state_def.m_tot
        if self.mass_frac_lst is not None: # Current state must have temperature list for the shells
            T_lst = tuple(state[self.T_indices]) # tuple[float, ...]: temperature for shells from inside out
            mass_frac_lst = self.mass_frac_lst
        else:
            T_lst = (parcel_state_def.T,) # single-layer default
            mass_frac_lst = (1.,)

        #### Sample flow state
        flow_state = self.flow_field.get_flow_state(t, x, y, z) # FlowState
        
        #### Construct liquid states and saturation state
        liquid_state_lst = tuple(self.cpl.liquid_update(T_cur, flow_state.P) for T_cur in T_lst) # tuple[LiquidState, ...] layered from inside out
        satura_state = self.cpl.satura_update(T_lst[-1]) # SaturaState: The last index is the outermost shell temperature
        
        #### Get droplet state
        droplet_state = DropletState.construct_from_mass(m_tot, liquid_state_lst, mass_frac_lst, u = u, v = v, w = w, x = x, y = y, z = z)
        
        #### Build film states (Default to an empty dictionary with no film state)
        film_state_dict = dict(zip(self.film_fracs, tuple(self.film_calculator.get_film_state(satura_state, flow_state, FILM_FRAC_VALUE_MATCH[film_frac_cur]) for film_frac_cur in self.film_fracs), strict=True)) #dict[str, FilmState]: film states

        return RHSContext(t=t, liquid_state_lst=liquid_state_lst, droplet_state=droplet_state, satura_state=satura_state, film_state_dict=film_state_dict, flow_state=flow_state)

    def get_initial_state(self, parcel_state_ini: ParcelState) -> tuple[float, ...]:
        """
        Get the initial solution state from an initial parcel state

        Inputs:
            - parcel_state_ini: initial parcel state to derive initial state vector
        
        Outputs:
            - initial_state: Initial conditions for the state vector. Same order and size as total solution state.
        """
        initial_state = () # tuple[float, ...]: combining ICs from modules in the state names order
        for module in self.modules:
            initial_state_added = module.get_initial_state(parcel_state_ini)
            if len(initial_state_added) != len(module.state_names):
                raise ValueError(f'Module {type(module).__name__} returns initial state vector not matching the size of its state vector')
            initial_state += initial_state_added
        return initial_state

    def get_rates_of_change(self, t: float, state: np.ndarray, parcel_state_def: ParcelState) -> tuple[float, ...]:
        """
        Get the rate of change of the solution state at each rhs call
        
        Inputs:
            - t: current simulation time (t)
            - state: current solutions state vector (y0)
            - parcel_state_def: top-level state used to provide context constructor with data not provided by state (args,) (Typical default parameters not solve by the ode)
        
        Outputs:
            - rates_of_change: time rates of change matching the state vector. Same order and size.
        """
        #### Update call counts
        self.count_calls += 1
        if self.count_calls > MAX_DDT_CALLS:
            raise SegmentIntegrationError(f'RHS call cap MAX_DDT_CALLS = {MAX_DDT_CALLS} exceeded (integration stuck) at t = {t}. Starting parcel: {parcel_state_def}' , parcel_state_def)

        #### Get context
        rhs_context = self.get_context(t, state, parcel_state_def) #RHSContext

        #### Get rates of change
        rates_of_change = () # tuple[float, ...] Rates of change corresponding to the state vector
        for module in self.modules:
            rates_of_change_added = module.get_rates_of_change(rhs_context)
            if len(rates_of_change_added) != len(module.state_names):
                raise ValueError(f'Module {type(module).__name__} returns rates of change vector not matching the size of its state vector')
            rates_of_change += rates_of_change_added
        return rates_of_change

    def get_top_level_state(self, t: float, state: np.ndarray, parcel_state_def: ParcelState) -> ParcelState:
        """
        Convert the context back into the parcel state
            - Based on a solution state at a given simulated time stamp, regenerate a new context and then convert the context back to the top-level state. 
            - Default part of the parcel state inputted will be carried over to the outputted parcel state.
            - Ensure that each top-level state attribute can only be regenerated from one module

        Inputs:
            - t: current simulation time
            - state: current solutions state vector
            - parcel_state_def: has to be the same used in get_rates_of_change generating t and state 
        
        Outputs:
            - parcel_state_fin: Updated parcel state from the current solution state and time. (Parameters not solved for are same as those in the inputted *_def one)
        """
        #### Get context
        rhs_context = self.get_context(t, state, parcel_state_def) #RHSContext

        #### Get the top-level state
        top_level_state_dict = {} # dict[str, float] combined top-level solution state in dictionary format
        top_level_state_dict['t'] = t
        for module in self.modules:
            top_level_state_cur = module.get_top_level_state(rhs_context) # dict[str, float]
            overlap_top_level_state_attributes = top_level_state_dict.keys() & top_level_state_cur.keys()
            if overlap_top_level_state_attributes: # If not empty, means top-level state repeated set by more than one modules
                raise ValueError(f'Top-level solution state {overlap_top_level_state_attributes} are repeated set by more than one module')
            top_level_state_dict = top_level_state_dict | top_level_state_cur
        return replace(parcel_state_def, **top_level_state_dict)

    def get_events(self) -> tuple:
        """
        Collect the events from all modules used

        Outputs:
            - System events: all events from the current ode system
        """
        #### Create wrappers around each module event
        events = [] # All system events
        for (idx_module, module) in enumerate(self.modules):
            for event_raw_cur in module.get_events():
                # process raw event to take system-level state
                def event_cur(t: float, state: np.ndarray, parcel_state_ini: ParcelState, event_raw_cur=event_raw_cur, idx_module=idx_module) -> float:
                    """
                    Wrapper around event of each module to accept system-level state

                    Inputs:
                        - t: current simulation time.
                        - state: current system-level solution state.  Same order and size as self.state_map.
                        - parcel_state_ini: initial parcel state from the start of ode integration.
                        Stored function parameters
                        - event_raw_cur: based function
                        - idx_module: index for solution vector extraction
                    
                    Outputs:
                        - Event threshold: value returned by the wrapped module event (crossing direction set by its direction attribute)
                    """
                    #### Wrapper using split-up solution state
                    return event_raw_cur(t, state[self.state_index_breakpoints[idx_module]:self.state_index_breakpoints[idx_module+1]], parcel_state_ini)
                event_cur.terminal = event_raw_cur.terminal
                event_cur.direction = event_raw_cur.direction
                events.append(event_cur)
        return tuple(events)

    def get_event_handlers(self) -> tuple:
        """
        Collect the event handlers from all modules used

        Outputs:
            - System event handlers: all event handlers from the current ode system
        """
        #### Create wrappers around each module event handler
        event_handlers = [] # All system event handlers
        for (idx_module, module) in enumerate(self.modules):
            if len(module.get_event_handlers()) != len(module.get_events()):
                raise ValueError(f'Module {idx_module}: number of event handlers does not match the number of events')
            for event_handler_raw_cur in module.get_event_handlers():
                # process raw event handler to take system-level state and context
                def event_handler_cur(t_fin: float, state_fin: np.ndarray, parcel_state_fin: ParcelState, event_handler_raw_cur=event_handler_raw_cur, idx_module=idx_module) -> tuple[ParcelState, ...]:
                    """
                    Wrapper around event handler of each module to accept system-level state and context

                    Inputs: (All states are consistently at the time of event caught)
                        - t_fin: Simulation time.
                        - state_fin: System-level solution state. Same order and size as self.state_map.
                        - parcel_state_fin: Parcel state.
                        Stored function parameters
                        - event_handler_raw_cur: based function
                        - idx_module: index for solution vector extraction
                    
                    Outputs:
                        - parcel_state_new_lst: New parcels to be put into restart list. Empty if no restart.
                    """
                    #### Wrapper using split-up solution state
                    rhs_context_fin = self.get_context(t_fin, state_fin, parcel_state_fin) #RHSContext at the time of event caught
                    return event_handler_raw_cur(t_fin, state_fin[self.state_index_breakpoints[idx_module]:self.state_index_breakpoints[idx_module+1]], parcel_state_fin, rhs_context_fin)
                event_handlers.append(event_handler_cur)
        return tuple(event_handlers)
