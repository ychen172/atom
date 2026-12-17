"""
Test the ODE system input/output with fictitious providers and modules
    - no Cantera or CoolProp: fake liquid provider, fake film calculator, fake flow field
"""

import numpy as np
import pytest
from dataclasses import asdict, replace

from atom.assemblies.ode_system import ODESystem
from atom.data.constants import STATE_MTOT, state_T_build, STATE_X, STATE_Y, STATE_Z, STATE_U, STATE_V, STATE_W
from atom.data.constants import FILM_1_3, FILM_1_2
from atom.data.data_group import FilmState, FlowState, LiquidState, SaturaState, ParcelState

#Test conditions
HEATEVAP_STATE_NAMES = (STATE_MTOT, state_T_build(0), state_T_build(1))
HEATEVAP_MASS_FRAC_LST = (0.25, 0.75) # inner, outer
MOTION_STATE_NAMES = (STATE_X, STATE_Y, STATE_Z, STATE_U, STATE_V, STATE_W)

#### Fictitious providers
class FakeFlowField:
    def get_flow_state(self, t, x, y, z):
        """
        Return velocity corresponding to x, y, z
        """
        return FlowState(T=700., P=2e5, Xi_vap=0.0, u=x, v=y, w=z) # location echoed as velocity

class FakeLiquid:
    """
    Only temperature will be corresponding to input values
    """
    def liquid_update(self, T, P):
        return LiquidState(T=T, rho=3., cp=1., h=2., drho_dT=3., k=4., mu=5.)

    def satura_update(self, T):
        return SaturaState(T_surf=T, P_vap=1., h_vap=2., sig=3.)

class FakeGas:
    """
    Placeholder
    """
    def __init__(self):
        self.number = 1.0

class FakeFilmCalculator:
    def __init__(self, ctg):
        self.ctg = ctg

    def get_film_state(self, sat_state=None, flo_state=None, frac_from_surf=None):
        return FilmState(frac_from_surf=frac_from_surf, Xi_vap_surf=1., T=2., Xi_vap=3., B_M=4.,
                         mu=5., rho=6., k=7., cp=8., D=9., Pr=10., Sc=11., cp_vap=12.)

@pytest.fixture(autouse=True)
def fake_film_calculator(monkeypatch):
    monkeypatch.setattr('atom.assemblies.ode_system.FilmCalculator', FakeFilmCalculator) # ODESystem builds its own film calculator

#### Modules
class FakeHeatingAndEvaporation:
    """
    Two-shell heating and evaporation
        m_tot, T_0, T_1
    """
    state_names = HEATEVAP_STATE_NAMES
    mass_frac_lst = HEATEVAP_MASS_FRAC_LST
    film_fracs = (FILM_1_3,)

    def get_rates_of_change(self, rhs_context):
        """
        Rate of change use (dm_tot/dt = r_s, dT_0/dt = T0, dT_1/dt = T1)
        """
        return (rhs_context.droplet_state.r_s, rhs_context.liquid_state_lst[0].T, rhs_context.liquid_state_lst[1].T)

    def get_initial_state(self, parcel_state):
        """
        Initial state (m_tot, T, T) uniform temperature
        """
        return (parcel_state.m_tot, parcel_state.T, parcel_state.T)

    def get_top_level_state(self, rhs_context):
        """
        Top-level state: (m_tot, T1)
        """
        return {'m_tot': rhs_context.droplet_state.m_tot, 'T': rhs_context.liquid_state_lst[1].T}

    def get_events(self):
        def event_1(t, state, context):
            return state[0]+state[1]
        def event_2(t, state, context):
            return state[0]+state[2]
        event_1.terminal=False
        event_1.direction=-1
        event_2.terminal=False
        event_2.direction=1
        return (event_1, event_2) # event 1: m+T0, event 2: m+T1

    def get_event_handlers(self):
        def event_handler_1(t_fin, state_fin, parcel_state_fin, rhs_context_fin):
            return (replace(parcel_state_fin, m_tot=state_fin[2], T=rhs_context_fin.liquid_state_lst[0].T),)
        def event_handler_2(t_fin, state_fin, parcel_state_fin, rhs_context_fin):
            return ()
        return (event_handler_1, event_handler_2) # handler 1: m_tot <- T1 (own slice), T <- inner shell T (context); handler 2: nothing restarts

class FakeMotion:
    """
    Motion
        x, y, z, u, v, w
    """
    state_names = MOTION_STATE_NAMES
    film_fracs = (FILM_1_3, FILM_1_2)

    def get_rates_of_change(self, rhs_context):
        """
        dx/dt = x, ... du/dt = u, ...
        """
        return (rhs_context.droplet_state.x, rhs_context.droplet_state.y, rhs_context.droplet_state.z, rhs_context.droplet_state.u, rhs_context.droplet_state.v, rhs_context.droplet_state.w)

    def get_initial_state(self, parcel_state):
        """
        x, y, z, u, v, w
        """
        return (parcel_state.x, parcel_state.y, parcel_state.z, parcel_state.u, parcel_state.v, parcel_state.w)

    def get_top_level_state(self, rhs_context):
        """
        x, y, z, u, v, w
        """
        return {'x': rhs_context.droplet_state.x, 'y': rhs_context.droplet_state.y, 'z': rhs_context.droplet_state.z,
                'u': rhs_context.droplet_state.u, 'v': rhs_context.droplet_state.v, 'w': rhs_context.droplet_state.w}

    def get_events(self):
        def event_1(t, state, context):
            return t+14
        def event_2(t, state, context):
            return state[0]+state[5]
        event_1.terminal=True
        event_1.direction=-1
        event_2.terminal=True
        event_2.direction=1
        return (event_1, event_2) # event 1: t+14, event 2: x+w

    def get_event_handlers(self):
        def event_handler_1(t_fin, state_fin, parcel_state_fin, rhs_context_fin):
            return (replace(parcel_state_fin, x=state_fin[5]),)
        def event_handler_2(t_fin, state_fin, parcel_state_fin, rhs_context_fin):
            return (parcel_state_fin, replace(parcel_state_fin, n_drops=rhs_context_fin.flow_state.u))
        return (event_handler_1, event_handler_2) # handler 1: x <- w (own slice); handler 2: two parcels, n_drops <- gas u (context, echoes x)

#### 1. Setup
def test_init_attributes():
    """
    Test the basic attributes can be loaded in from initialization
    """
    ode_system = ODESystem((FakeHeatingAndEvaporation(), FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    assert asdict(ode_system.flow_field.get_flow_state(0.,1.,2.,3.)) == pytest.approx({'T':700., 'P':2e5, 'Xi_vap':0.0, 'u':1., 'v':2., 'w':3.}, rel=1e-8, abs=0)
    assert asdict(ode_system.cpl.liquid_update(1.,0)) == pytest.approx({'T':1., 'rho':3., 'cp':1., 'h':2., 'drho_dT':3., 'k':4., 'mu':5.}, rel=1e-8, abs=0)
    assert ode_system.ctg.number == 1.0
    assert asdict(ode_system.film_calculator.get_film_state(frac_from_surf=1/4)) == pytest.approx({'frac_from_surf':1/4, 'Xi_vap_surf':1., 'T':2., 'Xi_vap':3., 'B_M':4.,
                                                            'mu':5., 'rho':6., 'k':7., 'cp':8., 'D':9., 'Pr':10., 'Sc':11., 'cp_vap':12.}, rel=1e-8, abs=0)
    assert ode_system.modules[0].state_names == HEATEVAP_STATE_NAMES
    assert ode_system.modules[1].state_names == MOTION_STATE_NAMES
    assert ode_system.state_map == {STATE_MTOT:0, state_T_build(0):1, state_T_build(1):2, STATE_X:3, STATE_Y:4, STATE_Z:5, STATE_U:6, STATE_V:7, STATE_W:8}
    assert set(ode_system.film_fracs) == set({FILM_1_3, FILM_1_2})
    assert ode_system.mass_frac_lst == HEATEVAP_MASS_FRAC_LST
    assert tuple(ode_system.T_indices) == (1, 2)

def test_init_defaults():
    """
    Test if only having modules with no mass fraction requested, warnings will be reported and temperature indices will be consistent.
    """
    with pytest.warns(UserWarning, match='mass fraction'):
        ode_system = ODESystem((FakeMotion(),), FakeFlowField(), FakeLiquid(), FakeGas())
    assert ode_system.mass_frac_lst is None
    assert len(ode_system.T_indices) == 0

#### 2. Methods
def test_context_from_state():
    ode_system = ODESystem((FakeHeatingAndEvaporation(), FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    context = ode_system.get_context(1.,np.array([0,1,2,3,4,5,6,7,8.]), None)
    assert context.t == 1.0
    assert context.liquid_state_lst == (LiquidState(T=1., rho=3., cp=1., h=2., drho_dT=3., k=4., mu=5.), LiquidState(T=2., rho=3., cp=1., h=2., drho_dT=3., k=4., mu=5.))
    assert context.droplet_state.m_tot == 0
    assert context.droplet_state.r_s == 0
    assert context.satura_state.T_surf == 2
    assert context.film_state_dict[FILM_1_3].frac_from_surf == pytest.approx(1/3, rel=1e-8, abs=0)
    assert context.flow_state == FlowState(T=700., P=2e5, Xi_vap=0.0, u=3, v=4, w=5)

def test_context_kinematics_fallback():
    ode_system = ODESystem((FakeHeatingAndEvaporation(),), FakeFlowField(), FakeLiquid(), FakeGas())
    context = ode_system.get_context(1.,np.array([0,1,2]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.5, T=2.5, x=3., y=4., z=5., u=6., v=7., w=8.))
    assert (context.droplet_state.u,context.droplet_state.v,context.droplet_state.w) == pytest.approx((6,7,8),rel=1e-8, abs=0)
    assert (context.droplet_state.x,context.droplet_state.y,context.droplet_state.z) == pytest.approx((3,4,5),rel=1e-8, abs=0)
    assert (context.droplet_state.m_tot,context.liquid_state_lst[0].T,context.liquid_state_lst[1].T) == pytest.approx((0,1,2),rel=1e-8, abs=0)
    assert len(context.liquid_state_lst) == 2

def test_context_thermal_fallback():
    with pytest.warns(UserWarning, match='mass fraction'):
        ode_system = ODESystem((FakeMotion(),), FakeFlowField(), FakeLiquid(), FakeGas())
    context = ode_system.get_context(1.,np.array([3,4,5,6,7,8.]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=10.,T=20., x=3.5, y=4.5, z=5.5, u=6.5, v=7.5, w=8.5))
    assert (context.droplet_state.u,context.droplet_state.v,context.droplet_state.w) == pytest.approx((6,7,8),rel=1e-8, abs=0)
    assert (context.droplet_state.x,context.droplet_state.y,context.droplet_state.z) == pytest.approx((3,4,5),rel=1e-8, abs=0)
    assert (context.droplet_state.m_tot,context.liquid_state_lst[0].T) == pytest.approx((10,20),rel=1e-8, abs=0)
    assert len(context.liquid_state_lst) == 1

def test_initial_state():
    ode_system = ODESystem((FakeHeatingAndEvaporation(),FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    initial = ode_system.get_initial_state(ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))
    assert initial == (0,2,2,3,4,5,6,7,8.)

def test_rates_of_change():
    ode_system = ODESystem((FakeHeatingAndEvaporation(),FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    rates_of_change = ode_system.get_rates_of_change(20, np.array([0,2,2,3,4,5,6,7,8.]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))
    assert rates_of_change == pytest.approx((0., 2., 2., 3., 4., 5., 6., 7., 8.), rel=1e-12)

def test_top_level_state():
    ode_system = ODESystem((FakeHeatingAndEvaporation(),FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    top_level_state = ode_system.get_top_level_state(99, np.array([7,8,9,10,11,12,13,14,15]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))
    assert top_level_state.module_keys == ()
    assert {key: val for (key, val) in asdict(top_level_state).items() if key != 'module_keys'} == pytest.approx({'t':99, 'n_drops':1, 'm_tot':7, 'T':9, 'x':10, 'y':11, 'z':12, 'u':13, 'v':14, 'w':15},rel=1e-8, abs=0)

def test_top_level_state_carry_over():
    ode_system = ODESystem((FakeHeatingAndEvaporation(),), FakeFlowField(), FakeLiquid(), FakeGas())
    top_level_state = ode_system.get_top_level_state(99, np.array([7,8,9]), ParcelState(t=1., module_keys=('fake_heating',), n_drops=1234., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))
    assert top_level_state.module_keys == ('fake_heating',)
    assert {key: val for (key, val) in asdict(top_level_state).items() if key != 'module_keys'} == pytest.approx({'t':99, 'n_drops':1234, 'm_tot':7, 'T':9, 'x':3, 'y':4, 'z':5, 'u':6, 'v':7, 'w':8},rel=1e-8, abs=0)

def test_get_events():
    ode_system = ODESystem((FakeHeatingAndEvaporation(), FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    events = ode_system.get_events()
    assert len(events) == 4
    assert (events[0](1.1,np.array([0,1,2,3,4,5,6,7,8.]),None),
            events[1](1.1,np.array([0,1,2,3,4,5,6,7,8.]),None),
            events[2](1.1,np.array([0,1,2,3,4,5,6,7,8.]),None),
            events[3](1.1,np.array([0,1,2,3,4,5,6,7,8.]),None)) == (1,2,15.1,11)
    assert (events[0].terminal,events[1].terminal,events[2].terminal,events[3].terminal) == (False, False, True, True)
    assert (events[0].direction,events[1].direction,events[2].direction,events[3].direction) == (-1, 1, -1, 1)

def test_get_event_handlers():
    """Each handler gets its own module's state slice, the context at the given state and the parcel passed in (distinct outputs also guard against late binding)."""
    ode_system = ODESystem((FakeHeatingAndEvaporation(), FakeMotion()), FakeFlowField(), FakeLiquid(), FakeGas())
    event_handlers = ode_system.get_event_handlers()
    assert len(event_handlers) == len(ode_system.get_events()) == 4
    state_fin = np.array([0.5,1,2,3,4,5,6,7,8.])
    parcel_state_fin = ParcelState(t=9., module_keys=('fake',), n_drops=5., m_tot=0., T=2., x=3., y=4., z=5., u=6., v=7., w=8.)
    assert event_handlers[0](9., state_fin, parcel_state_fin) == (replace(parcel_state_fin, m_tot=2., T=1.),)
    assert event_handlers[1](9., state_fin, parcel_state_fin) == ()
    assert event_handlers[2](9., state_fin, parcel_state_fin) == (replace(parcel_state_fin, x=8.),)
    assert event_handlers[3](9., state_fin, parcel_state_fin) == (parcel_state_fin, replace(parcel_state_fin, n_drops=3.))

#### 3. Error catching
class UndefinedFilm:
    state_names = MOTION_STATE_NAMES
    film_fracs = (FILM_1_3, 'Undefined')

class DuplicatedMassFrac:
    state_names = MOTION_STATE_NAMES
    mass_frac_lst = HEATEVAP_MASS_FRAC_LST

class MoreTemperature:
    state_names = (STATE_MTOT, state_T_build(0), state_T_build(1), state_T_build(2))
    mass_frac_lst = (0.25, 0.75)
    film_fracs = (FILM_1_3,)

class FewerTemperature:
    state_names = (STATE_MTOT, state_T_build(0))
    mass_frac_lst = (0.25, 0.75)
    film_fracs = (FILM_1_3,)

@pytest.mark.parametrize(
        'modules, match',
        [((FakeHeatingAndEvaporation(), FakeHeatingAndEvaporation()), 'overlapping'),
         (()                                                        , 'At least one module'),
         ((UndefinedFilm(), )                                       , 'not declared'),
         ((FakeHeatingAndEvaporation(), DuplicatedMassFrac())       , 'more than one module'),
         ((MoreTemperature(),)                                      , 'more shell temperature'),
         ((FewerTemperature(),)                                     , 'not in state_map')],
        ids=['state_overlap', 'no_module', 'unknown_film', 'two_mass_frac', 'too_many_T', 'too_few_T']
)
def test_init_errors(modules, match):
    with pytest.raises(ValueError, match=match):
        ODESystem(modules, FakeFlowField(), FakeLiquid(), FakeGas())

class InitialStateMisMatchSize:
    state_names = HEATEVAP_STATE_NAMES
    mass_frac_lst = HEATEVAP_MASS_FRAC_LST
    film_fracs = (FILM_1_3,)

    def get_initial_state(self, parcel_state):
        return (parcel_state.m_tot, parcel_state.T, parcel_state.T, parcel_state.T)

def test_initial_state_length_error():
    ode_system = ODESystem((InitialStateMisMatchSize(),), FakeFlowField(), FakeLiquid(), FakeGas())
    with pytest.raises(ValueError, match='initial state'):
        ode_system.get_initial_state(ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))

class RatesOfChangeMisMatchSize:
    state_names = HEATEVAP_STATE_NAMES
    mass_frac_lst = HEATEVAP_MASS_FRAC_LST
    film_fracs = (FILM_1_3,)

    def get_rates_of_change(self, rhs_context):
        return (rhs_context.droplet_state.r_s, rhs_context.liquid_state_lst[0].T, rhs_context.liquid_state_lst[1].T, rhs_context.liquid_state_lst[1].T)

def test_rates_length_error():
    ode_system = ODESystem((RatesOfChangeMisMatchSize(),), FakeFlowField(), FakeLiquid(), FakeGas())
    with pytest.raises(ValueError, match='rates of change'):
        ode_system.get_rates_of_change(1.0, np.array([0., 2., 2.]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))

class FakeMotionOverWriteMTOT:
    state_names = MOTION_STATE_NAMES
    film_fracs = (FILM_1_3, FILM_1_2)
    def get_top_level_state(self, rhs_context):
        return {'x': rhs_context.droplet_state.x, 'y': rhs_context.droplet_state.y, 'z': rhs_context.droplet_state.z,
                'u': rhs_context.droplet_state.u, 'v': rhs_context.droplet_state.v, 'w': rhs_context.droplet_state.w,
                'm_tot': 1.0}

def test_top_level_overlap_error():
    ode_system = ODESystem((FakeHeatingAndEvaporation(), FakeMotionOverWriteMTOT()), FakeFlowField(), FakeLiquid(), FakeGas())
    with pytest.raises(ValueError, match='repeated'):
        ode_system.get_top_level_state(1.,np.array([0,1,2,3,4,5,6,7,8.]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))

class FakeMotionTypo:
    state_names = MOTION_STATE_NAMES
    film_fracs = (FILM_1_3, FILM_1_2)
    def get_top_level_state(self, rhs_context):
        return {'mtot': 1.0} # misspelled field

def test_top_level_unknown_field_error():
    ode_system = ODESystem((FakeHeatingAndEvaporation(), FakeMotionTypo()), FakeFlowField(), FakeLiquid(), FakeGas())
    with pytest.raises(TypeError, match='mtot'):
        ode_system.get_top_level_state(1., np.array([0,1,2,3,4,5,6,7,8.]), ParcelState(t=1., module_keys=(), n_drops=1., m_tot=0.,T=2., x=3., y=4., z=5., u=6., v=7., w=8.))

class HandlerCountMismatch:
    state_names = MOTION_STATE_NAMES
    film_fracs = (FILM_1_3,)
    def get_events(self):
        return (lambda t, state, parcel_state_ini: 1.0,)
    def get_event_handlers(self):
        return () # one event without a handler

def test_event_handler_count_error():
    ode_system = ODESystem((FakeHeatingAndEvaporation(), HandlerCountMismatch()), FakeFlowField(), FakeLiquid(), FakeGas())
    with pytest.raises(ValueError, match='number of event handlers'):
        ode_system.get_event_handlers()
