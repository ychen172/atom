"""
Test the segment integration driver with fictitious providers and modules
    - no Cantera or CoolProp: fake liquid provider, fake film calculator, fake flow field
    - modules with analytic solutions: constant mass loss dm_tot/dt = -RATE_M, constant drift dx/dt = u
"""

import numpy as np
import pytest
from dataclasses import replace

from atom.data.constants import STATE_MTOT, STATE_X, STATE_Y, STATE_Z, STATE_U, STATE_V, STATE_W
from atom.data.data_group import FilmState, FlowState, LiquidState, SaturaState, ParcelState
from atom.data.error_handle import SegmentIntegrationError
from atom.drivers import segment_integration
from atom.drivers.segment_integration import ode_integration

pytestmark = [pytest.mark.filterwarnings('ignore:No film fraction'), pytest.mark.filterwarnings('ignore:No droplet shell')] # fake modules request neither

#Test conditions
RATE_M = 1e-12 # [kg/s] constant mass loss rate
M_CUT = 2e-12 # [kg] mass threshold of the event
T_NAN = 1. # [s] time after which the NaN module returns NaN rates

#### Fictitious providers
class FakeFlowField:
    def get_flow_state(self, t, x, y, z):
        return FlowState(T=700., P=2e5, Xi_vap=0.0, u=0., v=0., w=0.)

class FakeLiquid:
    def liquid_update(self, T, P):
        return LiquidState(T=T, rho=800., cp=1., h=2., drho_dT=3., k=4., mu=5.)

    def satura_update(self, T):
        return SaturaState(T_surf=T, P_vap=1., h_vap=2., sig=3.)

class FakeGas:
    pass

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
class FakeMassLoss:
    """
    Constant mass loss
        m_tot: dm_tot/dt = -RATE_M, m_tot(t) = m_tot_0 - RATE_M*(t - t_0)
        event (with_event=True): terminal when m_tot drops below M_CUT; handler doubles n_drops
    """
    state_names = (STATE_MTOT,)

    def __init__(self, with_event=True):
        self.with_event = with_event

    def get_rates_of_change(self, rhs_context):
        return (-RATE_M,)

    def get_initial_state(self, parcel_state):
        return (parcel_state.m_tot,)

    def get_top_level_state(self, rhs_context):
        return {'m_tot': rhs_context.droplet_state.m_tot}

    def get_events(self):
        if not self.with_event:
            return ()
        def event_small(t, state, parcel_state_ini):
            return state[0] - M_CUT
        event_small.terminal = True
        event_small.direction = -1
        return (event_small,)

    def get_event_handlers(self):
        if not self.with_event:
            return ()
        def event_handler_small(t_fin, state_fin, parcel_state_fin, rhs_context_fin):
            return (replace(parcel_state_fin, n_drops=2.*parcel_state_fin.n_drops),)
        return (event_handler_small,)

class FakeNaNMassLoss(FakeMassLoss):
    """
    Constant mass loss until T_NAN, NaN rate afterwards (no event)
    """
    def __init__(self):
        super().__init__(with_event=False)

    def get_rates_of_change(self, rhs_context):
        return (-RATE_M,) if rhs_context.t < T_NAN else (np.nan,)

class FakeDrift:
    """
    Constant velocity drift
        x, y, z, u, v, w: dx/dt = u, du/dt = 0 (no event)
    """
    state_names = (STATE_X, STATE_Y, STATE_Z, STATE_U, STATE_V, STATE_W)

    def get_rates_of_change(self, rhs_context):
        ds = rhs_context.droplet_state
        return (ds.u, ds.v, ds.w, 0., 0., 0.)

    def get_initial_state(self, parcel_state):
        return (parcel_state.x, parcel_state.y, parcel_state.z, parcel_state.u, parcel_state.v, parcel_state.w)

    def get_top_level_state(self, rhs_context):
        ds = rhs_context.droplet_state
        return {'x': ds.x, 'y': ds.y, 'z': ds.z, 'u': ds.u, 'v': ds.v, 'w': ds.w}

    def get_events(self):
        return ()

    def get_event_handlers(self):
        return ()

#### Helpers
def make_parcel(module_keys, t=0.5, m_tot=1e-11):
    return ParcelState(t=t, module_keys=module_keys, n_drops=3., m_tot=m_tot, T=300., x=0., y=0., z=0., u=1., v=2., w=3.)

def run(parcel_state, t_end, all_modules_dict, ode_system_cache=None):
    if ode_system_cache is None:
        ode_system_cache = {}
    return ode_integration(t_end, parcel_state, all_modules_dict, FakeFlowField(), FakeLiquid(), FakeGas(), ode_system_cache)

#### 1. Input check
def test_t_end_before_start():
    """
    t_end earlier than the parcel time raises instead of integrating backward
    """
    with pytest.raises(ValueError, match='before the parcel start'):
        run(make_parcel(('mass',), t=0.5), 0.4, {'mass': FakeMassLoss()})

#### 2. ODE system cache
def test_cache_reuse_with_unsorted_keys():
    """
    Same module layout in a different key order reuses the cached system (keyed by sorted module keys)
    """
    all_modules_dict = {'mass': FakeMassLoss(with_event=False), 'drift': FakeDrift()}
    ode_system_cache = {}
    run(make_parcel(('mass', 'drift')), 1., all_modules_dict, ode_system_cache)
    assert tuple(ode_system_cache) == (('drift', 'mass'),)
    cached_entry = ode_system_cache[('drift', 'mass')]
    run(make_parcel(('drift', 'mass')), 1., all_modules_dict, ode_system_cache)
    assert tuple(ode_system_cache) == (('drift', 'mass'),)
    assert ode_system_cache[('drift', 'mass')] is cached_entry # not rebuilt

def test_cache_add_new_layout():
    """
    A new module layout builds and adds a new system, keeping the existing one
    """
    all_modules_dict = {'mass': FakeMassLoss(with_event=False), 'drift': FakeDrift()}
    ode_system_cache = {}
    run(make_parcel(('mass', 'drift')), 1., all_modules_dict, ode_system_cache)
    cached_entry = ode_system_cache[('drift', 'mass')]
    run(make_parcel(('mass',)), 1., all_modules_dict, ode_system_cache)
    assert set(ode_system_cache) == {('drift', 'mass'), ('mass',)}
    assert ode_system_cache[('drift', 'mass')] is cached_entry
    assert ode_system_cache[('mass',)][0].state_map == {STATE_MTOT: 0}

#### 3. Pre-integration event
def test_event_fired_before_integration(monkeypatch):
    """
    Parcel already past a terminal event threshold: handler called without integrating, zero-duration log
    """
    def solve_ivp_not_allowed(*args, **kwargs):
        raise AssertionError('solve_ivp should not be called')
    monkeypatch.setattr(segment_integration, 'solve_ivp', solve_ivp_not_allowed)
    parcel_state = make_parcel(('mass',), m_tot=0.5*M_CUT)
    (segment_log, parcel_state_new_lst) = run(parcel_state, 10., {'mass': FakeMassLoss()})
    assert tuple(segment_log.t) == (0.5, 0.5)
    assert segment_log.y.shape == (1, 2)
    assert segment_log.parcel_start is parcel_state
    assert segment_log.parcel_end is parcel_state
    assert parcel_state_new_lst == (replace(parcel_state, n_drops=6.),) # Fake small droplet handler will double the droplet by 2 times and return a new parcel

#### 4. Integration endings
def test_end_by_time_limit():
    """
    No event reached: integrate to t_end, no new parcel, analytic final state, read-only log
    """
    parcel_state = make_parcel(('mass', 'drift'))
    (segment_log, parcel_state_new_lst) = run(parcel_state, 2.5, {'mass': FakeMassLoss(), 'drift': FakeDrift()}) # m_tot: 1e-11 -> 8e-12 > M_CUT
    assert parcel_state_new_lst == () # Starting mass of 1e-11 with rate of change of 1e-12/s and goes from 0.5 s to 2.5 s is not expected to catch small droplet event at 2e-12 of mass
    assert segment_log.t[0] == 0.5
    assert segment_log.t[-1] == 2.5
    assert segment_log.parcel_start is parcel_state
    parcel_state_end = segment_log.parcel_end
    assert parcel_state_end.t == 2.5
    assert parcel_state_end.m_tot == pytest.approx(1e-11 - RATE_M*2., rel=1e-6, abs=0) # Test the mass calculated as exepcted
    assert (parcel_state_end.x, parcel_state_end.y, parcel_state_end.z) == pytest.approx((2., 4., 6.), rel=1e-6, abs=0) # Starting x,y,z of 0,0,0 with time rate of change 1,2,3 over 2 s gives 2,4,6
    assert (parcel_state_end.n_drops, parcel_state_end.module_keys) == (3., ('mass', 'drift')) # parcel information carried over (No event fire so number of droplet stay as default of 3)
    assert not segment_log.t.flags.writeable
    assert not segment_log.y.flags.writeable

def test_end_by_event():
    """
    Event reached: stop at the analytic event time and return the handler's parcels built from the ending parcel state
    """
    parcel_state = make_parcel(('mass',))
    (segment_log, parcel_state_new_lst) = run(parcel_state, 10., {'mass': FakeMassLoss()}) # t_end before m_tot reaches 0 (10.5 s), so no negative-mass trial step
    t_event = 0.5 + (1e-11 - M_CUT)/RATE_M # starting mass of 1e-11 - 9.5s* 1e-12 = 0.5e-12 left < than the 2e-12 limit, so expect to hit event at only (1e-11 − 2e-12)/1e-12 + 0.5s(start time) = 8.5s catch time stamp
    assert segment_log.t[-1] == pytest.approx(t_event, rel=1e-6, abs=0)
    assert segment_log.parcel_end.m_tot == pytest.approx(M_CUT, rel=1e-6, abs=0)
    assert len(parcel_state_new_lst) == 1 # The fake event will output one new parcel
    assert parcel_state_new_lst[0] == replace(segment_log.parcel_end, n_drops=6.) # the newparcel has double the default 3 drops

#### 5. Integration failures
@pytest.mark.filterwarnings('ignore:lsoda')
def test_solver_failure(monkeypatch):
    """
    LSODA failure (zero absolute tolerance on a zero state) raises SegmentIntegrationError carrying the starting parcel
    """
    monkeypatch.setattr(segment_integration, 'get_atol_sol', lambda state_map: (0.,)*len(state_map))
    parcel_state = make_parcel(('mass',), m_tot=0.)
    # This set rtol*|y| = 0 and atol = 0, and thus combined tolerance rtol*|y| + atol = 0. lsoda does not allow that and will raise an error in integration
    with pytest.raises(SegmentIntegrationError) as err:
        run(parcel_state, 1., {'mass': FakeMassLoss(with_event=False)})
    assert err.value.parcel_state_start is parcel_state

def test_nan_final_state():
    """
    NaN rates are accepted by LSODA as successful steps: the non-finite final state must raise SegmentIntegrationError
    """
    parcel_state = make_parcel(('mass',))
    with pytest.raises(SegmentIntegrationError, match='Final state') as err:
        run(parcel_state, 2., {'mass': FakeNaNMassLoss()}) # Start integration at t=0.5 s, and at t = 1s, NaN shows up in rate of change and thus state. This trigger an integration failure by the driver.
    assert err.value.parcel_state_start is parcel_state

def test_rhs_call_cap(monkeypatch):
    """
    Exceeding the rates-of-change call cap (stuck integration) raises SegmentIntegrationError, and the counter is reset for the next segment
    """
    monkeypatch.setattr('atom.assemblies.ode_system.MAX_DDT_CALLS', 2) # this linear case needs about 4 calls
    all_modules_dict = {'mass': FakeMassLoss(with_event=False)}
    ode_system_cache = {}
    parcel_state = make_parcel(('mass',))
    with pytest.raises(SegmentIntegrationError) as err:
        run(parcel_state, 2., all_modules_dict, ode_system_cache) # A max cap of DDT calls of 2 will pre-error out the integration once more than 2 calls are done
    assert err.value.parcel_state_start is parcel_state
    monkeypatch.setattr('atom.assemblies.ode_system.MAX_DDT_CALLS', 1e5)
    ode_system_cache[('mass',)][0].count_calls = 10**6 # This should be safe as driver always reset call counts before rerun lsoda
    (segment_log, _) = run(parcel_state, 2., all_modules_dict, ode_system_cache) # Now the larger DDT Call Limit should allows successfull simulation
    assert segment_log.t[-1] == 2. # solver should finish with larger DDT call counts
