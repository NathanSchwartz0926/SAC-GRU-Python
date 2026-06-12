"""
Gymnasium environment wrapping the Ball_balance_env_win64.dll
(Simulink-generated shared library for a Kinova arm ball-balancing task).

DLL interface (from exported symbols):
  - Ball_balance_env_initialize()    : reset/initialize the model
  - Ball_balance_env_step()          : advance by one internal step (0.001 s)
  - Ball_balance_env_terminate()     : clean up

  - Ball_balance_env_U  : ExtU struct (field In1: c_double[2]) — action input
  - Ball_balance_env_Y  : ExtY struct (field Out1: c_double[25]) — output
  - Ball_balance_env_P  : P struct   — run-time parameters (ball, plate, etc.)

Output layout (Out1):
  [0]  = simulation time
  [1:23] = observation (22 dims)
  [23] = reward
  [24] = done flag (1.0 = ball left the plate)

RL step time = 0.01 s → 10 internal DLL steps per environment step.
Action is a 2-D vector (wrist torque, hand torque) clipped to [-1, 1].
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ---------------------------------------------------------------------------
# ctypes structure definitions matching the Simulink generated code
# ---------------------------------------------------------------------------

class struct_ball(ctypes.Structure):
    """struct_WHQ2ygSv1CtJqfhuzxxLXD — ball parameters"""
    _fields_ = [
        ("radius",            ctypes.c_double),
        ("mass",              ctypes.c_double),
        ("shell",             ctypes.c_double),
        ("moi",               ctypes.c_double * 3),
        ("x0",                ctypes.c_double),
        ("y0",                ctypes.c_double),
        ("z0",                ctypes.c_double),
        ("dx0",               ctypes.c_double),
        ("dy0",               ctypes.c_double),
        ("dz0",               ctypes.c_double),
        ("staticfriction",    ctypes.c_double),
        ("dynamicfriction",   ctypes.c_double),
        ("criticalvelocity",  ctypes.c_double),
        ("stiffness",         ctypes.c_double),
        ("damping",           ctypes.c_double),
        ("transitionwidth",   ctypes.c_double),
    ]


class struct_plate(ctypes.Structure):
    """struct_Mr3FH17P1n2ENjavC2YrxD — plate parameters"""
    _fields_ = [
        ("length",    ctypes.c_double),
        ("width",     ctypes.c_double),
        ("thickness", ctypes.c_double),
        ("mass",      ctypes.c_double),
        ("moi",       ctypes.c_double * 3),
    ]


class P_Ball_balance_env_T(ctypes.Structure):
    """Run-time parameters of the model."""
    _fields_ = [
        ("ball",               struct_ball),
        ("plate",              struct_plate),
        ("R1_q0",              ctypes.c_double),
        ("R2_q0",              ctypes.c_double),
        ("R3_q0",              ctypes.c_double),
        ("R4_q0",              ctypes.c_double),
        ("R5_q0",              ctypes.c_double),
        ("R6_q0",              ctypes.c_double),
        ("R7_q0",              ctypes.c_double),
        ("U0",                 ctypes.c_double * 2),
        ("max_torque",         ctypes.c_double),
        ("Gain1_Gain",         ctypes.c_double),
        ("Gain4_Gain",         ctypes.c_double),
        ("Gain7_Gain",         ctypes.c_double),
        ("Gain8_Gain",         ctypes.c_double),
        ("Gain4_Gain_j",       ctypes.c_double),
        ("Gain3_Gain",         ctypes.c_double),
        ("Gain2_Gain",         ctypes.c_double),
        ("Gain1_Gain_o",       ctypes.c_double),
    ]


class ExtU_Ball_balance_env_T(ctypes.Structure):
    _fields_ = [("In1", ctypes.c_double * 2)]


class ExtY_Ball_balance_env_T(ctypes.Structure):
    _fields_ = [("Out1", ctypes.c_double * 25)]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class BallBalanceEnv(gym.Env):
    """Gymnasium environment wrapping the compiled Simulink DLL.

    Action space: 2-D continuous (wrist torque, hand torque), clipped to [-1, 1].
    Observation space: 22-D continuous (plate angles, ball pos/vel, etc.).
    """

    metadata = {"render_modes": []}

    # Physical constants used for reset randomisation
    GRAVITY = 9.80665

    def __init__(
        self,
        dll_path: Optional[str | Path] = None,
        rl_dt: float = 0.01,
        max_episode_steps: int = 1000,
    ):
        super().__init__()

        if dll_path is None:
            dll_path = Path(__file__).resolve().parent / "Ball_balance_env_win64.dll"
        self._dll_path = Path(dll_path)

        if not self._dll_path.exists():
            raise FileNotFoundError(f"DLL not found: {self._dll_path}")

        self._dll = ctypes.CDLL(str(self._dll_path))

        # Bind exported functions
        self._dll.Ball_balance_env_initialize.argtypes = []
        self._dll.Ball_balance_env_initialize.restype = None
        self._dll.Ball_balance_env_step.argtypes = []
        self._dll.Ball_balance_env_step.restype = None
        self._dll.Ball_balance_env_terminate.argtypes = []
        self._dll.Ball_balance_env_terminate.restype = None

        # Resolve addresses of exported global variables using Win32 API
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._GetProcAddress = self._kernel32.GetProcAddress
        self._GetProcAddress.restype = ctypes.c_void_p
        self._GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

        def _var_ptr(name: str, struct_type: type) -> ctypes.Structure:
            addr = self._GetProcAddress(self._dll._handle, name.encode())
            if not addr:
                raise RuntimeError(f"Could not resolve symbol '{name}' in DLL")
            return ctypes.cast(addr, ctypes.POINTER(struct_type)).contents

        self._U = _var_ptr("Ball_balance_env_U", ExtU_Ball_balance_env_T)  # input
        self._Y = _var_ptr("Ball_balance_env_Y", ExtY_Ball_balance_env_T)  # output
        self._P = _var_ptr("Ball_balance_env_P", P_Ball_balance_env_T)     # params

        # Spaces
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float64
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(22,), dtype=np.float64
        )

        # Timing
        self.rl_dt = rl_dt
        self._dll_dt = 0.001  # internal fixed step of the generated code
        self._dll_steps_per_env_step = int(round(self.rl_dt / self._dll_dt))
        self.max_episode_steps = max_episode_steps
        self._step_count = 0

        # Track DLL initialisation state to prevent double-free / double-init
        self._dll_initialized = False
        self._init_model()

    # -- properties for convenience -----------------------------------------

    @property
    def dll(self) -> ctypes.CDLL:
        return self._dll

    @property
    def input(self) -> ExtU_Ball_balance_env_T:
        """The ExtU struct (write action into ``.In1``)."""
        return self._U

    @property
    def output(self) -> ExtY_Ball_balance_env_T:
        """The ExtY struct — read ``.Out1`` for the 25-element output vector."""
        return self._Y

    @property
    def params(self) -> P_Ball_balance_env_T:
        """The run-time parameter struct (modify before reset)."""
        return self._P

    # -- DLL lifecycle helpers ---------------------------------------------
    # The Simulink DLL uses a single global data section for all env instances.
    # Only one BallBalanceEnv may be active at a time to prevent work-vector
    # pointer conflicts.  We enforce this with a class-level reference count.
    _active_instance_count = 0

    def _init_model(self):
        """Initialise (or re-initialise) the Simulink model."""
        if BallBalanceEnv._active_instance_count == 0:
            self.dll.Ball_balance_env_initialize()
        BallBalanceEnv._active_instance_count += 1
        self._dll_initialized = True

    def _term_model(self):
        """Terminate the Simulink model (safe to call even if not initialised)."""
        if not self._dll_initialized:
            return
        BallBalanceEnv._active_instance_count -= 1
        if BallBalanceEnv._active_instance_count == 0:
            try:
                self.dll.Ball_balance_env_terminate()
            except Exception:
                pass
        self._dll_initialized = False

    def __del__(self):
        self._term_model()

    # -- randomisation helpers ----------------------------------------------

    def _randomize_initial_conditions(self, rng: np.random.Generator):
        """Randomise ball position on the plate and recompute initial torques.

        Mirrors the MATLAB ``kinovaResetFcn``.
        """
        p = self.params

        # Randomise ball starting position (within plate bounds ±0.1 m)
        p.ball.x0 = -0.1 + 0.2 * rng.random()
        p.ball.y0 = -0.1 + 0.2 * rng.random()
        # p.ball.x0 = 0.0
        # p.ball.y0 = 0.0
        p.ball.z0 = p.ball.radius
        p.ball.dx0 = 0.0
        p.ball.dy0 = 0.0
        p.ball.dz0 = 0.0

        # Randomise wrist joint angles (±5 deg around defaults)
        deg2rad = np.pi / 180.0
        p.R6_q0 = np.deg2rad(-65) + deg2rad * (-5.0 + 10.0 * rng.random())
        p.R7_q0 = np.deg2rad(-90) + deg2rad * (-5.0 + 10.0 * rng.random())
        # p.R1_q0 = 0.0
        # p.R2_q0 = np.deg2rad(20)
        # p.R3_q0 = 0.0
        # p.R4_q0 = np.deg2rad(135)
        # p.R5_q0 = 0.0
        # p.R6_q0 = np.deg2rad(-65)
        # p.R7_q0 = np.deg2rad(-90)

        # Recompute approximate initial torques that hold ball + arm steady
        wrist_torque_0 = (
            -1.882 + p.ball.x0 * p.ball.mass * self.GRAVITY
        ) * np.cos(np.deg2rad(-65) - p.R6_q0)
        hand_torque_0 = (
            0.0002349 - p.ball.y0 * p.ball.mass * self.GRAVITY
        ) * np.cos(np.deg2rad(-90) - p.R7_q0)
        p.U0[0] = wrist_torque_0
        p.U0[1] = hand_torque_0

    # -- Gymnasium interface ------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        rng = np.random.default_rng(seed)
        # Terminate first, then update parameters, then re-initialise
        self._term_model()
        self._randomize_initial_conditions(rng)
        self._init_model()

        self._step_count = 0

        # Read initial observation (before the first step)
        obs = self._read_observation()
        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.clip(action, -1.0, 1.0).astype(np.float64)

        # Write the 2-element action vector into the DLL input
        for i in range(2):
            self._U.In1[i] = float(action[i])

        # Perform multiple internal steps to advance one RL step
        for _ in range(self._dll_steps_per_env_step):
            self.dll.Ball_balance_env_step()

        self._step_count += 1

        obs = self._read_observation()
        reward = float(self._Y.Out1[23])
        terminated = bool(self._Y.Out1[24])
        # Terminate on numerical instability (observation overflow / simulation blow-up)
        if not terminated and np.any(np.abs(obs) > 1e6):
            terminated = True
        truncated = (self._step_count >= self.max_episode_steps)
        return obs, reward, terminated, truncated, {}

    def close(self):
        self._term_model()

    # -- internal helpers ---------------------------------------------------

    def _read_observation(self) -> np.ndarray:
        """Extract observation from ``Out1[1:23]`` as float64."""
        out = self._Y.Out1
        return np.array([out[i] for i in range(1, 23)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Quick self-test — verifies struct layouts and (optionally) loads the DLL
# ---------------------------------------------------------------------------

def _verify_struct_sizes():
    """Check ctypes struct sizes match the C definitions."""
    expected = {
        struct_ball: 144,
        struct_plate: 56,
        ExtU_Ball_balance_env_T: 16,  # 2 × c_double
        ExtY_Ball_balance_env_T: 200,  # 25 × 8
    }
    for typ, expected_size in expected.items():
        actual = ctypes.sizeof(typ)
        assert actual == expected_size, (
            f"{typ.__name__}: expected {expected_size} B, got {actual} B"
        )
    print("[OK] All ctypes struct sizes match expected values.")


if __name__ == "__main__":
    _verify_struct_sizes()

    # If the DLL is present, try loading the environment
    dll_path = Path(__file__).resolve().parent / "Ball_balance_env_win64.dll"
    if dll_path.exists():
        print(f"Found DLL at {dll_path}, attempting to create environment ...")
        try:
            env = BallBalanceEnv(dll_path)
            obs, info = env.reset()
            print(f"Reset OK — obs shape: {obs.shape}")
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                f"Step OK — reward={reward:.4f}, "
                f"terminated={terminated}, truncated={truncated}"
            )
            env.close()
            print("[OK] Environment loaded and stepped successfully.")
        except Exception as e:
            print(f"[WARN] Could not run environment (expected if Simulink runtime is missing):\n  {e}")
    else:
        print(f"DLL not found at {dll_path}. Skipping live test.")
