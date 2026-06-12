from utils import *
from mat_base_class import *
from pathlib import Path

class SimulinkModel:

    def __init__(self):
        dll_path = Path(__file__).resolve().with_name("rlSimplePendulum_env_win64.dll")
        self._lib = ctypes.CDLL(str(dll_path))
        self._u = ExtU_rlSimplePendulum_env_T.in_dll(self._lib, "rlSimplePendulum_env_U")
        self._y = ExtY_rlSimplePendulum_env_T.in_dll(self._lib, "rlSimplePendulum_env_Y")
        self._p = P_rlSimplePendulum_env_T.in_dll(self._lib, "rlSimplePendulum_env_P")
        for fn_name in ("rlSimplePendulum_env_initialize", "rlSimplePendulum_env_step",
                        "rlSimplePendulum_env_terminate"):
            getattr(self._lib, fn_name).restype = None
        
        self.TS = 1 / 1000
        self.time = 0.0
        self.theta = 0.0
        self.theta_dot = 0.0

        self._lib.rlSimplePendulum_env_initialize()

      
    def initialize(self):
        self._p.theta0 = pi
        
        self.time = 0.0
        self.theta = self._p.theta0
        self.theta_dot = self._p.theta_dot0

        self._lib.rlSimplePendulum_env_initialize()

    def step(self, action, Ts = 0.05):
        # Set Action signals
        self._u.action = action * 2
        substeps = max(1, int(round(Ts / self.TS)))
        
        # call mat_env_step() function
        for _ in range(substeps):
            self._lib.rlSimplePendulum_env_step()
        
        self.time = self._y.ftime
        self.theta = self._y.theta
        self.theta_dot = self._y.theta_dot
        
        return self.time, self.theta, self.theta_dot
                
    def terminate(self):
        self._lib.rlSimplePendulum_env_terminate()
    
    def getTS(self):
        return self.TS

    def get_state(self):
        return self.time, self.theta, self.theta_dot
