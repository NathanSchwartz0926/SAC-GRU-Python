"""
Define structures for using Simulink DLL file.
It is referenced by mat_env.h file(generated while converting simulink to dll).
"""
import ctypes
from ctypes import c_double, Structure, c_uint32, c_bool, c_int16

class ExtU_rlSimplePendulum_env_T(Structure):
    _fields_ = [("action", c_double)]
    
class ExtY_rlSimplePendulum_env_T(Structure):
    _fields_ = [
                ("ftime", c_double),
                ("theta", c_double),
                ("theta_dot", c_double),       
            ]

class P_rlSimplePendulum_env_T(Structure):
   _fields_ = [
        ("max_tau", c_double),
        ("theta0", c_double),
        ("theta_dot0", c_double),
        ("mgl_Gain", c_double),
        ("c_Gain", c_double),
        ("I1_Gain", c_double),
    ]
    
