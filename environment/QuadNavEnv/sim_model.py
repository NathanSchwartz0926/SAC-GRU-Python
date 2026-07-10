import os
from .utils import *
from .mat_base_class import *
import math

class SimulinkModel:

    def __init__(self):
        self._lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Duck18_win64.dll'))
        self._u = ExtU_Duck18_env_T.in_dll(self._lib, "Duck18_U")
        self._y = ExtY_Duck18_env_T.in_dll(self._lib, "Duck18_Y")
        self._p = P_Duck18_env_T.in_dll(self._lib, "Duck18_P")

        for fn_name in ("Duck18_initialize", "Duck18_step", 
                        "Duck18_terminate"):
            getattr(self._lib, fn_name).restype = None
        
        self._lib.Duck18_initialize()
        
        self.TS = 1 / 1000       
        
    def initialize(self):
        Xoc = np.array([sign(rand() - 0.5) * rand(), sign(rand() - 0.5) * rand(), 5 * sign(rand() - 0.5) * rand()]) * 0.01
        Motor_1_k = 1 + 0.2 * sign(rand() - 0.5) * rand()
        Motor_2_k = 1 + 0.2 * sign(rand() - 0.5) * rand()
        Motor_3_k = 1 + 0.2 * sign(rand() - 0.5) * rand()
        Motor_4_k = 1 + 0.2 * sign(rand() - 0.5) * rand()
        
        Ixx0 = 0.1322 * (1 + 0.5 * rand() * sign(rand() - 0.5))
        Iyy0 = 0.1387 * (1 + 0.5 * rand() * sign(rand() - 0.5))
        Izz0 = 0.2528 * (1 + 0.5 * rand() * sign(rand() - 0.5))
        uDofInertial = np.array([Ixx0, 0, 0, 0, Iyy0, 0, 0, 0, Izz0])

        self.FireAzim = FireAzim = rand() * 360
        self.RollAng = RollAng = -10 + 20 * rand()
        self.PitchAng = PitchAng = -10 + 20 * rand()
        self.YawAng = YawAng = FireAzim
        self.desired_yaw = FireAzim
        self.init_alt = init_alt = 300



        eul_b = deg2rad(np.array([RollAng, PitchAng, YawAng]))
        u_ini = rand()
        Vb_0 = [u_ini, 0, 0]
        Vn_0 = np.array([u_ini * cos(eul_b[2]) * cos(eul_b[1]), u_ini * sin(eul_b[2]) * cos(eul_b[1]), -u_ini * sin(eul_b[1])])
        k_quat = 1
        eul_b0 = eul_b
        # print ("Eul: ", eul_b0)

        self._p.Xoc = (c_double * 3)(*Xoc)
        self._p.Motor_1_k = Motor_1_k
        self._p.Motor_2_k = Motor_2_k
        self._p.Motor_3_k = Motor_3_k
        self._p.Motor_4_k = Motor_4_k
        self._p.eul_b0 = (c_double * 3)(*eul_b0)
        self._p.Vn_0 = (c_double * 3)(*Vn_0)
        self._p.uDOF_Inertia = (c_double * 9)(*uDofInertial)
        self._p.DrydenON = 0
        self._p.WindON = 0

        # Wind configuration
        self._p.Wind_Vel = 15 * rand()
        self._p.Wind_dir = 360 * rand()
        self._p.m0 = 9 + rand() * 4

        # desired_V, target position
        if rand() < 0.5:
            self.desired_V = 0.5
        else:
            self.desired_V = 0.2 + 1.8 * rand()
        
        dist = self.desired_V * (2 + 8 * rand())
        
        angle_xy = 0
        if rand() < 0.5:
            angle_z = 90
        else:
            angle_z = -90
        
        x_dir = cosd(angle_xy) * cosd(angle_z)
        y_dir = sind(angle_xy) * cosd(angle_z)
        z_dir = sind(angle_z)

        self.dist_pos = [x_dir * dist, y_dir * dist, init_alt + z_dir * dist]
        motor_delay = [min(0.03 + 0.15 * rand(), 0.15), min(0.03 + 0.15 * rand(), 0.15), min(0.03 + 0.15 * rand(), 0.15), min(0.03 + 0.15 * rand(), 0.15)]
        self._p.TransferFcn_A = - 1 / motor_delay[0]
        self._p.TransferFcn_C = 1 / motor_delay[0]
        self._p.TransferFcn1_A = - 1 / motor_delay[1]
        self._p.TransferFcn1_C = 1 / motor_delay[1]

        self._p.TransferFcn2_A = - 1 / motor_delay[2]
        self._p.TransferFcn2_C = 1 / motor_delay[2]
        self._p.TransferFcn3_A = - 1 / motor_delay[3]
        self._p.TransferFcn3_C = 1 / motor_delay[3]       

        self._lib.Duck18_initialize()
    
    def step(self, action, Ts = 0.01):
        # Set Action signals
        self._u.action[0] = action[0]
        self._u.action[1] = action[1]
        self._u.action[2] = action[2]
        self._u.action[3] = action[3]
        
        self.input_u = [self._y.pn[0], self._y.pn[1], self._y.pn[2], 
                        self._y.eul[0], self._y.eul[1], self._y.eul[2], 
                        self._y.vn[0], self._y.vn[1], self._y.vn[1], 
                        self._y.wm[0], self._y.wm[1], self._y.wm[2], 
                        self._y.am[0], self._y.am[1], self._y.am[2],
                        ]
        
        Wm = Pn = Eul = Vn = Am = []
        # call mat_env_step() function
        for i in range(math.ceil(Ts / self.TS)):
            self._lib.Duck18_step()
            Wm = np.array([self._y.wm[0], self._y.wm[1], self._y.wm[2]])
            Pn = np.array([self._y.pn[0], self._y.pn[1], self._y.pn[2]])
            Eul = np.array([self._y.eul[0], self._y.eul[1], self._y.eul[2]])
            Vn = np.array([self._y.vn[0], self._y.vn[1], self._y.vn[2]])
            Am = np.array([self._y.am[0], self._y.am[1], self._y.am[2]])
            
        return Wm, Am, Pn, Vn, Eul, self.init_alt, self.dist_pos, self.desired_V, self.desired_yaw

    def terminate(self):
        self._lib.Duck18_terminate()
    
    def getTS(self):
        return self.TS
    
    def getFireHeight(self):
        return self.Fire_height    
    
    def getWind(self):
        return self.Wind_Vel, self.Wind_dir