"""
Utility functions for easy integration with matlab code.
Sync the functions name with matlab and numpy functions.
"""
import random
import numpy as np
from numpy import rad2deg, deg2rad, sum, pi, dot, mod, sign, sin, cos, arccos, tanh, sqrt, arctan2

def rand():
    return random.random()

def cosd(deg):
    return cos(deg2rad(deg))

def sind(deg):
    return sin(deg2rad(deg))

def acosd(val):
    return rad2deg(arccos(val))

def atan2d(val1, val2):
    return rad2deg(arctan2(val1, val2))

def atan2(val1, val2):
    return arctan2(val1, val2)

def norm(a):
    return np.linalg.norm(a)


def mix_motor_action(action):
    """Mix raw 4-motor commands into obs/replay format (matches quad_nav / MATLAB)."""
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    u0 = a[0] + a[1] + a[2] + a[3]
    u1 = a[0] - a[1] + a[2] - a[3]
    u2 = a[0] - a[1] - a[2] + a[3]
    u3 = a[0] + a[1] - a[2] - a[3]
    return np.array([u0 / 4, u1 / 4, u2 / 4, u3 / 4], dtype=np.float64)

def normalize_deg(val):
    return mod(val + 180, 360) - 180

def normalize_rad(val):
    val_deg = rad2deg(val)
    val_deg = normalize_deg(val_deg)
    return deg2rad(val_deg)

def Cnb_matrix(rot):
    '''
    Calculate rotation matrix from roll, pitch, yaw from body to ned velocity
    '''
    roll, pitch, yaw = rot
    # Pre‑compute sines and cosines
    c_roll = cos(roll)
    s_roll = sin(roll)
    c_pitch = cos(pitch)
    s_pitch = sin(pitch)
    c_yaw = cos(yaw)
    s_yaw = sin(yaw)

    # Rotation matrix from ned → body (ZYX convention)
    R = np.array([[c_pitch * c_yaw, c_pitch * s_yaw, - s_pitch],
                  [s_roll * s_pitch * c_yaw-c_roll*s_yaw,
                   s_roll * s_pitch * s_yaw + c_roll * c_yaw,
                   s_roll * c_pitch],
                  [c_roll * s_pitch * c_yaw + s_roll * s_yaw,
                   c_roll * s_pitch * s_yaw - s_roll * c_yaw,
                   c_roll * c_pitch]])
    
    return R

def ned2body_vel(rot, vel_ned):
    '''
    Convert NED velocity to body velocity with roll, pitch, yaw
    '''
    
    R = Cnb_matrix(rot)
    
    # Transform velocity
    vel_body = R @ np.asarray(vel_ned).reshape(3)

    return np.array(vel_body)

def body2ned_vel(rot, vel_body):
    '''
    Convert Body velocity to NED velocity with roll, pitch, yaw
    '''
    
    R = Cnb_matrix(rot)
    R_inv = R.T
    
    # Transform velocity
    vel_ned = R_inv @ np.asarray(vel_body).reshape(3)

    return np.array(vel_ned)


def calc_los(current_pos, target_pos):
    target_north = target_pos[0]
    target_east = target_pos[1]
    target_alt = - target_pos[2]

    current_north = current_pos[0]
    current_east = current_pos[1]
    current_alt = - current_pos[2]
    
    origin_north = 0
    origin_east = 0
    origin_alt = 0

    vec_cur_tar = np.array([target_north - current_north, target_east - current_east, target_alt - current_alt])
    vec_ori_cur = np.array([current_north - origin_north, current_east - origin_east, current_alt - origin_alt])
    vec_ori_tar = np.array([target_north - origin_north, target_east - origin_east, target_alt - origin_alt])
    origin      = np.array([origin_north, origin_east, origin_alt], dtype=float)
    norm_vec_ori_tar   = norm(vec_ori_tar)
    unit_vec_ori_tar   = vec_ori_tar / norm_vec_ori_tar          # unit direction towards the target

    proj_len = dot(unit_vec_ori_tar, vec_ori_cur)  # scalar: |vec_ori_cur| * cos(theta)
    
    point_forward = [origin_north, origin_east, origin_alt] + unit_vec_ori_tar * (proj_len + 50)
    if dot(vec_ori_tar, vec_cur_tar) < 0:
        point_forward = origin + unit_vec_ori_tar * (proj_len - 50)
    
    target_x = point_forward[1]
    target_y = point_forward[0]
    target_z = point_forward[2]
    
    distance = norm([current_north - target_north, current_east - target_east, current_alt - target_alt])
    if distance > 50:
        delta_north = current_north - target_y
        delta_east = current_east - target_x
        delta_alt = current_alt - target_z
    else:
        delta_north = current_north - target_north
        delta_east = current_east - target_east
        delta_alt = current_alt - target_alt
        
    los_look = atan2d(delta_east, delta_north)
    
    return los_look


import math
from typing import Tuple

# ----------------------------------------------------------------------
# WGS‑84 ellipsoid constants (the most common reference frame)
# ----------------------------------------------------------------------
WGS84_A  = 6378137.0               # semi‑major axis (equatorial radius) [m]
WGS84_F  = 1 / 298.257223563       # flattening
WGS84_B  = WGS84_A * (1 - WGS84_F) # semi‑minor axis (polar radius) [m]

# First eccentricity squared and second eccentricity squared
_WGS84_E2   = WGS84_F * (2 - WGS84_F)          # e²
_WGS84_EP2  = _WGS84_E2 / (1 - _WGS84_E2)      # e'²


def ecef_to_lla(x: float, y: float, z: float) -> Tuple[float, float, float]:
    # ------------------------------------------------------------------
    # 1. Longitude directly from the XY‑plane projection
    # ------------------------------------------------------------------
    lon_rad = math.atan2(y, x)                # range (-π, π]

    # Distance from Z‑axis (projection onto equatorial plane)
    p = math.hypot(x, y)

    # ------------------------------------------------------------------
    # 2. Compute latitude using an auxiliary angle θ
    # ------------------------------------------------------------------
    # If the point is at a pole (p ≈ 0) we can skip the full formula.
    if p < 1e-12:                              # essentially on Z‑axis
        lat_rad = math.copysign(math.pi / 2, z)
        alt_m   = abs(z) - WGS84_B
        return (math.degrees(lat_rad), math.degrees(lon_rad), alt_m)

    # Bowring’s formula – a single iteration gives the exact solution.
    theta = math.atan2(z * WGS84_A, p * WGS84_B)

    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)

    lat_rad = math.atan2(
        z + _WGS84_EP2 * WGS84_B * sin_theta**3,
        p - _WGS84_E2   * WGS84_A * cos_theta**3
    )

    # ------------------------------------------------------------------
    # 3. Height above the ellipsoid
    # ------------------------------------------------------------------
    sin_lat = math.sin(lat_rad)
    N = WGS84_A / math.sqrt(1 - _WGS84_E2 * sin_lat**2)   # prime‑vertical radius

    alt_m = p / math.cos(lat_rad) - N

    # ------------------------------------------------------------------
    # 4. Convert radians → degrees for user‑friendly output
    # ------------------------------------------------------------------
    lat_deg = math.degrees(lat_rad)
    lon_deg = math.degrees(lon_rad)

    # Normalise longitude to the conventional range (‑180°, +180°]
    if lon_deg > 180.0:
        lon_deg -= 360.0
    elif lon_deg <= -180.0:
        lon_deg += 360.0

    return lat_deg, lon_deg, alt_m

    
import csv
import os
import threading
import time
import msvcrt
from pathlib import Path

# ----------------------------------------------------------------------
# One *process‑wide* lock per CSV file – protects us from re‑entering the
# function inside the same process.
# ----------------------------------------------------------------------
_file_locks: dict[Path, threading.Lock] = {}
_global_dict_lock = threading.Lock()          # protects _file_locks itself


def _get_thread_lock(csv_path: Path) -> threading.Lock:
    """Return (and lazily create) a threading.Lock that is unique for *csv_path*."""
    with _global_dict_lock:
        if csv_path not in _file_locks:
            _file_locks[csv_path] = threading.Lock()
        return _file_locks[csv_path]


import ctypes
from ctypes import wintypes

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
LOCKFILE_FAIL_IMMEDIATELY = 0x00000001

class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal",     ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset",       wintypes.DWORD),
        ("OffsetHigh",   wintypes.DWORD),
        ("hEvent",       wintypes.HANDLE),
    ]

def _lock_file(handle):
    """Block until an exclusive lock on the whole file can be obtained."""
    ov = OVERLAPPED()
    while True:
        res = _kernel32.LockFileEx(
            handle,
            LOCKFILE_EXCLUSIVE_LOCK,   # dwFlags
            0,                         # dwReserved
            0xFFFFFFFF,                # nNumberOfBytesToLockLow  (max)
            0xFFFFFFFF,                # nNumberOfBytesToLockHigh
            ctypes.byref(ov),
        )
        if res:
            return               # lock succeeded
        err = ctypes.get_last_error()
        # ERROR_LOCK_VIOLATION == 33 → another process holds the lock.
        if err != 33:           # any other error is fatal
            raise OSError(err, os.strerror(err))
        time.sleep(0.01)        # tiny back‑off before retrying

def _unlock_file(handle):
    """Release the exclusive lock."""
    ov = OVERLAPPED()
    res = _kernel32.UnlockFileEx(
        handle,
        0,                         # dwFlags
        0xFFFFFFFF,
        0xFFFFFFFF,
        ctypes.byref(ov),
    )
    if not res:
        err = ctypes.get_last_error()
        raise OSError(err, os.strerror(err))

class windows_file_lock:
    """Context‑manager that locks the whole file (blocking)."""
    def __init__(self, fd):
        self._handle = msvcrt.get_osfhandle(fd.fileno())

    def __enter__(self):
        _lock_file(self._handle)

    def __exit__(self, exc_type, exc_val, exc_tb):
        _unlock_file(self._handle)


# ----------------------------------------------------------------------
# The public helper – safe for multithreaded *and* multiprocess use.
# ----------------------------------------------------------------------
def export_csv(csv_file: str | Path, row: dict) -> None:
    """
    Append a single ``row`` to *csv_file*, adding an auto‑incrementing ``index``
    column if the file is empty.  The function is safe when called from many
    processes (e.g. inside `multiprocessing`) and from many threads within each
    process.
    """
    csv_path = Path(csv_file)

    # 1️⃣ Thread‑level guard – prevents two calls *in the same process* from
    #     stepping on each other before we even touch the OS lock.
    thread_lock = _get_thread_lock(csv_path)

    with thread_lock:
        with open(csv_path, "a+", encoding="utf-8", newline="") as fp:
            with windows_file_lock(fp):
                fp.seek(0)
                text = fp.read()
                fp.seek(0)

                reader = csv.reader(text.splitlines())
                all_rows = list(reader)

                has_header = bool(all_rows) and all_rows[0] and all_rows[0][0] == "index"
                data_rows   = all_rows[1:] if has_header else all_rows
                next_idx    = len(data_rows)

                # ----------------------------------------------------------
                # Move to the end of file (append) and write header / row.
                # ----------------------------------------------------------
                writer = csv.writer(fp, lineterminator="\n")
                fp.seek(0, os.SEEK_END)

                if not has_header:
                    writer.writerow(["index"] + list(row.keys()))

                writer.writerow([next_idx] + list(row.values()))
                fp.flush()

    print(f"Added row with index {next_idx} to {csv_path}")
