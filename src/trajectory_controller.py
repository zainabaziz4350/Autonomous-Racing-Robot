#!/usr/bin/env python3 
import os 
import sys 
import time 
import select 
import numpy as np 
import pandas as pd 
from scipy.signal import savgol_filter 
from robomaster import robot 
# ── TUNE THESE ────────────────────────────────────────────────────────── 
MIN_LOOKAHEAD = 0.0               
# [m] small in tight turns 
MAX_LOOKAHEAD = 0.5               
# [m] large on straights 
STEER_LIMIT   = np.deg2rad(60)    # max ω (rad/s) per cycle 
K_HEADING     = 1               
# P-gain on heading error 
# ──────────────────────────────────────────────────────────────────────── 
RAW_CSV       = "try1.csv"        
# path to your logged CSV 
# ── cross-platform single-key reader ─────────────────────────────────── 
if os.name == "nt": 
import msvcrt 
class KeyReader: 
def __enter__(self): return self 
def __exit__(self, *a): pass 
def read_key(self, timeout=0.1): 
end = time.time() + timeout 
while time.time() < end: 
if msvcrt.kbhit(): 
ch = msvcrt.getwch() 
if ch == "\x03": 
raise KeyboardInterrupt 
return ch 
time.sleep(0.005) 
return None 
else: 
import termios, tty 
class KeyReader: 
def __enter__(self): 
            self.fd  = sys.stdin.fileno() 
            self.old = termios.tcgetattr(self.fd) 
            tty.setraw(self.fd) 
            return self 
        def __exit__(self, *a): 
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old) 
        def read_key(self, timeout=0.1): 
            r, _, _ = select.select([sys.stdin], [], [], timeout) 
            return sys.stdin.read(1) if r else None 
 
# ── pure-pursuit follower ────────────────────────────────────────────── 
class PurePursuitFollower: 
    def __init__(self, csv_file): 
        # 1) load & clean 
        df = pd.read_csv(csv_file) 
        df = df[(df.v.abs() > 1e-3) | (df.w.abs() > 1e-3)].reset_index(drop=True) 
        for c in ("x","y"): 
            df[c] = savgol_filter(df[c].values, 15, 3) 
 
        # unwrap yaw so it’s monotonic 
        yaw = np.unwrap(np.deg2rad(df.yaw.values)) 
        df.yaw = np.rad2deg(yaw) 
 
        # cumulative arc-length s 
        dx = np.diff(df.x.values, prepend=df.x.values[0]) 
        dy = np.diff(df.y.values, prepend=df.y.values[0]) 
        df["s"] = np.cumsum(np.hypot(dx, dy)) 
 
        self.x_ref   = df.x.values 
        self.y_ref   = df.y.values 
        self.yaw_ref = np.deg2rad(df.yaw.values) 
        self.v_ref   = df.v.values 
        self.s_ref   = df.s.values 
        self.lap_len = self.s_ref[-1] 
 
        self.last_idx = 0 
        self.pose = {"x": self.x_ref[0], "y": self.y_ref[0], "yaw": self.yaw_ref[0]} 
 
        # connect to RoboMaster 
        self.bot     = robot.Robot() 
        self.bot.initialize(conn_type="ap") 
        self.chassis = self.bot.chassis 
 
        # subscribe to odometry (flip yaw so CCW→+) 
        self.chassis.sub_position( 
            freq=10, 
            callback=lambda p: self.pose.update({"x": p[0], "y": p[1]}) 
        ) 
        self.chassis.sub_attitude( 
            freq=10, 
            callback=lambda a: self.pose.update({"yaw": -np.deg2rad(a[2])}) 
        ) 
 
        print(f"[INFO] LOADED {len(self.x_ref)} pts, lap length = {self.lap_len:.1f} m") 
 
    def run(self): 
        print("[INFO] PRESS ANY KEY TO STOP") 
        kr = KeyReader() 
        traj = [] 
        steps = 0 
        t0 = time.time() 
 
        try: 
            with kr: 
                while True: 
                    if kr.read_key(timeout=0.01): 
                        break 
 
                    # ---- read state ---- 
                    x   = self.pose["x"] 
                    y   = self.pose["y"] 
                    yaw = self.pose["yaw"] 
                    traj.append((x, y)) 
 
                    # 1) find nearest in small forward window 
                    i0 = self.last_idx 
                    i1 = min(i0 + 200, len(self.x_ref)) 
                    dx_win = self.x_ref[i0:i1] - x 
                    dy_win = self.y_ref[i0:i1] - y 
                    d2     = dx_win**2 + dy_win**2  # leave this unchanged 
                    rel    = int(np.argmin(d2)) 
                    i_near = i0 + rel 
                    self.last_idx = i_near 
                    s_near = self.s_ref[i_near] 
 
                    # 2) dynamic look-ahead 
                    v_nom = self.v_ref[i_near] 
                    Ld    = np.clip( 
                        MIN_LOOKAHEAD + (v_nom/np.max(self.v_ref))*(MAX_LOOKAHEAD - 
MIN_LOOKAHEAD), 
                        MIN_LOOKAHEAD, MAX_LOOKAHEAD 
                    ) 
 
                    # 3) target arc-length 
                    s_tgt = (s_near + Ld) % self.lap_len 
                    i_look = int(np.searchsorted(self.s_ref, s_tgt)) 
                    if i_look >= len(self.s_ref): 
                        i_look = 0 
 
                    # 4) compute curvature in body frame 
                    dx_ = self.x_ref[i_look] - x 
                    dy_ = self.y_ref[i_look] - y 
                    xb  = np.cos(yaw)*dx_ + np.sin(yaw)*dy_ 
                    yb  = -np.sin(yaw)*dx_ + np.cos(yaw)*dy_ 
                    κ   = 0.0 if abs(xb) < 1e-6 else 2.0 * yb / (Ld**2) 
 
                    # 5) feed-forward turn 
                    ω_pp = κ * v_nom 
 
                    # 6) heading P-term once we’re past the first lookahead 
                    if s_near > MIN_LOOKAHEAD: 
                        h_err = (self.yaw_ref[i_near] - yaw + np.pi) % (2*np.pi) - np.pi 
                        ω     = ω_pp + K_HEADING * h_err 
                    else: 
                        h_err = 0.0 
                        ω     = ω_pp 
 
                    # 7) clamp & send 
                    ω = np.clip(ω, -STEER_LIMIT, STEER_LIMIT) 
                    ωd = np.rad2deg(ω) 
                    self.chassis.drive_speed(float(v_nom), 0.0, float(ωd)) 
 
                    # ---- debug prints ---- 
                    print( 
                        f"[{steps:04d} @ {time.time()-t0:5.2f}s] " 
                        f"x={x:.2f} y={y:.2f} yaw={np.rad2deg(yaw):6.1f}°  " 
                        f"i_near={i_near} s_near={s_near:5.2f}  " 
                        f"Ld={Ld:4.2f} κ={κ:6.3f} ω_pp={ω_pp:6.3f}  " 
                        f"h_err={np.rad2deg(h_err):6.1f}° ω={ω:6.3f}" 
                    ) 
 
                    # ---- iterate ---- 
                    time.sleep(0.02) 
                    steps += 1 
                    if steps > 20000: 
                        break 
 
        except KeyboardInterrupt: 
            pass 
 
        finally: 
self.chassis.drive_speed(0, 0, 0) 
print("[INFO] SHUTDOWN & PLOT") 
traj = np.array(traj) 
import matplotlib.pyplot as plt 
plt.figure(figsize=(6,6)) 
plt.plot(self.x_ref, self.y_ref, 'k.', alpha=0.3, label="ref") 
plt.plot(traj[:,0], traj[:,1], 'r-',  label="run") 
plt.axis('equal') 
plt.legend() 
plt.tight_layout() 
plt.show() 
if __name__ == "__main__": 
PurePursuitFollower(RAW_CSV).run() 