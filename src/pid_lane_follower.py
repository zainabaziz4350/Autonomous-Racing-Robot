#!/usr/bin/env python3 
import time 
import cv2 
import numpy as np 
from robomaster import robot 
# ---------------- Vision parameters -------------------- 
LOWER_HSV        
= np.array([0,   0, 180])   # white tape 
UPPER_HSV        
= np.array([180, 60, 255]) 
ROI_FRACTION     = 0.60                      
# bottom 60% of frame 
# ---------------- Physical parameters ------------------ 
TRACK_WIDTH_M    = 0.70   # distance between tapes in meters 
OFFSET_M         
= 0.55   # desired distance from each tape 
# ---------------- PID gains & limits ------------------ 
PID_KP, PID_KI, PID_KD = 0.565, 0.0, 0.12 
MAX_YAW_RATE           
= 52.75 
FORWARD_SPEED          
SPIN_RATE              
MIN_SPEED              
class PID: 
= 0.22 
= 9 
= 0.14   # Minimum speed for sharp curves 
def __init__(self, kp=PID_KP, ki=PID_KI, kd=PID_KD, i_clamp=1.0): 
self.kp, self.ki, self.kd = kp, ki, kd 
self.i_clamp = i_clamp 
self.prev_err = 0.0 
self.int_err  = 0.0 
def reset(self): 
self.prev_err = self.int_err = 0.0 
def __call__(self, err, dt): 
self.int_err = np.clip(self.int_err + err * dt, -self.i_clamp, self.i_clamp) 
deriv = 0.0 if dt == 0 else (err - self.prev_err) / dt 
self.prev_err = err 
return self.kp * err + self.ki * self.int_err + self.kd * deriv 
class LaneFollowerPID: 
def __init__(self): 
print("[INFO] Initialising …") 
self.bot = robot.Robot() 
        self.bot.initialize(conn_type="ap") 
        self.chassis = self.bot.chassis 
        self.cam = self.bot.camera 
        self.cam.start_video_stream(display=False) 
 
        self.pid = PID() 
        self.last_t = time.time() 
 
    @staticmethod 
    def _largest_two(contours): 
        return sorted(contours, key=cv2.contourArea, reverse=True)[:2] if contours else [] 
 
    def preprocess_camera_feed(self, frame): 
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) 
        mask = cv2.inRange(hsv, LOWER_HSV, UPPER_HSV) 
        h, w = frame.shape[:2] 
        roi = mask[int(h * (1 - ROI_FRACTION)):, :] 
        kernel = np.ones((5, 5), np.uint8) 
        roi = cv2.dilate(roi, kernel, iterations=2) 
        roi = cv2.erode(roi, kernel, iterations=1) 
        return roi 
 
    def detect_two_path_lines(self, roi, frame): 
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
        if len(contours) >= 2: 
            c1, c2 = self._largest_two(contours) 
            m1, m2 = cv2.moments(c1), cv2.moments(c2) 
            if m1['m00'] and m2['m00']: 
                cx1 = int(m1['m10']/m1['m00']); cy1 = int(m1['m01']/m1['m00']) 
                cx2 = int(m2['m10']/m2['m00']); cy2 = int(m2['m01']/m2['m00']) 
                cx_mid = (cx1 + cx2) // 2 
                cy_mid = (cy1 + cy2) // 2 
                cv2.circle(frame, (cx_mid, cy_mid), 5, (0, 255, 0), -1) 
                return cx_mid, cy_mid 
        return None, None 
 
    def compute_control(self, cx_mid, cy_mid, frame): 
        h, w = frame.shape[:2] 
        deviation = (cx_mid - w//2) / (w//2) 
        now = time.time() 
        dt = now - self.last_t 
        self.last_t = now 
 
        yaw = np.clip(self.pid(deviation, dt) * MAX_YAW_RATE, -MAX_YAW_RATE, 
MAX_YAW_RATE) 
        print(f"PID Error: {deviation}, Yaw: {yaw}") 
 
        curvature = self.calculate_curvature(cx_mid, cy_mid, frame) 
        adjusted_speed = self.adjust_speed_based_on_curvature(curvature) 
        print(f"Curvature: {curvature}, Adjusted Speed: {adjusted_speed}") 
 
        return yaw, adjusted_speed 
 
    def calculate_curvature(self, cx_mid, cy_mid, frame): 
        h, w = frame.shape[:2] 
        dx = cx_mid - w // 2 
        dy = cy_mid - h // 2 
        return np.arctan2(dy, dx) 
 
    def adjust_speed_based_on_curvature(self, curvature): 
        if abs(curvature) > 0.1: 
            return max(MIN_SPEED, FORWARD_SPEED * (1 - abs(curvature) * 2)) 
        return FORWARD_SPEED 
 
    def run(self): 
        print("[INFO] Driving – Ctrl-C to stop.") 
        try: 
            while True: 
                frame = self.cam.read_cv2_image(strategy="newest", timeout=0.5) 
                if frame is None: 
                    continue 
 
                roi = self.preprocess_camera_feed(frame) 
                cx_mid, cy_mid = self.detect_two_path_lines(roi, frame) 
 
                if cx_mid is not None: 
                    yaw, speed = self.compute_control(cx_mid, cy_mid, frame) 
                    self.chassis.drive_speed(speed, 0, yaw) 
                else: 
                    self.chassis.drive_speed(0, 0, SPIN_RATE) 
 
                cv2.imshow('ROI', roi) 
                cv2.waitKey(1) 
 
        except KeyboardInterrupt: 
            print("\n[INFO] User stop.") 
        finally: 
            self.cam.stop_video_stream() 
            self.chassis.drive_speed(0, 0, 0) 
            self.bot.close() 
            cv2.destroyAllWindows() 
            print("[INFO] Shutdown complete") 
 
if __name__ == "__main__": 
LaneFollowerPID().run() 