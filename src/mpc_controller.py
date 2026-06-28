#!/usr/bin/env python3 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from scipy.optimize import minimize 
from cvxopt import matrix, solvers 
import datetime 
# ============================ Load Historical Data ============================ 
file_path = '/kaggle/input/lapdata1/try1.csv'  # Update with your actual Kaggle path 
traj_data = pd.read_csv(file_path) 
# ============================ Parameters ============================ 
dt = 0.1  # Time step (100ms per iteration) 
N_distance = 10  # Distance-based horizon (meters) 
max_speed = 10  # Max velocity (m/s) 
# ============================ Robot Dynamic Model 
============================ 
def robot_dynamics(x, u, dt): 
X, Y, v_x, yaw = x 
delta, v_forward = u 
L = 0.5  # Wheelbase of the robot 
X_dot = v_forward * np.cos(yaw) 
Y_dot = v_forward * np.sin(yaw) 
yaw_dot = (v_forward / L) * delta 
X_next = X + X_dot * dt 
Y_next = Y + Y_dot * dt 
yaw_next = yaw + yaw_dot * dt 
v_x_next = v_forward 
return np.array([X_next, Y_next, v_x_next, yaw_next]) 
# ============================ MPC Cost Function ============================ 
def cost_function(u_flat, x0, x_ref, N, dt): 
u = u_flat.reshape(N, 2)  # Control input reshaping 
total_cost = 0 
x = x0 
for k in range(N): 
x_next = robot_dynamics(x, u[k], dt) 
state_error = np.linalg.norm(x_next[:2] - x_ref[k][:2])  # Error in position X, Y 
total_cost += state_error**2 
x = x_next 
return total_cost 
# ============================ Solve MPC ============================ 
def solve_mpc(x0, x_ref, N, dt): 
u_init = np.zeros((N, 2))  # Initial guess: [steering, velocity] 
result = minimize(cost_function, u_init.flatten(), args=(x0, x_ref, N, dt), method='SLSQP', 
options={'disp': True}) 
u_opt = result.x.reshape(N, 2)  # Optimal control inputs (steering, velocity) 
return u_opt 
# ============================ Main Simulation ============================ 
def mpc_for_racing(traj_data, N_distance, dt): 
x_ref = traj_data[['x', 'y', 'yaw', 'v']].values 
trajectory = []  # Store the optimized trajectory 
for i in range(len(traj_data) - N_distance): 
x0 = x_ref[i]  # Initial state at current timestamp 
x_future = x_ref[i:i+N_distance]  # Future states based on current timestamp 
# Solve MPC to find optimal control inputs 
u_opt = solve_mpc(x0, x_future, N_distance, dt) 
# Simulate the robot's trajectory using the optimized control inputs 
x_trajectory = [x0] 
for i in range(N_distance): 
x_next = robot_dynamics(x_trajectory[-1], [u_opt[i, 0], u_opt[i, 1]], dt) 
x_trajectory.append(x_next) 
trajectory.append(np.array(x_trajectory)) 
trajectory = np.vstack(trajectory) 
return trajectory 
# ============================ Plotting Results ============================ 
def plot_trajectory(trajectory, x_ref): 
plt.figure(figsize=(10, 6)) 
plt.plot(trajectory[:, 0], trajectory[:, 1], label="Optimized Trajectory", color='blue') 
plt.plot(x_ref[:, 0], x_ref[:, 1], '--', label="Reference Trajectory", color="orange") 
plt.xlabel('X Position (m)') 
plt.ylabel('Y Position (m)') 
plt.title('MPC Optimized Trajectory vs Reference Trajectory') 
plt.legend() 
plt.grid(True) 
plt.show() 
# Run the MPC for autonomous racing 
trajectory = mpc_for_racing(traj_data, N_distance, dt) 
# Save the optimized trajectory to a CSV file 
output_data = pd.DataFrame({ 
'X': trajectory[:, 0], 
'Y': trajectory[:, 1], 
'Yaw': trajectory[:, 2], 
'Velocity': trajectory[:, 3], 
}) 
output_data.to_csv('output_trajectory.csv', index=False) 
# Plot the results 
plot_trajectory(trajectory, traj_data[['x', 'y']].values) 
