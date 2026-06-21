import cv2
import numpy as np
import json
import glob
import os
import common
# --- CONFIGURATION ---


# 1. Load Camera Intrinsics
calib_data = np.load(common.REALSENSE_INTRINSIC_FILE)
K = calib_data['mtx']
dist_coeffs = calib_data['dist']


# 2. Collect labeled "Center Crease" points from all files
json_files = glob.glob(os.path.join(common.REALSENSE_LABELED_FOLDER, "*.json"))

print(f"Loading {len(json_files)} labeled pairs...")

lidar_points = []
img_points = []

for j_path in json_files:
    with open(j_path, 'r') as f:
        data = json.load(f)

    l_pt = data["labels"]["lidar_3d_points_millimeters"]
    i_pt = data["labels"]["image_pixel_points"]

    if len(l_pt) < 3 or len(i_pt) < 3: 
        continue 

    lidar_points.append(l_pt[0])
    lidar_points.append(l_pt[1])
    lidar_points.append(l_pt[2])
    img_points.append(i_pt[0])
    img_points.append(i_pt[1])
    img_points.append(i_pt[2])

   
        
print(lidar_points)
print(img_points)

result, rvec, tvec = cv2.solvePnP(np.array(lidar_points, dtype=np.float32), np.array(img_points, dtype=np.float32), K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
if result:
    R, _ = cv2.Rodrigues(rvec)
    print("\n" + "="*30)
    print("CALIBRATION SUCCESSFUL")
    print("="*30)
    #Translation Vector (meters)
    # tvec[0] = X (Right/Left), tvec[1] = Y (Up/Down), tvec[2] = Z (Forward/Back)
    print(f"Translation (mm): \n{tvec}")
    
    # Rotation Matrix
    print(f"Rotation Matrix: \n{R}")
    
    # Convert R to Euler Angles (Pitch, Roll, Yaw) for humans to read
    # This helps you check if the "tilt" looks correct
    sy = np.sqrt(R[0,0] * R[0,0] + R[1,0] * R[1,0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2,1], R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else:
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0
    
    print(f"\nEstimated Orientation (Degrees):")
    print(f"Pitch: {np.degrees(x):.2f} | Yaw: {np.degrees(y):.2f} | Roll: {np.degrees(z):.2f}")
    
    # Save the Extrinsics
    np.savez(common.REALSENSE_EXTRINSIC_FILE, t=tvec, r=rvec)
    print(f"\nSaved to {common.REALSENSE_EXTRINSIC_FILE}")
