# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 21:49:04 2025

@author: LINH
"""

import pandas as pd
import numpy as np

# ===== 1. Đọc dữ liệu gốc =====
input_file  = "patients_100_shuffled.xlsx"
sheet_name  = "Sheet1"

df = pd.read_excel(input_file, sheet_name=sheet_name)

node_ids = df["Node_ID"].values
lat      = df["Latitude"].values
lon      = df["Longitude"].values

n = len(df)
print("Số node:", n)

# ===== 2. Lấy toạ độ depot làm gốc =====
# Giả sử Depot_0 là dòng đầu tiên; nếu không, bạn có thể tìm theo điều kiện.
lat0 = df.loc[df["Node_ID"] == "Depot_0", "Latitude"].iloc[0]
lon0 = df.loc[df["Node_ID"] == "Depot_0", "Longitude"].iloc[0]

# ===== 3. Tạo toạ độ scaled =====
# Bước 3.1: toạ độ tương đối (so với depot)
rel_lat = lat - lat0
rel_lon = lon - lon0

# Bước 3.2: chọn hệ số scale S để phóng to
# Ở đây mình chọn sao cho khoảng cách lớn nhất ~ 50 đơn vị (giống benchmark)
raw_dist_max = 0.0
for i in range(n):
    dx = rel_lat[i] - rel_lat
    dy = rel_lon[i] - rel_lon
    d  = np.sqrt(dx*dx + dy*dy)
    raw_dist_max = max(raw_dist_max, d.max())

TARGET_MAX = 10.0           # khoảng cách lớn nhất mong muốn
S = TARGET_MAX / raw_dist_max

print("raw_dist_max =", raw_dist_max)
print("Scale S =", S)

x_scaled = rel_lat * S
y_scaled = rel_lon * S

# ===== 4. Tính distance & time trên toạ độ scaled =====
dist_matrix = np.zeros((n, n), dtype=float)

for i in range(n):
    dx = x_scaled[i] - x_scaled
    dy = y_scaled[i] - y_scaled
    dist_matrix[i, :] = np.sqrt(dx*dx + dy*dy)

# Travel time theo paper: t_ij = 5 * d_ij
time_matrix = 5 * dist_matrix

# ===== 5. Xuất ra Excel =====
df_dist = pd.DataFrame(dist_matrix, index=node_ids, columns=node_ids)
df_time = pd.DataFrame(time_matrix, index=node_ids, columns=node_ids)

output_file = "travel_matrices_scaled_coord.xlsx"
with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    df_dist.to_excel(writer, sheet_name="Distance")
    df_time.to_excel(writer, sheet_name="Time")

print("Đã tạo:", output_file)
