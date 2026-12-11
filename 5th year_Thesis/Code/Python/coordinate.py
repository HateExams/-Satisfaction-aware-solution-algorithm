import numpy as np
import pandas as pd
np.random.seed(None)

# ===== 1. Định nghĩa các quận =====
# (tên_quận, latitude_tâm, longitude_tâm, số_bệnh_nhân)
districts = [
    ("Q1",        10.77556, 106.69694, 50),  # District 1
    ("Q3",        10.78161, 106.68450, 15),  # District 3
    ("Q10",       10.77455, 106.66803, 10),  # District 10
    ("BinhThanh", 10.80899, 106.71461, 15),  # Bình Thạnh
    ("GoVap",     10.84077, 106.67100, 10),  # Gò Vấp
]

# Độ "spread" quanh tâm (điều chỉnh cho gần/xa hơn tuỳ ý)
SPREAD_LAT = 0.02   # ~1.1 km theo trục Bắc–Nam
SPREAD_LON = 0.02   # ~1.1 km theo trục Đông–Tây

rows = []

# ===== 2. Depot đặt ở Quận 1 (có thể sửa lại) =====
depot_lat, depot_lon = 10.77556, 106.69694
rows.append({
    "Node_ID":  "Depot_0",
    "Latitude": depot_lat,
    "Longitude": depot_lon,
    "District": "Depot_Q1"
})

# ===== 3. Sinh khách hàng cho từng quận =====
cust_id = 1
for d_name, lat_c, lon_c, n_pat in districts:
    for _ in range(n_pat):
        lat = lat_c + np.random.uniform(-SPREAD_LAT, SPREAD_LAT)
        lon = lon_c + np.random.uniform(-SPREAD_LON, SPREAD_LON)
        rows.append({
            "Node_ID":  f"Cust_{cust_id}",
            "Latitude": lat,
            "Longitude": lon,
            "District": d_name
        })
        cust_id += 1

# ===== 4. Xuất ra Excel =====
df = pd.DataFrame(rows)
df.to_excel("patients_100_multidistrict_new.xlsx", index=False)

print("Đã tạo patients_100_multidistrict_new.xlsx với 60 khách ở Q1 và 40 khách ở Q3, Q10, Bình Thạnh, Gò Vấp.")
