# -*- coding: utf-8 -*-
"""
Created on Sun Dec  7 21:30:05 2025

@author: LINH
"""

import pandas as pd

# Đọc file gốc
df = pd.read_excel("patients_100_multidistrict_new.xlsx")

# Tách depot và patients
df_depot = df[df["Node_ID"] == "Depot_0"]
df_pat   = df[df["Node_ID"] != "Depot_0"]

# Shuffle (trộn ngẫu nhiên) 100 patient
df_pat_shuffled = df_pat.sample(frac=1, random_state=42).reset_index(drop=True)

# (TUỲ CHỌN) Đánh lại Node_ID cho đẹp: Cust_1..Cust_100
df_pat_shuffled["Node_ID"] = [
    f"Cust_{i}" for i in range(1, len(df_pat_shuffled) + 1)
]

# Ghép depot + 100 patient đã shuffle
df_final = pd.concat([df_depot, df_pat_shuffled], ignore_index=True)

# Xuất ra file mới
df_final.to_excel("patients_100_shuffled.xlsx", index=False)

print("Đã tạo file patients_100_shuffled.xlsx với 100 patients được sắp ngẫu nhiên.")
