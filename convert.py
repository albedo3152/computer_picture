import struct
import numpy as np
import openvdb as vdb

# 1. 讀取 1/16 解析度的 Disney 雲朵
vdb_path = r"C:\computer_picture\final_project\wdas_cloud_sixteenth.vdb"
vol_output_path = r"C:\computer_picture\final_project\wdas_cloud_sixteenth.vol"

print("正在讀取 VDB 檔案...")
grid = vdb.read(vdb_path, "density")

# 2. 獲取有資料的網格範圍 (Bounding Box)
bbox = grid.evalActiveVoxelBoundingBox()
min_coord, max_coord = bbox[0], bbox[1]
dim = np.array(max_coord) - np.array(min_coord) + 1
dim_x, dim_y, dim_z = int(dim[0]), int(dim[1]), int(dim[2])

print(f"網格解析度: {dim_x} x {dim_y} x {dim_z}")

# 3. 將稀疏的 VDB 轉為稠密的 NumPy 陣列
dense_array = np.zeros((dim_x, dim_y, dim_z), dtype=np.float32)
# 直接傳入包含三個整數的 tuple，pybind11 會在底層自動轉換
grid.copyToArray(dense_array, ijk=(int(min_coord[0]), int(min_coord[1]), int(min_coord[2])))
# 調整成 Mitsuba 要求的記憶體排列順序 (X 軸最快變動)
mitsuba_grid = dense_array.transpose(2, 1, 0)

# 4. 依照 Mitsuba 3 規範寫入二進位 .vol 檔案
print("正在轉存為 Mitsuba .vol 格式...")
with open(vol_output_path, 'wb') as f:
    f.write(b'VOL\x03')              # 檔案標頭與版本號 (Version 3)
    f.write(struct.pack('i', 1))     # 資料型態: 1 代表 float32
    f.write(struct.pack('iii', dim_x, dim_y, dim_z)) # 寫入網格維度
    f.write(struct.pack('i', 1))     # 通道數: 1 (僅有密度)

    # 寫入單位的包圍盒空間，後續由代碼中的 to_world 矩陣進行縮放與平移
    f.write(struct.pack('ffffff', 0.0, 0.0, 0.0, 1.0, 1.0, 1.0))

    # 寫入原始二進位矩陣數據
    f.write(mitsuba_grid.astype(np.float32).tobytes())

print(f"成功！轉換後的檔案已儲存至: {vol_output_path}")