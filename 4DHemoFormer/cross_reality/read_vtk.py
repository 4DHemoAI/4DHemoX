import os
import numpy as np
import pyvista as pv

def read_vtk(file_path: str) -> np.ndarray:
    """
    读取VTK文件，计算单元中心(Cell Centers)坐标，并与Cell中的globalVelocity合并。
    
    Args:
        file_path (str): vtk文件的绝对路径
        
    Returns:
        np.ndarray: 形状为 (20429, 6) 的数组 [x_center, y_center, z_center, Vx, Vy, Vz]
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件未找到: {file_path}")

    # 1. 读取原始网格
    mesh = pv.read(file_path)
    
    # 验证数据是否存在
    if 'globalVelocity' not in mesh.cell_data:
        raise ValueError("在 CellData 中未找到 'globalVelocity'。")

    # 2. 计算单元中心 (核心步骤)
    # 这会生成一个新的点云对象，其中的点是原网格各个单元的几何中心
    # 原来的 CellData 会自动转换成这个新对象的 PointData
    centers_mesh = mesh.cell_centers()
    
    # 3. 获取中心点坐标 (N, 3) -> 对应你的 20429 个点
    xyz_centers = centers_mesh.points
    
    # 4. 获取速度数据 (N, 3)
    # 在 cell_centers() 生成的对象中，数据可以通过字典方式直接访问
    velocity = centers_mesh['globalVelocity']
    
    # 5. 合并为 (N, 6)
    result = np.hstack((xyz_centers, velocity))
    
    return result