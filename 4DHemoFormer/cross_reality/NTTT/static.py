import os
import numpy as np
import pyvista as pv

NP_FLOAT_ACCURACY = np.float64

def list_data(root_path):
    """
    读取并生成数据列表 [(case, dir, frame), ...]
    
    Args:
        root_path (str): 数据根目录，默认为 "/mnt/data0/raw_data/4DDATA"
        
    Returns:
        list: 包含元组的列表，格式为 (case_id, flowfield_path, frame_idx)
    """
    dataset = []
    
    # 检查根目录是否存在
    if not os.path.exists(root_path):
        print(f"Warning: Root path '{root_path}' does not exist.")
        return dataset

    # 获取根目录下的所有子目录（即 case 文件夹）
    # 使用 sorted 保证顺序一致
    subdirs = sorted(os.listdir(root_path))
    
    for subdir in subdirs:
        case_full_path = os.path.join(root_path, subdir)
        
        # 确保只处理文件夹
        if os.path.isdir(case_full_path):
            # 1. 获取 case ID (仅保留前3个字符，例如 "A01")
            case_id = subdir[:3]
            
            # 2. 构建 flowfield 固定路径
            flowfield_dir = os.path.join(case_full_path, "flowfield")
            
            # 3. 生成 frame (0-18)
            for frame in range(1):
                # 构建元组并加入列表
                # 格式: (case, dir, frame)
                item = (case_id, flowfield_dir, frame)
                dataset.append(item)
                
    return dataset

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

index = list_data(os.path.join('/', 'mnt', 'data0', 'raw_data', '4DDATA'))

nodes_count = 0
cases_count = 0
for case_str, flowfield_dir, cur_f in index:
        frame_path  = os.path.join(flowfield_dir, f"vel_{cur_f:03d}.vtk")
        frame  = read_vtk(frame_path)

        nodes_count += frame.shape[0]
        cases_count += 1

print(nodes_count / cases_count)