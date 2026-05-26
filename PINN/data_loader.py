#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载器（4D Flow版本 - 无压力p）
支持原始数据和4D Flow数据
"""

import numpy as np
import os
import sys
from typing import Dict, List, Tuple
from pathlib import Path
try:
    import pandas as pd
    USE_PANDAS = True
except ImportError:
    USE_PANDAS = False
    print("警告: pandas未安装，将使用较慢的numpy.genfromtxt")


class RawDataLoader:
    """从/data1/raw_data/加载原始binary数据（4D Flow版本 - 无压力p）"""
    
    def __init__(self, 
                 viscosity: str = "0.00345",
                 site: str = "LCCA",
                 case_id: str = "182701",
                 density: float = 1060.0,
                 base_path: str = "/data1/raw_data"):
        """
        Args:
            viscosity: 粘度系数 (0.00277, 0.00345, 0.00413) 或空字符串（ICA）
            site: 血管部位 (LCCA, RCCA, LECA, RECA, VA, LICA, RICA)
            case_id: 案例编号
            density: 密度 (kg/m³)
            base_path: 数据根目录
        """
        self.viscosity = viscosity
        self.site = site
        self.case_id = case_id
        self.density = density
        self.base_path = base_path
        
        # 数据路径（ICA不包含viscosity目录）
        if site in ['LICA', 'RICA']:
            # ICA数据在/FluidData目录
            self.data_dir = os.path.join('/data1/FluidData', site, case_id)
        elif viscosity and viscosity.strip():  # 如果viscosity非空
            self.data_dir = os.path.join(base_path, viscosity, site, case_id)
        else:  # 其他情况
            self.data_dir = os.path.join(base_path, site, case_id)
        
        print(f"初始化数据加载器:")
        print(f"  粘度系数: {viscosity}")
        print(f"  血管部位: {site}")
        print(f"  案例编号: {case_id}")
        print(f"  数据目录: {self.data_dir}")
        
    def load_timestep_data(self, time_value: float) -> Dict[str, np.ndarray]:
        """
        加载单个时间步的数据（4D Flow版本 - 无压力p）
        
        Args:
            time_value: 时间值 (0.05, 0.10, ..., 15.00)
            
        Returns:
            data: {
                'fluid': {'coords': [N, 3], 'velocity': [N, 3]},  # 无pressure
                'inlet': {'coords': [M, 3], 'velocity': [M, 3]}   # 无pressure
            }
        """
        fluid_file = os.path.join(self.data_dir, f'fluid-{time_value:.2f}')
        inlet_file = os.path.join(self.data_dir, f'inlet-{time_value:.2f}')
        
        # 读取fluid数据
        if USE_PANDAS:
            fluid_df = pd.read_csv(fluid_file, sep=r'\s+', header=None, skiprows=1)
            fluid_data = fluid_df.values
        else:
            fluid_data = np.genfromtxt(fluid_file, skip_header=1)
        # 列: nodenumber, x, y, z, pressure, velocity-magnitude, x-vel, y-vel, z-vel
        
        fluid_dict = {
            'coords': fluid_data[:, 1:4],      # x, y, z
            'velocity': fluid_data[:, 6:9]     # u, v, w (无pressure)
        }
        
        # 读取inlet数据
        if USE_PANDAS:
            inlet_df = pd.read_csv(inlet_file, sep=r'\s+', header=None, skiprows=1)
            inlet_data = inlet_df.values
        else:
            inlet_data = np.genfromtxt(inlet_file, skip_header=1)
        inlet_dict = {
            'coords': inlet_data[:, 1:4],
            'velocity': inlet_data[:, 6:9]  # 无pressure
        }
        
        return {
            'fluid': fluid_dict,
            'inlet': inlet_dict
        }
    
    def load_time_series(self, 
                        time_start: float = 0.05,
                        time_end: float = 10.00,
                        time_step: float = 0.05) -> Dict:
        """
        加载时间序列数据（4D Flow版本 - 无压力p）
        
        Returns:
            time_series_data: {
                'time': [T],
                'coords_fluid': [N, 3],
                'coords_inlet': [M, 3],
                'fluid': {
                    'velocity': [N, T, 3]  # 无pressure
                },
                'inlet': {
                    'velocity': [M, T, 3]  # 无pressure
                }
            }
        """
        time_values = np.arange(time_start, time_end + time_step/2, time_step)
        n_timesteps = len(time_values)
        
        print(f"\n加载时间序列数据:")
        print(f"  时间范围: {time_start:.2f}s - {time_end:.2f}s")
        print(f"  时间步数: {n_timesteps}")
        
        # 加载第一个时间步以获取维度信息
        first_data = self.load_timestep_data(time_values[0])
        n_fluid = first_data['fluid']['coords'].shape[0]
        n_inlet = first_data['inlet']['coords'].shape[0]
        
        print(f"  流场节点数: {n_fluid}")
        print(f"  入口节点数: {n_inlet}")
        
        # 初始化数组
        coords_fluid = first_data['fluid']['coords']
        coords_inlet = first_data['inlet']['coords']
        
        velocity_fluid = np.zeros((n_fluid, n_timesteps, 3))
        velocity_inlet = np.zeros((n_inlet, n_timesteps, 3))
        
        # 加载所有时间步
        print("\n开始加载时间序列数据（可能需要几分钟）...", flush=True)
        for i, t in enumerate(time_values):
            if i % 10 == 0 or i == n_timesteps - 1:
                progress = (i + 1) / n_timesteps * 100
                print(f"  [数据加载] 进度: {i+1}/{n_timesteps} ({progress:.1f}%)", flush=True)
                sys.stdout.flush()
                
            data = self.load_timestep_data(t)
            velocity_fluid[:, i, :] = data['fluid']['velocity']
            velocity_inlet[:, i, :] = data['inlet']['velocity']
        
        print("  加载完成!")
        
        return {
            'time': time_values,
            'coords_fluid': coords_fluid,
            'coords_inlet': coords_inlet,
            'fluid': {
                'velocity': velocity_fluid
            },
            'inlet': {
                'velocity': velocity_inlet
            }
        }


class FourDFlowDataLoader:
    """加载4D Flow数据（VTK格式，无压力p）"""
    
    def __init__(self, 
                 case_dir: str,
                 density: float = 1060.0):
        """
        Args:
            case_dir: 4D Flow案例目录（包含flowfield子目录）
            density: 密度 (kg/m³)
        """
        self.case_dir = Path(case_dir)
        # 查找flowfield目录（可能是flowfield或flowfield-xxx格式）
        flowfield_dirs = list(self.case_dir.glob('flowfield*'))
        if not flowfield_dirs:
            raise ValueError(f"flowfield目录不存在: {self.case_dir}")
        # 使用第一个找到的flowfield目录
        self.flowfield_dir = flowfield_dirs[0] if flowfield_dirs[0].is_dir() else self.case_dir / 'flowfield'
        self.density = density
        
        if not self.flowfield_dir.exists():
            raise ValueError(f"flowfield目录不存在: {self.flowfield_dir}")
        
        print(f"初始化4D Flow数据加载器:")
        print(f"  案例目录: {self.case_dir}")
        print(f"  流场目录: {self.flowfield_dir}")
    
    def _parse_vtk_file(self, vtk_file: Path) -> Dict[str, np.ndarray]:
        """
        解析VTK文件（ASCII格式）
        
        Returns:
            {
                'coords': [N, 3],
                'velocity': [N, 3]
            }
        """
        with open(vtk_file, 'r') as f:
            lines = f.readlines()
        
        # 查找POINTS行
        points_start = None
        n_points = None
        for i, line in enumerate(lines):
            if line.startswith('POINTS'):
                parts = line.split()
                n_points = int(parts[1])
                points_start = i + 1
                break
        
        if points_start is None:
            raise ValueError(f"未找到POINTS行: {vtk_file}")
        
        # 读取坐标
        coords = []
        for i in range(points_start, points_start + n_points):
            parts = lines[i].split()
            coords.append([float(parts[0]), float(parts[1]), float(parts[2])])
        coords = np.array(coords)
        
        # 查找CELL_DATA或POINT_DATA
        n_cells = None
        n_point_data = None
        is_cell_data = False
        for i, line in enumerate(lines):
            if line.startswith('CELL_DATA'):
                parts = line.split()
                n_cells = int(parts[1])
                is_cell_data = True
                break
            elif line.startswith('POINT_DATA'):
                parts = line.split()
                n_point_data = int(parts[1])
                is_cell_data = False
                break
        
        # 查找VECTORS globalVelocity行
        velocity_start = None
        for i, line in enumerate(lines):
            if 'VECTORS' in line and 'globalVelocity' in line:
                # VECTORS行后下一行开始是数据
                velocity_start = i + 1
                break
        
        if velocity_start is None:
            raise ValueError(f"未找到VECTORS globalVelocity行: {vtk_file}")
        
        # 确定要读取的数据数量
        if is_cell_data and n_cells is not None:
            n_velocity = n_cells
        elif n_point_data is not None:
            n_velocity = n_point_data
        else:
            # 默认使用点数量
            n_velocity = n_points
        
        # 读取速度
        velocity = []
        for i in range(velocity_start, velocity_start + n_velocity):
            if i >= len(lines):
                break
            parts = lines[i].strip().split()
            # 跳过非数据行（如VECTORS globalVorticity等）
            if len(parts) >= 3 and not any(keyword in parts[0] for keyword in ['VECTORS', 'CELL_DATA', 'POINT_DATA', 'POINTS']):
                try:
                    velocity.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    # 如果转换失败，可能是遇到了下一个字段，停止读取
                    break
        
        if len(velocity) != n_velocity:
            raise ValueError(f"速度数据数量不匹配: 期望 {n_velocity}, 实际 {len(velocity)}")
        
        velocity = np.array(velocity)
        
        # 如果是单元数据，需要插值到点上（简化：使用单元中心坐标）
        if is_cell_data and len(velocity) != n_points:
            # 简化处理：如果单元数少于点数，使用单元中心坐标
            # 这里假设使用点坐标（实际应该计算单元中心）
            # 为了测试，我们使用前n_cells个点
            if len(velocity) < n_points:
                # 将速度扩展到所有点（简化：重复最后一个值）
                velocity_expanded = np.zeros((n_points, 3))
                velocity_expanded[:len(velocity)] = velocity
                # 对于剩余的点，使用最近单元的速度（简化：使用最后一个单元的速度）
                velocity_expanded[len(velocity):] = velocity[-1]
                velocity = velocity_expanded
            else:
                velocity = velocity[:n_points]
        
        return {
            'coords': coords,
            'velocity': velocity
        }
    
    def load_time_series(self) -> Dict:
        """
        加载4D Flow时间序列数据（20步）
        
        Returns:
            time_series_data: {
                'time': [20],  # 相对时间，从0开始，步长0.05s
                'coords_fluid': [N, 3],
                'fluid': {
                    'velocity': [N, 20, 3]
                },
                'inlet': {
                    'velocity': [20]  # 入口速度（取所有节点速度的最大值）
                }
            }
        """
        # 查找所有vel_*.vtk文件
        vtk_files = sorted(self.flowfield_dir.glob('vel_*.vtk'))
        n_timesteps = len(vtk_files)
        
        if n_timesteps == 0:
            raise ValueError(f"未找到vel_*.vtk文件: {self.flowfield_dir}")
        
        print(f"\n加载4D Flow时间序列数据:")
        print(f"  时间步数: {n_timesteps}")
        
        # 加载第一个文件以获取维度信息
        first_data = self._parse_vtk_file(vtk_files[0])
        n_nodes = first_data['coords'].shape[0]
        print(f"  节点数: {n_nodes}")
        
        # 初始化数组
        coords_fluid = first_data['coords']
        velocity_fluid = np.zeros((n_nodes, n_timesteps, 3))
        inlet_velocity = np.zeros(n_timesteps)
        
        # 加载所有时间步
        print("\n开始加载时间序列数据...", flush=True)
        for i, vtk_file in enumerate(vtk_files):
            if i % 5 == 0 or i == n_timesteps - 1:
                print(f"  [数据加载] 进度: {i+1}/{n_timesteps}", flush=True)
            
            data = self._parse_vtk_file(vtk_file)
            velocity_fluid[:, i, :] = data['velocity']
            
            # 计算入口速度（取所有节点速度的最大值）
            velocity_magnitude = np.sqrt(np.sum(data['velocity']**2, axis=1))
            inlet_velocity[i] = np.max(velocity_magnitude)
        
        # 时间数组（相对时间，从0开始，步长0.05s）
        time_values = np.arange(0, n_timesteps * 0.05, 0.05)
        
        print("  加载完成!")
        
        return {
            'time': time_values,
            'coords_fluid': coords_fluid,
            'coords_inlet': None,  # 4D Flow数据没有单独的inlet数据
            'fluid': {
                'velocity': velocity_fluid
            },
            'inlet': {
                'velocity': inlet_velocity  # [T] 标量
            }
        }


if __name__ == "__main__":
    # 测试原始数据加载器
    print("="*80)
    print("测试原始数据加载器")
    print("="*80)
    loader = RawDataLoader(viscosity="0.00345", site="LCCA", case_id="182701")
    data = loader.load_time_series(time_start=0.05, time_end=0.20, time_step=0.05)
    print(f"\n数据形状:")
    print(f"  time: {data['time'].shape}")
    print(f"  coords_fluid: {data['coords_fluid'].shape}")
    print(f"  fluid.velocity: {data['fluid']['velocity'].shape}")
    print(f"  inlet.velocity: {data['inlet']['velocity'].shape}")
    
    # 测试4D Flow数据加载器
    print("\n" + "="*80)
    print("测试4D Flow数据加载器")
    print("="*80)
    fourd_loader = FourDFlowDataLoader(case_dir="/tmp/4dflow_test/A01程隆钢06")
    fourd_data = fourd_loader.load_time_series()
    print(f"\n数据形状:")
    print(f"  time: {fourd_data['time'].shape}")
    print(f"  coords_fluid: {fourd_data['coords_fluid'].shape}")
    print(f"  fluid.velocity: {fourd_data['fluid']['velocity'].shape}")
    print(f"  inlet.velocity: {fourd_data['inlet']['velocity'].shape}")



