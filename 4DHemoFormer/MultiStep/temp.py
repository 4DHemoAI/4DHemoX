class CFDDataset(Dataset):
    def __init__(self, path_dict, file_prefix, frame_interval, frame_index, dataset_type,
                 time_norm, coord_norm, pressure_norm, velocity_norm, sampled_point_dict,
                 end  # <-- 新增参数
    ):
        self.path_dict = path_dict
        self.file_prefix = file_prefix
        self.frame_interval = frame_interval
        self.frame_index = frame_index
        self.dataset_type = dataset_type

        self.time_norm = time_norm
        self.coord_norm = coord_norm
        self.pressure_norm = pressure_norm
        self.velocity_norm = velocity_norm

        self.sampled_point_dict = sampled_point_dict
        self.end = end  # <-- 保存 end

        # 预展开索引，但不读数据（不预加载）
        # 每个样本是 (viscosity_str, case_dir, part_name, case_name, cur_f, tar_f)
        self._index = []
        for visc_str, case_dirs in self.path_dict.items():
            for case_dir in case_dirs:
                # 解析部位与案例名（目录末两级）
                parts = os.path.normpath(case_dir).split(os.sep)
                if len(parts) < 2:
                    raise ValueError(f"Expect '.../part_name/case_name', got: {case_dir}")
                part_name, case_name = parts[-2], parts[-1]

                for fi in self.frame_index:
                    cur_f = float(fi)
                    tar_f = cur_f + float(self.frame_interval)
                    # 依次返回：当前帧 + 间隔帧，直到 end
                    while tar_f <= float(self.end):
                        self._index.append((visc_str, case_dir, part_name, case_name, cur_f, tar_f))
                        tar_f += float(self.frame_interval)

    def __len__(self):
        return len(self._index)

    def _read_frame_csv(self, path):
        # 与单案例保持一致的读取方式
        return pd.read_csv(path, sep=r"\s+", header=0, dtype=object)\
                 .to_numpy().astype(NP_FLOAT_ACCURACY)

    def __getitem__(self, idx):
        # 增加 tar_f（目标帧）
        visc_str, case_dir, part_name, case_name, cur_f, tar_f = self._index[idx]

        cur_frame_path = os.path.join(case_dir, self.file_prefix + f"{cur_f:.2f}")
        tar_frame_path = os.path.join(case_dir, self.file_prefix + f"{tar_f:.2f}")

        cur_frame = self._read_frame_csv(cur_frame_path)
        tar_frame = self._read_frame_csv(tar_frame_path)

        # 采样点索引（按 (part_name, case_name) 查）
        sp_idx = self.sampled_point_dict.get((part_name, case_name), None)
        if sp_idx is not None:
            cur_frame = cur_frame[sp_idx]
            tar_frame = tar_frame[sp_idx]

        # ---- 列位切片（如与你数据不一致，这里改切片） ----
        coord         = cur_frame[:, 1:4]   # x, y, z
        cur_pressure  = cur_frame[:, 4:5]
        cur_velocity  = cur_frame[:, 6:9]

        tar_pressure  = tar_frame[:, 4:5]
        tar_velocity  = tar_frame[:, 6:9]

        # time 列：改为 [当前帧, 返回那一帧] 的 time
        # 形状：(num_points, 2)
        n_pts = cur_frame.shape[0]
        cur_time = np.tile(
            np.array([[cur_f, tar_f]], dtype=NP_FLOAT_ACCURACY),
            (n_pts, 1)
        )

        # 归一化
        cur_time = zero_score_normalize(cur_time, self.time_norm["mean"], self.time_norm["std"])
        coord = zero_score_normalize(coord, self.coord_norm["mean"], self.coord_norm["std"])

        cur_pressure = zero_score_normalize(cur_pressure, self.pressure_norm["mean"], self.pressure_norm["std"])
        if self.dataset_type != "test":
            tar_pressure = zero_score_normalize(tar_pressure, self.pressure_norm["mean"], self.pressure_norm["std"])

        cur_velocity = zero_score_normalize(cur_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])
        if self.dataset_type != "test":
            tar_velocity = zero_score_normalize(tar_velocity, self.velocity_norm["mean"], self.velocity_norm["std"])

        # 打包张量
        time_t          = numpy_to_tensor(cur_time)
        coord_t         = numpy_to_tensor(coord)
        cur_pressure_t  = numpy_to_tensor(cur_pressure)
        cur_velocity_t  = numpy_to_tensor(cur_velocity)
        tar_pressure_t  = numpy_to_tensor(tar_pressure)
        tar_velocity_t  = numpy_to_tensor(tar_velocity)

        # 黏度系数（从 key 的字符串转 float）
        viscosity = torch.tensor([float(visc_str)], dtype=TORCH_FLOAT_ACCURACY)

        # 返回内容：包含你需要的 viscosity 与 coord
        return viscosity, coord_t, time_t, cur_pressure_t, cur_velocity_t, tar_pressure_t, tar_velocity_t
