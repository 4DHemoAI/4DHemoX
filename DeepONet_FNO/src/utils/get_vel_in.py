import os

import numpy as np
from tqdm import tqdm


def load(filepath):
    data = []
    with open(filepath) as fr:
        for line_index, line in enumerate(fr):
            if line_index != 0:
                line = line.split()
                assert len(line) == 9
                data.append(list(map(float, line)))
    data = np.array(data)
    return data


def main():
    data_dir = "/mnt/data/blood/0.00345/LCCA/182701"
    save_dir = "/mnt/project/CFDBench/data/blood/0.00345/LCCA/182701"
    os.makedirs(save_dir, exist_ok=True)
    timestamps = [f"{_:03d}" for _ in range(905, 1005, 5)]
    filenames = [f"inlet-{_[:-2]}.{_[-2:]}" for _ in timestamps]
    inlets = []
    for filename in tqdm(filenames):
        data = load(os.path.join(data_dir, filename))
        data = np.max(data[:, 5])
        inlets.append(f"{data}\n")

    save_path = os.path.join(save_dir, "inlet.txt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as fw:
        fw.writelines(inlets)


if __name__ == "__main__":
    main()
