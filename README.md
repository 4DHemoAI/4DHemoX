# 4DHemoX

4DHemoX is an experimental repository for 4D hemodynamics prediction. It currently brings together three method families in a single codebase:

- 4DHemoFormer: Transformer-based experiments for single-step, multi-step, and cross-reality prediction
- DeepONet_FNO: operator-learning implementations based on DeepONet and FNO
- PINN: Physics-Informed Neural Network implementations

The dataset used by this codebase has been publicly released on Hugging Face: [4DHemoDB](https://huggingface.co/datasets/PhysAI/4DHemoDB)

## Repository Structure

```text
4DHemoX/
|- 4DHemoFormer/
|  |- SingleStep/
|  |- MultiStep/
|  `- cross_reality/
|     |- NTTT/
|     `- NTTTM/
|- DeepONet_FNO/
|  |- data/blood/
|  `- src/
`- PINN/
```

### Submodules

| Subdirectory | Purpose | Common entry points |
| --- | --- | --- |
| `4DHemoFormer/SingleStep` | Single-step prediction from the current frame to the next frame | `main.py`, `main_test.py` |
| `4DHemoFormer/MultiStep` | Multi-step prediction for future time steps | `main.py`, `main_test.py` |
| `4DHemoFormer/cross_reality/NTTT` | Cross-reality training and CSV-based inference | `main.py`, `main_test.py`, `run_csv_inference.py` |
| `4DHemoFormer/cross_reality/NTTTM` | Another cross-reality variant | `main.py`, `main_test.py` |
| `DeepONet_FNO/src` | Training, testing, and evaluation for DeepONet / FNO baselines | `train_auto.py`, `train.py`, `test.sh` |
| `PINN` | PINN model definitions and experiment prototypes | `single_step.py`, `multi_step.py`, `*_cross_reality.py` |

## Environment Setup

If you plan to use all three submodules, it is best to prepare a base environment first and then install the extra dependencies required by each project.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install the PyTorch build that matches your CUDA version first
pip install torch torchvision torchaudio

# Common dependencies for 4DHemoFormer / PINN
pip install numpy pandas scipy matplotlib tqdm tensorboard torchgpipe pyvista

# Extra dependencies for DeepONet / FNO
pip install -r DeepONet_FNO/requirements.txt
```

Notes:

- `4DHemoFormer` depends on `torchgpipe`, which is imported directly by the model code
- `run_csv_inference.py` and `cross_reality/read_vtk.py` use `pyvista`
- `DeepONet_FNO/requirements.txt` covers the main dependencies for that subproject

## Data Organization

### 1. Raw blood-flow data used by 4DHemoFormer / PINN

By default, `4DHemoFormer` reads data from `/mnt/data0/raw_data`, organized as follows:

```text
/mnt/data0/raw_data/
`- 0.00345/
   `- LCCA/
      `- 182701/
         |- fluid-0.05
         |- fluid-0.10
         |- fluid-0.15
         `- ...
```

The code assumes the following conventions:

- The first-level directory is viscosity, for example `0.00345`
- The second-level directory is vessel part, for example `LCCA`, `RCCA`, `LECA`, `LICA`, `VA`
- The third-level directory is the case ID
- The default prefix for each time frame is `fluid-`
- The default time interval is `0.05` seconds
- Frame files are read as whitespace-delimited text and do not require a file extension

In `4DHemoFormer`, the selected vessel parts, case IDs, and viscosities are currently hard-coded in the `config.py` files under each subdirectory through lists such as `parts`, `cases`, and `viscosities`.

### 2. JSON splits used by DeepONet_FNO

`DeepONet_FNO/data/blood/` already includes several split files, such as:

- `case_cca.json`, `case_eca.json`, `case_ica.json`, `case_va.json`
- `time_cca.json`, `time_eca.json`, `time_ica.json`, `time_va.json`
- `cross_geometry_cca.json`, `cross_geometry_eca.json`, `cross_geometry_ica.json`, `cross_geometry_va.json`

When running from `DeepONet_FNO/src`, the default setting is `--data_dir ../data`, so this path usually does not need to be changed.

## Quick Start

The commands below map directly to scripts that already exist in the repository.

### 1. Train a single-step 4DHemoFormer model

```bash
cd 4DHemoFormer/SingleStep
python main.py \
  --base_dir /mnt/data0/raw_data \
  --output_dir ./output \
  --gpu_id 0
```

### 2. Train a multi-step 4DHemoFormer model

```bash
cd 4DHemoFormer/MultiStep
python main.py \
  --base_dir /mnt/data0/raw_data \
  --output_dir ./output \
  --gpu_id 0
```

### 3. Test an existing cross-reality 4DHemoFormer model

The repository already includes one checkpoint for `NTTT`, so you can test it directly:

```bash
cd 4DHemoFormer/cross_reality/NTTT
python main_test.py \
  --base_dir /mnt/data0/raw_data \
  --output_dir ./output \
  --start_epoch_name model-2026-01-23-15-38-29-42-0042.pth \
  --gpu_id 0
```

`main_test.py` resolves the model path as `output_dir/start_epoch_name`, so these two arguments must remain consistent.

### 4. Run NTTT inference on a CSV velocity field

`4DHemoFormer/cross_reality/NTTT` provides a standalone CSV inference script for passing external sampled velocity fields into a trained model:

```bash
cd 4DHemoFormer/cross_reality/NTTT
python run_csv_inference.py \
  --input-csv ../vel_000.csv \
  --model-path ./output/model-2026-01-23-15-38-29-42-0042.pth \
  --cache-path ./init_data_cache.pkl \
  --output-csv ./output/vel_000_pred.csv \
  --time-sec 0.0 \
  --device cuda:0
```

The input CSV must contain 6 columns: `x,y,z,vx,vy,vz`. The script also saves an additional `npz` file so you can inspect the sampled and normalized model inputs.

### 5. Train DeepONet / FNO baselines

The repository includes `DeepONet_FNO/src/run.sh`, `test.sh`, and `test_multistep_0.sh` as examples. The command below is the smallest training example matching the configuration currently enabled in `run.sh`:

```bash
cd DeepONet_FNO/src
python train_auto.py \
  --channel 0 \
  --batch_size 1 \
  --data_name blood/time_va.json \
  --model auto_deeponet_3d
```

For FNO evaluation or multi-step settings, you can directly reuse the existing scripts:

```bash
cd DeepONet_FNO/src
bash test.sh
bash test_multistep_0.sh
```

Note: `DeepONet_FNO/src/args.py` sets the default output directory to the absolute path `/root/data/dataset/bit/blood/result`. If this path does not exist on your machine, either override `output_dir` from the command line or modify `args.py` directly.

### 6. PINN prototype code

`PINN/multi_step.py` includes a minimal self-check entry point:

```bash
python PINN/multi_step.py
```

This command is mainly useful for verifying that the model can be instantiated and can complete one forward pass. For full training, you still need to add your own data loading, loss construction, and optimization loop in an experiment script.

## Common Modification Points

If you plan to extend the current experiments, these are usually the first files to look at:

- `4DHemoFormer/*/config.py`: data root, case list, vessel-part list, number of epochs, number of sampled points, GPU settings
- `4DHemoFormer/*/main.py`: main training entry point
- `4DHemoFormer/*/main_test.py`: test entry point for a specified checkpoint
- `DeepONet_FNO/src/args.py`: data split, output directory, model type, grid size, normalization statistics
- `DeepONet_FNO/src/test.sh`: batch test commands for different splits
- `PINN/*.py`: PINN architectures and prototype experiment code