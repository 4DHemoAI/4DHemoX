# 4DHemoX

4DHemoX is an experimental repository for 4D hemodynamics prediction. It currently brings together three method families in a single codebase:

- 4DHemoFormer: Transformer-based experiments for single-step, multi-step, and cross-reality prediction
- DeepONet_FNO: operator-learning implementations based on DeepONet and FNO
- PINN: Physics-Informed Neural Network pipelines with shared data loading, loss modules, and evaluation utilities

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
  |- data_loader.py
  |- loss.py
  |- run_tests_all_cases.py
  |- aggregate_summary_from_metrics.py
  |- single_step/
  `- multi_step/
```

### Submodules

| Subdirectory | Purpose | Common entry points |
| --- | --- | --- |
| `4DHemoFormer/SingleStep` | Single-step prediction from the current frame to the next frame | `main.py`, `main_test.py` |
| `4DHemoFormer/MultiStep` | Multi-step prediction for future time steps | `main.py`, `main_test.py` |
| `4DHemoFormer/cross_reality/NTTT` | Cross-reality training and CSV-based inference | `main.py`, `main_test.py`, `run_csv_inference.py` |
| `4DHemoFormer/cross_reality/NTTTM` | Another cross-reality variant | `main.py`, `main_test.py` |
| `DeepONet_FNO/src` | Training, testing, and evaluation for DeepONet / FNO baselines | `train_auto.py`, `train.py`, `test.sh` |
| `PINN` | Shared PINN data loading, loss definitions, and evaluation utilities | `data_loader.py`, `loss.py`, `aggregate_summary_from_metrics.py`, `run_tests_all_cases.py` |
| `PINN/single_step` | Single-step PINN training and evaluation on 4D Flow data | `train.py`, `test.py`, `model.py` |
| `PINN/multi_step` | Multi-step PINN training and training-logic smoke testing | `train.py`, `test_train_small.py`, `non_autoregressive_model.py` |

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

### 1. Raw data used by 4DHemoFormer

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

Current `PINN` data layout:

- `PINN/single_step/train.py` and `PINN/multi_step/train.py` load `LCCA`, `RCCA`, `LECA`, `RECA`, and `VA` from `/data1/raw_data/<viscosity>/<site>/<case>`
- The same training scripts load `LICA` and `RICA` from `/data1/FluidData/<site>/<case>`
- `PINN/single_step/test.py` uses a 4D Flow case directory to be passed explicitly through `--data_dir`
- Shared raw-data and 4D Flow readers are implemented in `PINN/data_loader.py`
- Shared data loss and physics loss definitions are implemented in `PINN/loss.py`

### 2. JSON splits used by DeepONet_FNO

`DeepONet_FNO/data/blood/` includes several split files, such as:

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

### 6. Train and evaluate PINN models

The `PINN` directory is now split into separate `single_step` and `multi_step` pipelines.

Shared modules used by both pipelines live in the `PINN` root:

- `data_loader.py`: shared loaders for raw simulation data and 4D Flow case directories
- `loss.py`: shared data loss and physics loss definitions
- `aggregate_summary_from_metrics.py`: summarize the latest `metrics_test_meanstd_*.txt` files under `single_step/` or `multi_step/`
- `run_tests_all_cases.py`: batch evaluation workflow script for PINN experiments

Train the single-step PINN model:

```bash
cd PINN/single_step
python train.py --device cuda:0
```

Evaluate the single-step PINN model on a 4D Flow case:

```bash
cd PINN/single_step
python test.py \
  --model_path ./models/model_best.pth \
  --data_dir /path/to/4dflow_case \
  --output_dir ./test_outputs \
  --device cuda:0
```

Train the multi-step PINN model:

```bash
cd PINN/multi_step
python train.py --device cuda:0
```

Run the multi-step smoke test with a tiny synthetic batch:

```bash
cd PINN/multi_step
python test_train_small.py
```

Both training scripts save checkpoints in their local `models/` directories. The repository already includes example checkpoints under `PINN/single_step/models/` and `PINN/multi_step/models/`. The `test_train_small.py` script is a logic check for the training path, not a full evaluation script.

If you only need to summarize already generated metrics files, run the aggregation utility from the `PINN` root:

```bash
cd PINN
python aggregate_summary_from_metrics.py --mode single_step
python aggregate_summary_from_metrics.py --mode multi_step
```

## Common Modification Points

If you plan to extend the current experiments, these are usually the first files to look at:

- `4DHemoFormer/*/config.py`: data root, case list, vessel-part list, number of epochs, number of sampled points, GPU settings
- `4DHemoFormer/*/main.py`: main training entry point
- `4DHemoFormer/*/main_test.py`: test entry point for a specified checkpoint
- `DeepONet_FNO/src/args.py`: data split, output directory, model type, grid size, normalization statistics
- `DeepONet_FNO/src/test.sh`: batch test commands for different splits
- `PINN/data_loader.py`, `PINN/loss.py`: shared data-loading and loss modules reused by both PINN pipelines
- `PINN/single_step/train.py`, `PINN/single_step/test.py`, `PINN/single_step/model.py`: single-step PINN training, evaluation, and model definition
- `PINN/multi_step/train.py`, `PINN/multi_step/non_autoregressive_model.py`, `PINN/multi_step/test_train_small.py`: multi-step PINN training pipeline, model definition, and smoke test
- `PINN/aggregate_summary_from_metrics.py`, `PINN/run_tests_all_cases.py`: PINN result summarization and batch-evaluation utilities