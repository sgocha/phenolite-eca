# PhenoLite-ECA: tomato growth-stage detection with a lightweight YOLOv5s variant

Code for *Phenology-Aware YOLOv5 Framework for Tomato Growth Stage Detection in Resource-Constrained Greenhouse
Environments under Environmental Variability* (S. Gocha, S. Nobukawa).

PhenoLite-ECA is a YOLOv5s detector with a shallower backbone (repeat counts 4, 4, 2 instead of 6, 9, 3) in which the C3 blocks at
the three backbone scales are replaced by three small modules: **C3_PhenoLite** at P3, **C3_ECA** at P4 and **C3_PhenoLiteECA** at P5. It detects three
tomato growth stages: flowering (class 0), fruiting (1) and vegetative (2). This repository holds the module code, the model files, the Colab
notebooks that train and evaluate every model of the paper, and the scripts that produce its tables and curves. Images and trained weights are
not part of the repository (see "Data and weights").

## Contents

| Path | What it does |
|---|---|
| `models/phenolite_modules.py` | The three C3 variants and the ECA / PhenoLite building blocks (PyTorch) |
| `models/configs/phenolite_eca.yaml` | Proposed model: PhenoLite at P3, ECA at P4, PhenoLiteECA at P5; repeats n = 4, 4, 2 |
| `models/configs/depth_matched.yaml` | The same network with plain C3 blocks everywhere (depth-matched baseline) |
| `models/configs/ablation/A1 ... A5 *.yaml` | The five module configurations of the ablation (single modules, one pair, all scales); layers other than 4, 6 and 8 are those of the proposed model |
| `scripts/patch_yolov5.py` | Copies the modules and model files into a YOLOv5 clone and registers the classes in `models/yolo.py` |
| `scripts/count_dataset.py` | Images and boxes per class and split of a YOLO-format dataset (Table 1) |
| `scripts/welch_stats.py` | Mean, SD and Welch t-tests of the test mAP@50 per seed (`results/test_map50_per_seed.csv`) |
| `scripts/export_curves_*.py` | Export the precision-recall and precision-confidence curves of Figure 3 (seed 0) |
| `tools/compare_graph.py` | Builds the model from the modules, traces it like YOLOv5 and compares every operator with the graph logged by a training run (`docs/reference_graph_full_gated.pb`) |
| `tools/verify_checkpoint.py` | Evaluates a trained `best.pt` with these modules on the validation and test split and compares with the logged values |
| `tools/benchmark_latency.py` | Latency, throughput and peak memory of YOLOv5s, PhenoLite-ECA, YOLOv8s and YOLO26s on GPU and CPU (Table 8) |
| `tools/count_by_source.py` | Counts source images by split, class and image source (own or public) |
| `tools/evaluate_new_images.py` | Evaluates trained weights on a new set of labelled images (a zip or folder in YOLO format): removes images that are copies of dataset images, reports mAP@50 and per-class AP per weights file and as mean ± SD over seeds (Section 3.11) |
| `tools/bootstrap_ci.py` | Bootstrap over test images: 95 % intervals of mAP@50 and per-class AP per model, and the paired interval of the difference between two models (Sections 2.6, 3.1 and 3.2) |
| `tools/make_scenario_figure.py` | Builds a grid of hand-picked example images per growth stage and scene condition from a JSON list (`docs/scenario_figure_example.json`) |
| `tests/test_modules.py` | Parameter counts, identity at initialisation, gradient into alpha, state-dict keys |
| `notebooks/` | Training and evaluation notebooks, one per model family (see "Notebooks") |
| `results/` | Per-seed results and the benchmark table (see "Results files") |
| `docs/` | Layer table, logged model graph and logged validation results |

## Quick start

```bash
git clone https://github.com/ultralytics/yolov5 && cd yolov5      # the paper used v7.0-570-gcb2f17fd
pip install -r requirements.txt
python /path/to/phenolite-eca/scripts/patch_yolov5.py .
python train.py --cfg models/phenolite_eca.yaml --weights yolov5s.pt --data data.yaml \
       --hyp data/hyps/hyp.scratch-low.yaml --img 640 --batch 32 --epochs 50 --seed 0
```

`data.yaml` lists `train/images`, `valid/images`, `test/images` and the classes `0: flowering, 1: fruiting, 2: vegetative`.
With `--weights yolov5s.pt`, only layers whose shapes match the pre-trained model are initialised from it (306 of 329 items); the others start from
random weights. Best checkpoint by validation fitness, one evaluation on the test split (144 images).

## The modules

With Z the output of the ordinary C3 block of that layer:

| Layer | Class | Forward pass | Added parameters |
|---|---|---|---|
| 4 (P3) | `C3_PhenoLite` | `Y = Z + alpha * f(Z)`, `f = SiLU(BN(DWConv3x3(Z)))` | 1,409 (depthwise 9C, BN 2C, alpha) |
| 6 (P4) | `C3_ECA` | `Y = Z * sigmoid(Conv1d_5(GAP(Z)))` (channel attention, no alpha, no residual) | 5 |
| 8 (P5) | `C3_PhenoLiteECA` | `Y = Z + alpha * ECA(f(Z))` (Eq. 10 of the paper) | 5,638 (depthwise 9C, BN 2C, alpha, 5) |

`alpha` is a learnable scalar of the block (`model.4.alpha`, `model.8.alpha`), initialised to 0, so PhenoLite (P3) and PhenoLiteECA (P5) are identities at the start of
training; the ECA block at P4 is not, because its sigmoid gate rescales the features from the first step. The branch is `spatial` (`dw`, `bn`), the
attention is `eca` (`pool`, `conv`). Depthwise convolution 3 x 3, padding 1, groups = C, no bias; ECA convolution kernel 5, padding 2, no bias; BN eps 1e-3,
momentum 0.03. Together the modules add 1,409 + 5 + 5,638 = 7,052 parameters.

Building `phenolite_eca.yaml` gives 6,664,852 parameters (6,655,988 after fusing Conv and BN), about 14.2 GFLOPs (fused, 640 x 640), and 75,905 / 296,453 / 1,188,358
parameters in layers 4, 6 and 8 (plain C3 blocks have 74,496 / 296,448 / 1,182,720).

## Checks

Four checks cover the modules and model files.

* `tools/compare_graph.py`: all 25 layers of the model built from `models/phenolite_modules.py` are identical to the logged graph (`docs/reference_graph_full_gated.pb`, seed 0; operator, constants, parameter paths and inputs, recursively), and the same holds for the graphs of seeds 1 and 2. Changing the model in any of several ways (ECA after the residual at P5, a residual ECA at P4, ECA applied to Z instead of f(Z),
  an extra gate) makes the affected layers differ.
* Parameter counts and GFLOPs as above; `Transferred 306/329 items from yolov5s.pt` as in the training log; `tests/test_modules.py` passes.
* Checkpoints pickled with the classes in `models.common` (as in the training run) load after `scripts/patch_yolov5.py`.
* `tools/verify_checkpoint.py` evaluates a trained checkpoint:

```bash
python tools/verify_checkpoint.py --yolov5 /content/yolov5 --seed 0 \
    --weights <full_gated_s0/weights/best.pt> --data <data_fixed.yaml>
```

  It compares with mAP@50 of 93.1 % on the validation split (training log) and 89.4 % on the test split (Table 4) for seed 0; seeds 1 and 2 are in
  `docs/expected_results_full_gated.csv`.

## Notebooks

All notebooks run in Google Colab on a GPU, read the dataset from Drive, train three seeds (0, 1, 2) where stated, and write their results to Drive.

| Notebook | What it does |
|---|---|
| `00_PhenoLite-ECA_3seeds_Colab` | Trains PhenoLite-ECA with 3 seeds from `yolov5s.pt`, evaluates `best.pt` on the test split, and compares with the logged runs of 12 Nov |
| `01_YOLOv5s_3seeds_Colab` | YOLOv5s baseline: 3 seeds, test evaluation, mean and SD |
| `03_YOLOv8s_control_Colab` | YOLOv8s (Ultralytics 8.4.230): 3 seeds, test evaluation |
| `04_YOLO26s_3seeds_Colab` | YOLO26s and YOLO26n (Ultralytics 8.4.226): 3 seeds each, test evaluation |
| `05_DepthMatched_3seeds_Colab` | Depth-matched baseline (plain C3 blocks): 3 seeds, test evaluation with per-class AP |
| `06_ablation_same_recipe_3seeds_Colab` | The five ablation configurations (A1 to A5) trained with the recipe of the proposed model: `yolov5s.pt`, `hyp.scratch-low`, the code of `models/phenolite_modules.py`, 3 seeds, validation split of `best.pt`. It writes the module code and model files itself, resumes an interrupted run and prints the Table 7 rows with a Welch test; the proposed row is taken from the three runs of 12 Nov |
| `07_latency_benchmark_Colab` | Latency, throughput and peak memory of YOLOv5s, PhenoLite-ECA, YOLOv8s and YOLO26s on the Colab GPU and CPU with `tools/benchmark_latency.py` (30 warm-up and 200 timed passes, batch sizes 1, 8 and 32); prints the Table 8 values |

## Training recipes

* YOLOv5s, the depth-matched baseline and PhenoLite-ECA: YOLOv5 defaults (`hyp.scratch-low.yaml`, SGD), 50 epochs, batch 32, image size 640, seeds 0, 1, 2,
  initialised from `yolov5s.pt`, patience 100. The logs print `Tesla T4`, CUDA 13.0, Python 3.13.16, PyTorch 2.14.1.
* YOLOv8s (notebook 03): Ultralytics defaults with `patience=15` and `optimizer='auto'`, Tesla T4.
* YOLO26s and YOLO26n (notebook 04): Ultralytics 8.4.226 with `patience=15`, `multi_scale=0.25`, a reduced augmentation set (`mosaic=0.6`, `mixup=0.05`,
  `scale=0.35`, `translate=0.06`, `degrees=2`, `hsv_s=0.5`, `hsv_v=0.35`) and `optimizer='auto'`; the logs print `NVIDIA A100-SXM4-80GB`.

## Results files

| File | Content |
|---|---|
| `results/test_map50_per_seed.csv` | Test mAP@50 per seed of every model (Table 4), including YOLO26n |
| `results/depth_matched_test_metrics.csv` | Depth-matched baseline: test metrics per seed |
| `results/yolov8s_stock_test_per_seed.csv` | YOLOv8s: test metrics per seed |
| `results/YOLO26_individual_test_results.csv` | YOLO26s and YOLO26n: test metrics per seed |
| `results/bench_t4.csv` | Output of `tools/benchmark_latency.py` on a Colab Tesla T4 with a 2-core Xeon CPU (Table 8): median, mean, SD and 95th percentile of the time per batch for batch sizes 1, 8 and 32, with 1 and 4 CPU threads. `gpu_peak_mem_mb` is the peak over batch sizes 1, 8 and 32 of that run; `cpu_peak_rss_mb` includes the PyTorch runtime |
| `results/bootstrap_test_summary.csv` | Output of `tools/bootstrap_ci.py` on the test split: point estimate and 95 % bootstrap interval of mAP@50 and per-class AP for PhenoLite-ECA and YOLOv5s (mean over three seeds) |
| `results/bootstrap_test_difference.csv` | Difference between PhenoLite-ECA and YOLOv5s (point estimate, 95 % interval of the bootstrap distribution) and the share of resamples with a positive difference |
| `results/bootstrap_test_per_weights.csv` | mAP@50 and per-class AP of each weights file computed by `tools/bootstrap_ci.py`, with the mAP@50 printed by YOLOv5 `val.py` |
| `results/own_summary.csv`, `results/public_summary.csv` | Output of `tools/evaluate_new_images.py` on the 30 own and 30 public images of Section 3.11 (Table 9): mean ± SD over three seeds per model and class |

`scripts/welch_stats.py` reproduces the p-values of Section 3 from these files: PhenoLite-ECA against YOLOv5s, depth-matched, YOLOv8s and the six YOLOv5s runs
0.56, 0.34, 0.58, 0.46; YOLO26s against PhenoLite-ECA and YOLOv5s 0.07 and 0.010; YOLO26s against YOLOv8s 0.005; YOLO26n against PhenoLite-ECA and YOLOv5s 0.24 and 0.34.
The depth-matched notebook gives 89.9 ± 1.4 % test mAP@50 (per seed 90.4, 88.3, 90.9) and the YOLO26s results file 94.1 ± 0.5 %, both as in Table 4.

## New images and bootstrap intervals

Both scripts run in Colab after the setup of notebook 00 (patched YOLOv5 clone in `/content/yolov5`, dataset in `/content/dataset/Tomato-dataset26`). `M` is the folder with the trained runs.

```bash
M=/content/drive/MyDrive/Tomato-dataset26/runs
# 30 new own or public images (a zip or folder with images/ and labels/ in YOLO format; `--name public` for the public set)
python tools/evaluate_new_images.py --images Own-image-30.zip --name own \
    --dataset /content/dataset/Tomato-dataset26 --yolov5 /content/yolov5 \
    --model "PhenoLite-ECA=$M/full_gated_s0/weights/best.pt,$M/full_gated_s1/weights/best.pt,$M/full_gated_s2/weights/best.pt" \
    --model "YOLOv5s=$M/v5s_stock_s0/weights/best.pt,$M/v5s_stock_s1/weights/best.pt,$M/v5s_stock_s2/weights/best.pt"
# 95 % bootstrap intervals over the 144 test images
python tools/bootstrap_ci.py --test-images /content/dataset/Tomato-dataset26/test/images --yolov5 /content/yolov5 \
    --model "PhenoLite-ECA=$M/full_gated_s0/weights/best.pt,$M/full_gated_s1/weights/best.pt,$M/full_gated_s2/weights/best.pt" \
    --model "YOLOv5s=$M/v5s_stock_s0/weights/best.pt,$M/v5s_stock_s1/weights/best.pt,$M/v5s_stock_s2/weights/best.pt" \
    --n-boot 2000 --out bootstrap_test
```

`evaluate_new_images.py` first removes every image that is a copy of an image of the dataset (a rotated, mirrored or darkened copy, or a shared `IMG_` number) and writes the removed names to `<name>_removed.txt`. `bootstrap_ci.py` resamples the test images with replacement, recomputes AP@50 for each resample (the same resamples for all models) and prints the 95 % percentile intervals; its mAP@50 without resampling equals the value printed by `val.py`.

## Data and weights

The images are not in the repository. The dataset contains 1,449 source images of tomato plants in three growth stages (flowering, fruiting, vegetative) plus background-only images. About 41 % of the source images are our own greenhouse images, taken in Bhutan with a DSLR camera from March to October 2025. The rest come from four public datasets:

| Public dataset | Source | Licence |
|---|---|---|
| Tomato Maturity Detection and Quality Grading Dataset (Khatun et al., 2023) | Mendeley Data, https://doi.org/10.17632/s42kpg8h37.1 | CC BY 4.0 |
| Real-world Tomato Image Dataset (Math, 2020) | Mendeley Data, https://doi.org/10.17632/9zyvdgp83m.1 | CC BY 4.0 |
| Tomato Flower 3-Class Dataset (Karim, 2024) | Kaggle, `jawadulkarim117/tomato-flower-3-class` | MIT |
| Tomato Plant Stages Dataset (Sudheer, 2024) | Kaggle, `arjunsudheer326/tomato-plant-stages-dataset` | CC BY-NC-SA 4.0 |

Own and public images are mixed in every class. About 68 of the 502 flowering, 175 of the 492 vegetative and 340 of the 442 fruiting source images are our own, and the 13 background-only images are our own. Public images therefore make up the larger share of the flowering and vegetative classes. `tools/count_by_source.py` counts source images by split, class and image source.

The subsets (`Tomato-dataset26`) hold 2,030 training, 290 validation and 144 test images. They show 897 different photographs, 68 of them with more than one copy (rotated or darkened versions), and no photograph lies in more than one subset. A photograph is identified by its file name without the export suffix and without the `dark_` and rotation prefixes. `notebooks/08_check_copies_Colab.ipynb` reproduces these numbers.

The per-class counts of images and boxes are in Table 1 of the paper, and `scripts/count_dataset.py` reproduces them from the label files. Trained weights are available from the corresponding author on request.

## Licence

The modules patch YOLOv5 (Ultralytics, AGPL-3.0), so this repository is released under the GNU AGPL-3.0 (file `LICENSE`).
