# MO433A-Unsupervised-Learning

## 1. Project overview

This repository reproduces an experimental comparison of unsupervised representations for EuroSAT satellite-image classification. It compares a random baseline, a directly trained student, DINO-to-student distillation, and the frozen DINO teacher. The students are evaluated by label efficiency, representation quality, parameter count, and inference latency.

| Row | Experiment | Role |
|---|---|---|
| A | Randomly initialized student | Lower baseline: measures how much the models learn without unsupervised pretraining. |
| B | Small and large students trained directly with VICReg | Comparison baseline: unsupervised direct training. |
| C | The same students distilled from frozen DINO ViT-S/16 | Proposed pipeline: transfers teacher representations to small convolutional students. |
| D | Frozen DINO ViT-S/16 teacher | Upper-size and cost reference: measures the teacher ceiling and supports compression-cost analysis. |

The implementation also includes a required MLP-versus-linear projector ablation for row C, KNN and linear/RBF-SVM probing, representation diagnostics, and experiment plots. For the complete protocol, architecture requirements, grading criteria, and research questions, see the [project specification (PDF)](./mo433_project.pdf).

## 2. Contents

1. [Project overview](#1-project-overview)
   - Experiment rows A–D and their roles.
   - Link to the full project specification.
2. [Quick Start](#3-quick-start)
   - Build and run Docker.
   - Download assets and generate subsets.
   - Run the complete pipeline or launch TensorBoard.
3. [Step-by-step run](#4-step-by-step-run)
   - [4.1 Shared settings](#41-shared-settings) — common paths, seeds, architectures, and CLI parameters.
   - [4.2 Prepare the environment](#42-prepare-the-environment) — Docker and TensorBoard commands.
   - [4.3 Prepare data and subsets](#43-prepare-data-and-subsets) — download EuroSAT/DINO assets and create labeled subsets.
   - [4.4 Train encoders](#44-train-encoders)
     - [4.4.1 Random baseline](#441-random-baseline)
     - [4.4.2 VICReg training](#442-vicreg-training)
     - [4.4.3 DINO distillation and projector ablation](#443-dino-distillation-and-projector-ablation)
   - [4.5 Extract cached features](#45-extract-cached-features) — save train/test features for every encoder.
   - [4.6 Tune and run probes](#46-tune-and-run-probes) — tune SVM parameters and run KNN/SVM evaluation.
   - [4.7 Generate tables, plots, and diagnostics](#47-generate-tables-plots-and-diagnostics) — create costs, plots, metrics, and final results.
   - [4.8 Run everything or a smoke test](#48-run-everything-or-a-smoke-test) — full reproduction or a reduced check.
4. [Useful Make shortcuts](#5-useful-make-shortcuts)
   - Run only one student size, distillation variant, or SVM tuning kernel.
   - Open TensorBoard or remove generated outputs.

## 3. Quick Start

The repository provides Make targets that run the project steps. For running the experiments pipeline **at once**, from training to generating the plots, follow these steps:

1. Build and run the environment:
```bash
make docker-build
make docker-run
```

2. Download the EuroSAT RGB dataset (if now downloaded):

```bash
make download-eurosat
```
 
3. Download the pretrained DINO ViT-S/16 weights (if now downloaded):

```bash
make download-dino
````

4. Create the subsets (if not created):

```bash
make generate-subsets
```

5. Run all the project experiments at once:

```bash
make run-experiments
```

6. (Optional) Launch Tensorboard:
```bash
make tensorboard
```

Targets are independent so they can be rerun without executing unrelated work.  Run `make help` to list them. All existing module commands of the sections above remain valid.

## 4. Step-by-step run

This section describes the pipeline step by step. The Make targets use the default full-run paths and seeds. **Alternatively**, you can run the equivalent Bash commands when you need finer control over the parameters used in each step.

### 4.1 Shared settings

| Setting | Default | Meaning |
|---|---|---|
| `CONFIG` / `--config` | `configs/vicreg.json` | Training or extraction configuration (paths, epochs, batch size, learning rate, and augmentation). |
| `EUROSAT_ROOT` / `--eurosat-root` | `datasets/EuroSAT_RGB` | EuroSAT RGB image directory. |
| `TRAIN_PKL` / `--train-pkl` | `datasets/eurosat_train_subsets.pkl` | Labeled training-subset indices. |
| `TEST_PKL` / `--test-pkl` | `datasets/eurosat_test_subset.pkl` | Held-out test indices. |
| `SEEDS_SMALL` / `--seeds 42 43 44` | 3 seeds | Protocol for the small student. |
| `SEEDS_LARGE` / `--seeds 42 43` | 2 seeds | Protocol for the large student. |
| `--student-cnn` | `small` or `large` | Selects the small or large `StudentCNN` architecture. |
| `--output-dir` / `--output` | target-specific | Directory or file where checkpoints, features, tables, or plots are written. |
| `--batch-size` | `64` | Number of images processed per training/extraction batch. |
| `--num-workers` | `4` | Number of input-data loader worker processes. |
| `--approach` | required by evaluators | Encoder identifier: `random_baseline`, `vicreg`, `distillation`, or `teacher_encoding`. |
| `--projector-type` | `mlp` or `linear` | Distillation projection head used for feature alignment. |

### 4.2 Prepare the environment

#### Make shortcut

Build the Docker image and start an interactive container with GPU access:

```bash
make docker-build
make docker-run
```

Inside the container, the project directory is mounted at `/workspace`.

#### Equivalent Bash commands

```bash
docker build -t mo433-unsupervised .
docker run --gpus all --shm-size=2g --rm -it \
  -p 6006:6006 \
  -v "$PWD:/workspace" \
  -w /workspace \
  mo433-unsupervised
```

- `--gpus all`: makes all available GPUs visible to the container.
- `--shm-size=2g`: increases shared memory for data loading and parallel workers.
- `-p 6006:6006`: exposes TensorBoard's default port.
- `-v "$PWD:/workspace"`: mounts the current repository inside the container.
- `-w /workspace`: sets the repository mount as the container working directory.

#### TensorBoard

The Make target below launches TensorBoard while the container is running:

```bash
make tensorboard
```

**Alternatively**, launch it directly with:

```bash
python3 -m tensorboard.main \
  --logdir outputs/checkpoints \
  --host 0.0.0.0 \
  --port 6006
```

- `--logdir`: directory containing the training event logs.
- `--host`: interface on which TensorBoard listens.
- `--port`: HTTP port used to open TensorBoard in a browser.

### 4.3 Prepare data and subsets

#### Make shortcut

```bash
make download-assets
make generate-subsets
```

#### Equivalent Bash commands

```bash
curl -L --fail --retry 3 -o dino_deitsmall16_pretrain.pth \
  https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth

mkdir -p datasets
curl -L --fail --retry 3 -o datasets/EuroSAT.zip \
  https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1
unzip -q -o datasets/EuroSAT.zip -d datasets

python3 -m data.generate_subsets \
  --eurosat-root datasets/EuroSAT_RGB \
  --train-pkl datasets/eurosat_train_subsets.pkl \
  --test-fraction 0.20 \
  --test-pkl datasets/eurosat_test_subset.pkl
```

- `--eurosat-root`: source image directory.
- `--train-pkl`: destination for labeled training-subset indices.
- `--test-fraction`: fraction held out for the final test set (between 0 and 1).
- `--test-pkl`: destination for held-out test indices.

### 4.4 Train encoders

| Project row | Make target | Output |
|---|---|---|
| A: random initialization | `make random-baseline` | Randomly initialized student features, no training |
| B: direct VICReg | `make train-vicreg` | Student checkpoints under `outputs/checkpoints/full/vicreg/` |
| C: DINO distillation, MLP | `make train-distillation` | MLP-distilled checkpoints under `outputs/checkpoints/full/distillation/` |
| C: DINO distillation, linear | `make distillation-ablation` | Linear-projector ablation checkpoints for both student sizes under `outputs/checkpoints/full/distillation/ablation/projector_linear/` |
| D: frozen DINO teacher | `make teacher-features` | Frozen-teacher features under `outputs/features/full/dino_vits16/` |

#### 4.4.1 Random baseline

```bash
make random-baseline
```

**Equivalent Bash alternative:**

```bash
python3 -m training.random_baseline \
  --eurosat-root datasets/EuroSAT_RGB \
  --train-pkl datasets/eurosat_train_subsets.pkl \
  --test-pkl datasets/eurosat_test_subset.pkl \
  --student-cnn small --seeds 42 43 44 \
  --batch-size 64 --num-workers 4 --output-dir outputs/features/full/random_baseline

python3 -m training.random_baseline \
  --eurosat-root datasets/EuroSAT_RGB \
  --train-pkl datasets/eurosat_train_subsets.pkl \
  --test-pkl datasets/eurosat_test_subset.pkl \
  --student-cnn large --seeds 42 43 \
  --batch-size 64 --num-workers 4 --output-dir outputs/features/full/random_baseline
```

- `--student-cnn`: student architecture; run separately for `small` and `large`.
- `--seeds`: repeatable random initializations.
- `--train-pkl` / `--test-pkl`: define which labeled and held-out samples are used.
- `--batch-size` / `--num-workers`: extraction batch and data-loader parallelism.
- `--output-dir`: root for the per-size/per-seed feature caches.

#### 4.4.2 VICReg training

```bash
make train-vicreg
```

**Equivalent Bash alternative:**

```bash
python3 -m training.train_vicreg \
  --config configs/vicreg.json \
  --student-cnn small --seeds 42 43 44 \
  --output-dir outputs/checkpoints/full/vicreg

python3 -m training.train_vicreg \
  --config configs/vicreg.json \
  --student-cnn large --seeds 42 43 \
  --output-dir outputs/checkpoints/full/vicreg
```

- `--config`: supplies VICReg loss, augmentation, epochs, learning rate, and data settings.
- `--student-cnn`: selects `SmallStudent` or `LargerStudent`.
- `--seeds`: one checkpoint and log directory per seed.
- `--output-dir`: root for VICReg checkpoints and TensorBoard logs.

#### 4.4.3 DINO distillation and projector ablation

```bash
make train-distillation
make distillation-ablation
```

The ablation replaces the MLP projector used in the main DINO-distillation
runs with a single linear projection, while keeping the student architectures,
frozen DINO teacher, training configuration, and seed protocol unchanged. This
target trains the small and large students for the required
MLP-versus-linear comparison and writes their runs separately from the MLP
checkpoints.

**Equivalent Bash alternatives:**

```bash
python3 -m training.train_distillation \
  --config configs/vicreg.json \
  --student-cnn small --seeds 42 43 44 \
  --projector-type mlp \
  --teacher-checkpoint dino_deitsmall16_pretrain.pth \
  --output-dir outputs/checkpoints/full/distillation

python3 -m training.train_distillation \
  --config configs/vicreg.json \
  --student-cnn large --seeds 42 43 \
  --projector-type mlp \
  --teacher-checkpoint dino_deitsmall16_pretrain.pth \
  --output-dir outputs/checkpoints/full/distillation

python3 -m training.train_distillation \
  --config configs/vicreg.json \
  --student-cnn small --seeds 42 43 44 \
  --projector-type linear \
  --teacher-checkpoint dino_deitsmall16_pretrain.pth \
  --output-dir outputs/checkpoints/full/distillation

python3 -m training.train_distillation \
  --config configs/vicreg.json \
  --student-cnn large --seeds 42 43 \
  --projector-type linear \
  --teacher-checkpoint dino_deitsmall16_pretrain.pth \
  --output-dir outputs/checkpoints/full/distillation
```

- `--projector-type`: `mlp` is the default model; `linear` is the required ablation.
- `--teacher-checkpoint`: pretrained DINO ViT-S/16 weights used as the frozen target.
- The remaining parameters have the same meaning as the VICReg training commands.

### 4.5 Extract cached features

#### Make shortcuts

```bash
make baseline-features
make vicreg-features
make distillation-features
make distillation-linear-features
make teacher-features
```

#### Equivalent Bash commands

```bash
python3 -m evaluation.extract_features \
  --config configs/vicreg.json --approach vicreg \
  --student-cnn small --seeds 42 43 44 \
  --checkpoint-root outputs/checkpoints/full/vicreg \
  --output-dir outputs/features/full/vicreg

python3 -m evaluation.extract_features \
  --config configs/vicreg.json --approach vicreg \
  --student-cnn large --seeds 42 43 \
  --checkpoint-root outputs/checkpoints/full/vicreg \
  --output-dir outputs/features/full/vicreg

python3 -m evaluation.extract_features \
  --config configs/vicreg.json --approach distillation \
  --student-cnn small --seeds 42 43 44 \
  --checkpoint-root outputs/checkpoints/full/distillation \
  --output-dir outputs/features/full/distillation

python3 -m evaluation.dino_extract_features \
  --eurosat-root datasets/EuroSAT_RGB \
  --checkpoint-path dino_deitsmall16_pretrain.pth \
  --output-dir outputs/features/full/dino_vits16 \
  --batch-size 64 --num-workers 4
```

- `--config`: provides dataset and model settings for extraction.
- `--approach`: identifies the encoder family in feature and result directories.
- `--checkpoint-root`: directory containing trained checkpoints.
- `--output-dir`: root for extracted `.npy` feature caches.
- `--checkpoint-path`: exact DINO teacher checkpoint used for frozen-feature extraction.
- `--batch-size` / `--num-workers`: extraction throughput settings.

A standalone, config-driven extraction is also available:

```bash
python3 -m evaluation.extract_features \
  --config outputs/checkpoints/full/vicreg/small_cnn/seed42/vicreg.json \
  --checkpoint-path outputs/checkpoints/full/vicreg/small_cnn/seed42/student_backbone.pth \
  --output-dir outputs/features/full/vicreg/small_cnn/seed42 \
  --batch-size 64 --num-workers 4
```

### 4.6 Tune and run probes

#### Make shortcuts

```bash
make svm-gridsearch
make probes
make teacher-probes
```

#### Equivalent Bash tuning commands

Tune linear and RBF SVM parameters once on one VICReg cache:

```bash
python3 -m evaluation.svm_gridsearch \
  --features-dir outputs/features/full/vicreg/small_cnn/seed42 \
  --kernel rbf --seed 42 --n-splits 5 \
  --n-jobs 4 --output-dir outputs/runs/probes/full

python3 -m evaluation.svm_gridsearch \
  --features-dir outputs/features/full/vicreg/small_cnn/seed42 \
  --kernel linear --seed 42 --n-splits 5 \
  --n-jobs 4 --output-dir outputs/runs/probes/full
```

- `--features-dir`: VICReg cache used for tuning only.
- `--kernel`: `rbf` searches C/gamma; `linear` searches C.
- `--seed`: controls cross-validation splitting and LinearSVC randomness.
- `--n-splits`: number of stratified cross-validation folds.
- `--n-jobs`: number of parallel search jobs.
- `--output-dir`: writes tuned parameter JSON files.

Run the probes for all encoders and student sizes:

#### Make probe shortcuts

```bash
make knn-probes
make svm-rbf-probes
make svm-linear-probes
make teacher-probes
```

#### Representative Bash alternatives

```bash
python3 -m evaluation.knn_evaluate \
  --feature-dir outputs/features/full \
  --approach vicreg --student-cnn small --seeds 42 43 44 \
  --train-pkl datasets/eurosat_train_subsets.pkl \
  --test-pkl datasets/eurosat_test_subset.pkl \
  --max-neighbors 20 --n-jobs 4 \
  --output-dir outputs/runs/probes/full

python3 -m evaluation.svm_evaluate \
  --feature-dir outputs/features/full \
  --approach vicreg --student-cnn small --seeds 42 43 44 \
  --params outputs/runs/probes/full/svm_gridsearch/vicreg/small_cnn/seed42/svm_gridsearch_linear.json \
  --output-dir outputs/runs/probes/full
```

- `--feature-dir`: root containing the extracted feature caches.
- `--approach`: encoder family to evaluate.
- `--student-cnn` / `--seeds`: student size and seed caches to aggregate.
- `--train-pkl` / `--test-pkl`: training-subset and held-out-test indices.
- `--max-neighbors`: maximum k considered by k-NN (`k` is capped by the smallest labeled class).
- `--params`: VICReg-tuned SVM parameter JSON; use the linear or RBF file for the corresponding probe and do not tune separately by encoder or seed.

The KNN and SVM evaluators cover 1%, 10%, 50%, and 100% labeled training fractions. The SVM grid-search parameters are shared across encoders and seeds.

### 4.7 Generate tables, plots, and diagnostics

#### Make shortcuts

```bash
make diagnostics
make encoder-costs
make compute-cost-table
make join-probe-costs
make final-results
make plots
make plot-dataset-samples
```

#### Equivalent Bash commands

```bash
python3 -m evaluation.representation_diagnostics \
  --features-dir outputs/features/full/random_baseline/small_cnn/seed42 \
  --features-dir outputs/features/full/vicreg/small_cnn/seed42 \
  --features-dir outputs/features/full/distillation/projector_mlp/small_cnn/seed42 \
  --features-dir outputs/features/full/distillation/projector_linear/small_cnn/seed42 \
  --features-dir outputs/features/full/dino_vits16 \
  --eurosat-root datasets/EuroSAT_RGB \
  --test-pkl datasets/eurosat_test_subset.pkl \
  --perplexity 30 --random-state 42 \
  --output-dir outputs/runs/probes/full/representation_diagnostics/small

python3 -m scripts.measure_student_cost \
  --teacher-checkpoint dino_deitsmall16_pretrain.pth \
  --output outputs/runs/probes/full/encoder_costs.csv \
  --warmup 50 --iterations 200 --latency-batch-size 1

python3 -m evaluation.compute_cost_table \
  --checkpoint-root outputs/checkpoints/full \
  --teacher-feature-dir outputs/features/full/dino_vits16 \
  --output-csv outputs/runs/probes/full/compute_costs.csv \
  --small-seeds 42 43 44 --large-seeds 42 43

python3 -m evaluation.join_encoder_costs \
  --costs-csv outputs/runs/probes/full/encoder_costs.csv \
  --results-dir outputs/runs/probes/full \
  --output-csv outputs/runs/probes/full/summarized_results.csv

python3 -m scripts.create_final_results \
  --input-csv outputs/runs/probes/full/summarized_results.csv \
  --output-csv outputs/runs/probes/full/final_results.csv

python3 -m scripts.plot_dataset_samples \
  --eurosat-root datasets/EuroSAT_RGB \
  --output outputs/runs/probes/full/eurosat_samples.png \
  --random-state 42
```

- `--features-dir`: repeat once per encoder cache; every cache uses the same held-out test split.
- `--perplexity`: t-SNE neighborhood setting; keep it fixed across encoders for a fair comparison.
- `--random-state`: random seed for reproducible t-SNE results.
- `--warmup` / `--iterations`: number of untimed and timed encoder forward passes.
- `--latency-batch-size`: batch size used for latency measurements.
- `--checkpoint-root` / `--teacher-feature-dir`: source checkpoints and teacher metadata.
- `--small-seeds` / `--large-seeds`: seeds aggregated into the compute table.
- `--costs-csv` / `--results-dir` / `--output-csv`: cost input, probe-result input, and combined-output paths.
- `--input-csv` / `--output-csv`: create the final aggregated CSV.
- `--eurosat-root` / `--output` / `--random-state`: sample-grid dataset, image destination, and reproducibility seed.

For label-efficiency and distillation-gap plots:

```bash
make plot-label-efficiency-svm-linear
make plot-label-efficiency-svm-rbf
make plot-label-efficiency-knn
make plot-distillation-gap-combined
```

```bash
python3 -m evaluation.plot_label_efficiency \
  --probe linear --input-dir outputs/runs/probes/full/svm_evaluation \
  --output-dir outputs/runs/probes/full/label_efficiency

python3 -m evaluation.plot_label_efficiency \
  --probe rbf --input-dir outputs/runs/probes/full/svm_evaluation \
  --output-dir outputs/runs/probes/full/label_efficiency

python3 -m evaluation.plot_label_efficiency \
  --probe knn --input-dir outputs/runs/probes/full \
  --output-dir outputs/runs/probes/full/label_efficiency

python3 -m evaluation.plot_distillation_gap \
  --combined \
  --output-dir outputs/runs/probes/full/destillation_gaps
```

- `--probe`: selects `linear`, `rbf`, or `knn` results.
- `--input-dir`: directory containing nested probe summaries.
- `--output-dir`: destination for generated figures and tables.
- `--projector-type`: `all` compares MLP and linear distillation projectors.
- `--combined`: used by the Make target to combine KNN and both SVM gap plots.

### 4.8 Run everything or a smoke test

#### Make shortcut

```bash
make run-experiments
```

This runs feature extraction, training, tuning, probes, diagnostics, plots, cost analysis, and final result aggregation in one pipeline.

**Alternatively**, use the smoke-test Make target:

```bash
make run-experiments-smoke
```

The smoke target reuses the same pipeline with `configs/smoke.json`, smoke output directories, 2 SVM cross-validation splits, 16-image extraction batches, and no data-loader workers.

## 5. Useful Make shortcuts

- `make vicreg-small` or `make vicreg-large`: train only one VICReg student size.
- `make distillation-small` or `make distillation-large`: train only one MLP-distilled student size.
- `make distillation-small-linear` or `make distillation-large-linear`: train only one linear-projector ablation size.
- `make svm-gridsearch-linear` or `make svm-gridsearch-rbf`: tune only one SVM kernel.
- `make tensorboard`: open logs from `outputs/checkpoints/` on port 6006.
- `make clean`: remove generated files under `outputs/`.
