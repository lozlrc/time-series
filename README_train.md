# Training Deep Linear Networks

This workspace includes `train_deep_linear.py`, a NumPy-based training script for full-batch gradient descent experiments on synthetic datasets produced by `generate_dataset.py`.

## What the Script Trains

The script trains a depth-`N` deep linear network of the form

`f(x) = W_N ... W_1 x`

with no nonlinearities and no biases. The model acts on column-major inputs, so a dataset is expected to provide:

- `X` with shape `(dx, m)` or `X_white` with shape `(dx, m)`
- `Y` with shape `(dy, m)`

If `X_white` is present in the dataset, the script uses it automatically. Otherwise, it trains on `X`.

## Loss Function

Training uses full-batch gradient descent on the squared loss

`L = 0.5 / m * ||W_N ... W_1 X - Y||_F^2`

where:

- `m` is the number of samples
- `||.||_F` is the Frobenius norm

There is no minibatching, no momentum, no Adam, and no PyTorch. Gradients are implemented manually with NumPy backpropagation through the matrix chain.

## Network Shapes

The script supports arbitrary depth without bottlenecks by default.

- For `depth = 1`, the single layer has shape `[dy, dx]`
- For `depth = 2`, layer shapes are `[hidden_width, dx]` and `[dy, hidden_width]`
- For `depth > 2`, the first layer maps `dx -> hidden_width`, the middle layers map `hidden_width -> hidden_width`, and the final layer maps `hidden_width -> dy`

If `--hidden_width` is not provided, it defaults to `max(dx, dy)`.

## Expected Dataset Format

Datasets should be `.npz` files produced by `generate_dataset.py`. The loader expects:

- `Y` always present
- `X_white` optionally present
- `X` present when `X_white` is absent
- `metadata` optionally present as a JSON string

The training script also reads and stores the dataset metadata inside the saved run configuration for later comparison.

## Outputs Per Run

Each training run writes an output directory containing:

- `run_results.json` with:
  - config
  - loss history
  - final loss
  - seed
  - dataset path
- `loss_curve.png` with the training loss curve
- `final_weights.npz` with the learned layer matrices

During training, the script prints progress every 100 steps and prints the final loss and output paths at the end.

## Example Command

```bash
python3 train_deep_linear.py \
  --dataset data/homogeneous_baseline/seed_0.npz \
  --depth 3 \
  --hidden_width 20 \
  --lr 0.01 \
  --steps 2000 \
  --init_scale 0.01 \
  --seed 0 \
  --output_dir results/homogeneous_baseline/depth3/seed_0
```

If you want to use one of the example datasets already in this repo, you can run:

```bash
python3 train_deep_linear.py \
  --dataset data/homogeneous_seed0.npz \
  --depth 3 \
  --hidden_width 20 \
  --lr 0.01 \
  --steps 2000 \
  --init_scale 0.01 \
  --seed 0 \
  --output_dir results/homogeneous_seed0/depth3/seed_0
```

## Running Multiple Seeds

To study averaging across random initializations or datasets, repeat the same experiment with different `--seed` values and separate output directories. For example:

```bash
python3 train_deep_linear.py --dataset data/homogeneous_seed0.npz --depth 3 --hidden_width 20 --lr 0.01 --steps 2000 --init_scale 0.01 --seed 0 --output_dir results/homogeneous_seed0/depth3/seed_0
python3 train_deep_linear.py --dataset data/homogeneous_seed0.npz --depth 3 --hidden_width 20 --lr 0.01 --steps 2000 --init_scale 0.01 --seed 1 --output_dir results/homogeneous_seed0/depth3/seed_1
python3 train_deep_linear.py --dataset data/homogeneous_seed0.npz --depth 3 --hidden_width 20 --lr 0.01 --steps 2000 --init_scale 0.01 --seed 2 --output_dir results/homogeneous_seed0/depth3/seed_2
```

If you want to average curves later, load each run's `run_results.json`, extract `loss_history`, stack the histories across seeds, and compute means or confidence bands step by step.

## Comparing Averaged Curves

A simple comparison workflow is:

1. Generate multiple datasets or reuse one dataset with multiple initialization seeds.
2. Train the same architecture for each seed.
3. Load all `run_results.json` files for a condition.
4. Average the saved `loss_history` arrays across runs.
5. Plot the mean loss curve for each condition, such as:
   - homogeneous vs mixture
   - whitened vs non-whitened
   - depth 2 vs depth 3 vs depth 5
   - different learning rates or initialization scales

That makes it easy to compare optimization behavior across experimental settings while keeping the training rule fixed.
