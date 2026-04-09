# Dataset Generator for Deep Linear Network Experiments

This workspace includes `generate_dataset.py`, a small synthetic data generator for squared-loss experiments on deep linear networks. The generator keeps the mathematical column-major convention throughout:

- `X` has shape `(dx, m)`
- `Y` has shape `(dy, m)`
- optional `X_white` also has shape `(dx, m)`

## Regimes

### 1. Homogeneous

The homogeneous regime uses a single linear teacher:

`x ~ N(0, Sigma_x)`

`y = A x + eps`

where:

- `Sigma_x` is the chosen input covariance
- `A` is a teacher matrix with controlled singular values from `smax` down to `smin`
- `eps ~ N(0, sigma^2 I)` is independent mean-zero noise

For this regime, the true population regression target under squared loss is exactly `A`, because the noise is independent of `x` and has mean zero.

### 2. Mixture

The mixture regime uses a shared input distribution but two possible teachers:

`x ~ N(0, Sigma_x)`

`z ~ Bernoulli(pi)`

`y = A1 x + eps` if `z = 0`

`y = A2 x + eps` if `z = 1`

The `alignment` flag controls how `A2` is chosen:

- `same`: `A2 = A1`
- `scaled`: `A2 = 0.5 * A1`
- `opposite`: `A2 = -A1`
- `random`: `A2` is an independent teacher with the same singular values

For squared-loss regression onto `x`, the population target is the mixture average:

`(1 - pi) A1 + pi A2`

again because the additive noise is independent and mean zero.

## Input Covariance

The script supports three covariance families for `Sigma_x`:

- `identity`: `Sigma_x = I`
- `toeplitz`: `Sigma_x[i, j] = rho^|i-j|`
- `spiked`: `Sigma_x = I + rho * u u^T` for a random unit vector `u`

If whitening is enabled, the script computes the empirical covariance

`Sigma_hat = X X^T / m`

and returns

`X_white = Sigma_hat^{-1/2} X`

using an eigendecomposition of `Sigma_hat`.

## Saved Files

Running the generator produces two files:

1. An `.npz` archive containing:
   - `X`
   - `Y`
   - `X_white` if whitening is enabled
   - `metadata`, stored as a JSON string

2. A sibling `.json` file containing the same metadata in readable form

The metadata includes:

- regime
- seed
- dimensions
- sample count
- noise standard deviation
- covariance parameters
- teacher singular values
- a clear description of the true population target

For mixture datasets, the `.npz` file also stores the sampled component labels as `labels` to make later analysis easier.

## Example Commands

Homogeneous example:

```bash
python generate_dataset.py \
  --regime homogeneous \
  --m 500 \
  --dx 20 \
  --dy 20 \
  --sigma 0.05 \
  --cov_type identity \
  --smin 0.2 \
  --smax 1.0 \
  --seed 0 \
  --whiten true \
  --output data/homogeneous_seed0.npz
```

Mixture example:

```bash
python generate_dataset.py \
  --regime mixture \
  --m 500 \
  --dx 20 \
  --dy 20 \
  --sigma 0.05 \
  --cov_type identity \
  --smin 0.2 \
  --smax 1.0 \
  --mix_pi 0.5 \
  --alignment opposite \
  --seed 0 \
  --whiten true \
  --output data/mixture_seed0.npz
```

## Regenerating Multiple Seeds

To average experiments over several random seeds, run the script repeatedly with different `--seed` values and distinct output filenames. For example:

```bash
python generate_dataset.py --regime homogeneous --m 500 --dx 20 --dy 20 --sigma 0.05 --cov_type identity --smin 0.2 --smax 1.0 --seed 0 --whiten true --output data/homogeneous_seed0.npz
python generate_dataset.py --regime homogeneous --m 500 --dx 20 --dy 20 --sigma 0.05 --cov_type identity --smin 0.2 --smax 1.0 --seed 1 --whiten true --output data/homogeneous_seed1.npz
python generate_dataset.py --regime homogeneous --m 500 --dx 20 --dy 20 --sigma 0.05 --cov_type identity --smin 0.2 --smax 1.0 --seed 2 --whiten true --output data/homogeneous_seed2.npz
```

That pattern makes it straightforward to plug the saved arrays into a later deep linear network training script and aggregate performance across seeds.
