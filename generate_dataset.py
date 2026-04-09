"""Generate synthetic datasets for deep linear network experiments.

This script creates column-major datasets with inputs ``X`` of shape
``(dx, m)`` and outputs ``Y`` of shape ``(dy, m)``. It supports two regimes:

1. homogeneous: ``y = A x + eps``
2. mixture: a two-component teacher mixture with shared input distribution

Optionally, the script whitens the empirical inputs and stores the result as
``X_white``.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _validate_positive_int(name, value):
    """Validate that a value is a positive integer."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")


def _validate_nonnegative_float(name, value):
    """Validate that a value is a nonnegative float."""
    if value < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {value}.")


def _validate_covariance_args(cov_type, rho):
    """Validate covariance configuration."""
    valid_cov_types = {"identity", "toeplitz", "spiked"}
    if cov_type not in valid_cov_types:
        raise ValueError(
            f"cov_type must be one of {sorted(valid_cov_types)}, got {cov_type}."
        )
    if cov_type == "toeplitz" and not (-0.999 < rho < 0.999):
        raise ValueError("For toeplitz covariance, rho must satisfy -0.999 < rho < 0.999.")
    if cov_type == "spiked" and rho < 0.0:
        raise ValueError("For spiked covariance, rho must be nonnegative.")


def _validate_singular_value_args(dx, dy, smin, smax):
    """Validate singular value configuration."""
    if min(dx, dy) <= 0:
        raise ValueError("dx and dy must both be positive.")
    if smin <= 0.0 or smax <= 0.0:
        raise ValueError("smin and smax must both be positive.")
    if smin > smax:
        raise ValueError(f"smin must be <= smax, got smin={smin}, smax={smax}.")


def _validate_probability(name, value):
    """Validate that a probability lies in [0, 1]."""
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {value}.")


def _parse_bool(text):
    """Parse a boolean flag from common string values."""
    lowered = str(text).strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Could not parse boolean value from {text!r}. Use true or false."
    )


def _sample_orthonormal_columns(rng, n, k):
    """Sample an n x k matrix with orthonormal columns."""
    q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    return q[:, :k]


def _teacher_singular_values(dx, dy, smin, smax):
    """Return the prescribed singular values in descending order."""
    rank = min(dx, dy)
    return np.linspace(smax, smin, rank)


def make_teacher_matrix(dx, dy, smin, smax, seed):
    """Create a teacher matrix with controlled singular values.

    The singular values are linearly spaced from ``smax`` down to ``smin`` over
    ``min(dx, dy)`` modes.
    """
    _validate_singular_value_args(dx, dy, smin, smax)

    rng = np.random.default_rng(seed)
    rank = min(dx, dy)
    u = _sample_orthonormal_columns(rng, dy, rank)
    v = _sample_orthonormal_columns(rng, dx, rank)
    singular_values = _teacher_singular_values(dx, dy, smin, smax)
    return u @ np.diag(singular_values) @ v.T


def make_covariance(dx, cov_type, rho, seed):
    """Construct a positive definite input covariance matrix.

    Supported covariance types:
    - identity: ``I``
    - toeplitz: ``Sigma[i, j] = rho**|i-j|``
    - spiked: ``I + rho * u u^T`` for a random unit vector ``u``
    """
    _validate_positive_int("dx", dx)
    _validate_covariance_args(cov_type, rho)

    if cov_type == "identity":
        return np.eye(dx)

    if cov_type == "toeplitz":
        indices = np.arange(dx)
        return rho ** np.abs(indices[:, None] - indices[None, :])

    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(dx)
    direction /= np.linalg.norm(direction)
    return np.eye(dx) + rho * np.outer(direction, direction)


def _sample_inputs(m, covariance, seed):
    """Sample column-major Gaussian inputs with the given covariance."""
    _validate_positive_int("m", m)
    chol = np.linalg.cholesky(covariance)
    rng = np.random.default_rng(seed)
    standard = rng.standard_normal((covariance.shape[0], m))
    return chol @ standard


def generate_homogeneous(m, dx, dy, sigma, cov_type, rho, smin, smax, seed):
    """Generate a homogeneous linear-Gaussian dataset.

    Returns a pair ``(arrays, metadata)`` where ``arrays`` contains ``X`` and
    ``Y`` and ``metadata`` describes the population data-generating process.
    """
    _validate_positive_int("m", m)
    _validate_positive_int("dx", dx)
    _validate_positive_int("dy", dy)
    _validate_nonnegative_float("sigma", sigma)
    covariance = make_covariance(dx, cov_type, rho, seed + 1)
    teacher = make_teacher_matrix(dx, dy, smin, smax, seed + 2)

    x = _sample_inputs(m, covariance, seed + 3)
    rng = np.random.default_rng(seed + 4)
    noise = sigma * rng.standard_normal((dy, m))
    y = teacher @ x + noise

    singular_values = _teacher_singular_values(dx, dy, smin, smax)
    metadata = {
        "regime": "homogeneous",
        "seed": int(seed),
        "dimensions": {"dx": int(dx), "dy": int(dy)},
        "sample_count": int(m),
        "noise_std": float(sigma),
        "covariance_parameters": {
            "cov_type": cov_type,
            "rho": float(rho),
        },
        "teacher_singular_values": singular_values.tolist(),
        "true_population_target_description": (
            "Inputs follow x ~ N(0, Sigma_x), outputs follow y = A x + eps with "
            "eps independent, mean-zero Gaussian noise. The population regression "
            "target E[y x^T] E[x x^T]^{-1} is A."
        ),
        "population_target_matrix_description": "A",
    }
    arrays = {
        "X": x,
        "Y": y,
    }
    return arrays, metadata


def generate_mixture(
    m,
    dx,
    dy,
    sigma,
    cov_type,
    rho,
    smin,
    smax,
    mix_pi,
    alignment,
    seed,
):
    """Generate a two-component teacher mixture with shared Gaussian inputs.

    The latent component ``z`` equals 1 with probability ``mix_pi``. When
    ``z=0``, outputs are generated by ``A1``; when ``z=1``, outputs are
    generated by ``A2``.
    """
    _validate_positive_int("m", m)
    _validate_positive_int("dx", dx)
    _validate_positive_int("dy", dy)
    _validate_nonnegative_float("sigma", sigma)
    _validate_probability("mix_pi", mix_pi)
    valid_alignments = {"same", "scaled", "opposite", "random"}
    if alignment not in valid_alignments:
        raise ValueError(
            f"alignment must be one of {sorted(valid_alignments)}, got {alignment}."
        )

    covariance = make_covariance(dx, cov_type, rho, seed + 1)
    teacher_1 = make_teacher_matrix(dx, dy, smin, smax, seed + 2)
    if alignment == "same":
        teacher_2 = teacher_1.copy()
    elif alignment == "scaled":
        teacher_2 = 0.5 * teacher_1
    elif alignment == "opposite":
        teacher_2 = -teacher_1
    else:
        teacher_2 = make_teacher_matrix(dx, dy, smin, smax, seed + 5)

    x = _sample_inputs(m, covariance, seed + 3)
    rng = np.random.default_rng(seed + 4)
    labels = (rng.random(m) < mix_pi).astype(np.int64)
    noise = sigma * rng.standard_normal((dy, m))

    teacher_outputs_1 = teacher_1 @ x
    teacher_outputs_2 = teacher_2 @ x
    mask = labels[None, :]
    y = np.where(mask == 0, teacher_outputs_1, teacher_outputs_2) + noise

    singular_values = _teacher_singular_values(dx, dy, smin, smax)
    population_description = (
        "Inputs follow x ~ N(0, Sigma_x). A latent variable z is sampled with "
        f"P(z=1)={mix_pi:.6g} and P(z=0)={1.0 - mix_pi:.6g}. Outputs follow "
        "y = A1 x + eps when z=0 and y = A2 x + eps when z=1, with eps "
        "independent, mean-zero Gaussian noise shared across both components. "
        "The population conditional mean is E[y | x] = ((1-pi) A1 + pi A2) x."
    )
    metadata = {
        "regime": "mixture",
        "seed": int(seed),
        "dimensions": {"dx": int(dx), "dy": int(dy)},
        "sample_count": int(m),
        "noise_std": float(sigma),
        "covariance_parameters": {
            "cov_type": cov_type,
            "rho": float(rho),
        },
        "teacher_singular_values": {
            "A1": singular_values.tolist(),
            "A2": np.linalg.svd(teacher_2, compute_uv=False).tolist(),
        },
        "mixture_parameters": {
            "mix_pi": float(mix_pi),
            "alignment": alignment,
        },
        "true_population_target_description": population_description,
        "population_target_matrix_description": (
            "For squared-loss regression onto x, the population target is "
            "(1-pi) * A1 + pi * A2 because the noise is independent and mean-zero."
        ),
    }
    arrays = {
        "X": x,
        "Y": y,
        "labels": labels,
    }
    return arrays, metadata


def whiten_inputs(X, eps=1e-8):
    """Whiten inputs using the empirical covariance matrix.

    Whitening uses ``Sigma_hat = X X^T / m`` and the symmetric inverse square
    root built from an eigendecomposition.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X.shape}.")
    _validate_nonnegative_float("eps", eps)

    m = X.shape[1]
    if m <= 0:
        raise ValueError("X must contain at least one sample.")

    sigma_hat = (X @ X.T) / m
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_hat)
    inv_sqrt = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues + eps)) @ eigenvectors.T
    x_white = inv_sqrt @ X
    return x_white


def save_dataset(output_path, arrays, metadata):
    """Save dataset arrays to NPZ and metadata to a sibling JSON file."""
    output_path = Path(output_path)
    if output_path.suffix != ".npz":
        raise ValueError(f"output must end in .npz, got {output_path}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_json = json.dumps(metadata, indent=2, sort_keys=True)

    arrays_to_save = dict(arrays)
    arrays_to_save["metadata"] = metadata_json
    np.savez(output_path, **arrays_to_save)

    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(metadata_json + "\n", encoding="utf-8")
    return output_path, metadata_path


def _empirical_covariance_condition_number(X):
    """Compute the empirical covariance condition number."""
    sigma_hat = (X @ X.T) / X.shape[1]
    eigenvalues = np.linalg.eigvalsh(sigma_hat)
    min_eig = np.min(eigenvalues)
    max_eig = np.max(eigenvalues)
    if min_eig <= 0.0:
        return float("inf")
    return float(max_eig / min_eig)


def _build_parser():
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic datasets for deep linear network experiments."
    )
    parser.add_argument("--regime", required=True, choices=["homogeneous", "mixture"])
    parser.add_argument("--m", required=True, type=int, help="Number of samples.")
    parser.add_argument("--dx", required=True, type=int, help="Input dimension.")
    parser.add_argument("--dy", required=True, type=int, help="Output dimension.")
    parser.add_argument("--sigma", required=True, type=float, help="Noise standard deviation.")
    parser.add_argument(
        "--cov_type",
        required=True,
        choices=["identity", "toeplitz", "spiked"],
        help="Input covariance family.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=0.0,
        help="Covariance parameter used by non-identity covariance families.",
    )
    parser.add_argument("--smin", required=True, type=float, help="Minimum teacher singular value.")
    parser.add_argument("--smax", required=True, type=float, help="Maximum teacher singular value.")
    parser.add_argument(
        "--mix_pi",
        type=float,
        default=0.5,
        help="Mixture probability P(z=1); used only for the mixture regime.",
    )
    parser.add_argument(
        "--alignment",
        choices=["same", "scaled", "opposite", "random"],
        default="same",
        help="Relationship between A1 and A2 in the mixture regime.",
    )
    parser.add_argument("--seed", required=True, type=int, help="Base random seed.")
    parser.add_argument(
        "--whiten",
        type=_parse_bool,
        default=True,
        help="Whether to save empirically whitened inputs.",
    )
    parser.add_argument("--output", required=True, help="Path to the output .npz file.")
    return parser


def main():
    """Parse CLI arguments, generate a dataset, and save it to disk."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.regime == "homogeneous":
        arrays, metadata = generate_homogeneous(
            m=args.m,
            dx=args.dx,
            dy=args.dy,
            sigma=args.sigma,
            cov_type=args.cov_type,
            rho=args.rho,
            smin=args.smin,
            smax=args.smax,
            seed=args.seed,
        )
    else:
        arrays, metadata = generate_mixture(
            m=args.m,
            dx=args.dx,
            dy=args.dy,
            sigma=args.sigma,
            cov_type=args.cov_type,
            rho=args.rho,
            smin=args.smin,
            smax=args.smax,
            mix_pi=args.mix_pi,
            alignment=args.alignment,
            seed=args.seed,
        )

    if args.whiten:
        arrays["X_white"] = whiten_inputs(arrays["X"])
        metadata["whitening"] = {
            "enabled": True,
            "method": "empirical Sigma_hat^{-1/2} via eigendecomposition",
            "eps": 1e-8,
        }
    else:
        metadata["whitening"] = {
            "enabled": False,
            "method": None,
            "eps": None,
        }

    output_path, metadata_path = save_dataset(args.output, arrays, metadata)

    x_shape = tuple(arrays["X"].shape)
    y_shape = tuple(arrays["Y"].shape)
    x_white_shape = tuple(arrays["X_white"].shape) if "X_white" in arrays else None
    condition_number = _empirical_covariance_condition_number(arrays["X"])
    singular_values = metadata["teacher_singular_values"]

    print("Dataset summary")
    print(f"X shape: {x_shape}")
    print(f"Y shape: {y_shape}")
    print(f"X_white shape: {x_white_shape}")
    print(f"Empirical covariance condition number: {condition_number:.6g}")
    print(f"Teacher singular values: {json.dumps(singular_values)}")
    print(f"NPZ path: {output_path}")
    print(f"Metadata path: {metadata_path}")


if __name__ == "__main__":
    main()
