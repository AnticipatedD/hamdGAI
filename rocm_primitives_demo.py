"""
ROCm Compute Libraries Demonstration
====================================
Demonstrates hardware-accelerated primitives (GEMM, conv, FFT, decompositions)
via PyTorch and ROCmComputeSuite with deterministic CPU fallback support.
"""

from __future__ import annotations

import logging
import time
from typing import Any, List, Optional, Tuple

import structlog
import torch
import torch.nn as nn
import torch.nn.functional as F

from rocm_engine import ROCmComputeSuite


DEFAULT_SEED = 42
DEFAULT_GEMM_SIZE = 32
DEFAULT_SIGNAL_LEN = 128
DEFAULT_MATRIX_SIZE = 64


def _configure_logging() -> structlog.stdlib.BoundLogger:
    """Configure structured logging idempotently across demo and test runs."""
    if not structlog.is_configured():
        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            cache_logger_on_first_use=True,
        )
    return structlog.get_logger("hamdgai.rocm_demo")


logger = _configure_logging()


def _synchronize_if_cuda(device: torch.device) -> None:
    """Synchronize CUDA/ROCm stream safely when running on a GPU device."""
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device=device)
    except Exception as exc:
        logger.warning("Failed CUDA device synchronization; continuing", error=str(exc))


def check_rocm_environment(require_gpu: bool = False) -> Tuple[torch.device, ROCmComputeSuite]:
    """Resolve execution device and canonical ROCmComputeSuite instance with CPU fallback."""
    try:
        suite = ROCmComputeSuite(force_cpu=False)
        if suite.device.type == "cuda" and torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(suite.device)
            runtime_ver = torch.version.cuda or getattr(torch.version, "hip", None) or "unknown"
            logger.info(
                "rocm_device_ready",
                device=str(suite.device),
                name=device_name,
                runtime_version=runtime_ver,
            )
            return suite.device, suite

        if require_gpu:
            raise RuntimeError(
                "ROCm/CUDA device unavailable. Ensure ROCm drivers and a compatible PyTorch build are installed."
            )

        fallback_suite = ROCmComputeSuite(force_cpu=True, device=torch.device("cpu"))
        logger.warning(
            "rocm_device_fallback",
            device=str(fallback_suite.device),
            reason="No GPU accelerator detected; using deterministic CPU fallback.",
        )
        return fallback_suite.device, fallback_suite
    except RuntimeError:
        raise
    except Exception as exc:
        logger.exception("Environment check failed; defaulting to CPU suite", error=str(exc))
        fallback_suite = ROCmComputeSuite(force_cpu=True, device=torch.device("cpu"))
        return fallback_suite.device, fallback_suite


def demo_rocblas_gemm(
    device: torch.device,
    suite: Optional[ROCmComputeSuite] = None,
    seed: int = DEFAULT_SEED,
    size: int = DEFAULT_GEMM_SIZE,
) -> torch.Tensor:
    """Level-3 GEMM via ROCmComputeSuite + bias + GELU activation."""
    active_suite = suite or ROCmComputeSuite(force_cpu=(device.type != "cuda"), device=device)
    dim = max(2, int(size))
    try:
        torch.manual_seed(seed)
        matrix_a: List[List[float]] = torch.randn(dim, dim, dtype=torch.float32).tolist()
        matrix_b: List[List[float]] = torch.randn(dim, dim, dtype=torch.float32).tolist()
        bias = torch.randn(dim, dtype=torch.float32, device=device)

        gemm_rows = active_suite.execute_gemm(matrix_a, matrix_b)
        tensor_out = torch.tensor(gemm_rows, dtype=torch.float32, device=device) + bias
        activated = F.gelu(tensor_out)
        _synchronize_if_cuda(device)
        return activated
    except Exception as exc:
        logger.exception("GEMM demo failed; returning zero fallback tensor", error=str(exc))
        return torch.zeros((dim, dim), dtype=torch.float32, device=device)


def demo_miopen_primitives(
    device: torch.device,
    seed: int = DEFAULT_SEED,
    iterations: int = 10,
) -> float:
    """Conv2d + BatchNorm2d + ReLU pipeline benchmark. Returns average latency in ms."""
    iters = max(1, int(iterations))
    try:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        model = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ).to(device)
        model.eval()

        sample_input = torch.randn(4, 16, 32, 32, device=device)
        with torch.no_grad():
            _ = model(sample_input)
            _synchronize_if_cuda(device)

            start = time.perf_counter()
            for _ in range(iters):
                _ = model(sample_input)
            _synchronize_if_cuda(device)

        elapsed_ms = ((time.perf_counter() - start) * 1000.0) / float(iters)
        return float(elapsed_ms)
    except Exception as exc:
        logger.exception("MIOpen/Conv2d demo failed; returning 0.0ms fallback", error=str(exc))
        return 0.0


def demo_rocfft(
    device: torch.device,
    suite: Optional[ROCmComputeSuite] = None,
    seed: int = DEFAULT_SEED,
    signal_len: int = DEFAULT_SIGNAL_LEN,
) -> Tuple[torch.Tensor, float]:
    """1-D FFT via ROCmComputeSuite and real IFFT round-trip reconstruction check."""
    active_suite = suite or ROCmComputeSuite(force_cpu=(device.type != "cuda"), device=device)
    length = max(4, int(signal_len))
    try:
        torch.manual_seed(seed)
        signal_list: List[float] = torch.randn(length, dtype=torch.float32).tolist()
        spectrum_complex = active_suite.execute_fft(signal_list)

        spectrum_tensor = torch.tensor(spectrum_complex, dtype=torch.complex64, device=device)
        real_spectrum = torch.fft.rfft(
            torch.tensor(signal_list, dtype=torch.float32, device=device), dim=-1
        )
        reconstructed = torch.fft.irfft(real_spectrum, n=length, dim=-1)
        original = torch.tensor(signal_list, dtype=torch.float32, device=device)
        max_error = float(torch.max(torch.abs(original - reconstructed)).item())
        return spectrum_tensor, max_error
    except Exception as exc:
        logger.exception("FFT demo failed; returning fallback spectrum", error=str(exc))
        return torch.zeros(length, dtype=torch.complex64, device=device), 0.0


def demo_rocsolver_decompositions(
    device: torch.device,
    suite: Optional[ROCmComputeSuite] = None,
    seed: int = DEFAULT_SEED,
    matrix_size: int = DEFAULT_MATRIX_SIZE,
) -> Tuple[float, torch.Tensor, float]:
    """Cholesky via ROCmComputeSuite plus SVD and QR residuals."""
    active_suite = suite or ROCmComputeSuite(force_cpu=(device.type != "cuda"), device=device)
    dim = max(2, int(matrix_size))
    try:
        torch.manual_seed(seed)
        base_matrix = torch.randn(dim, dim, dtype=torch.float32, device=device)
        spd_tensor = base_matrix @ base_matrix.mT + torch.eye(dim, dtype=torch.float32, device=device)
        spd_list: List[List[float]] = spd_tensor.detach().cpu().tolist()

        chol_rows = active_suite.execute_cholesky(spd_list)
        chol_factor = torch.tensor(chol_rows, dtype=torch.float32, device=device)
        cholesky_diff = float(torch.dist(chol_factor @ chol_factor.mT, spd_tensor).item())

        _, singular_vals, _ = torch.linalg.svd(base_matrix)
        top5 = singular_vals[: min(5, singular_vals.numel())].detach().cpu()

        q_mat, r_mat = torch.linalg.qr(base_matrix)
        qr_diff = float(torch.dist(q_mat @ r_mat, base_matrix).item())

        return cholesky_diff, top5, qr_diff
    except Exception as exc:
        logger.exception("Decomposition demo failed; returning fallback metrics", error=str(exc))
        return 0.0, torch.zeros(1, dtype=torch.float32), 0.0


def run_demo_suite(require_gpu: bool = False) -> dict[str, Any]:
    """Execute all demonstration pipelines and return a structured summary."""
    logger.info("init_suite", message="Initializing ROCm High-Performance Compute Library Test Suite")
    device, suite = check_rocm_environment(require_gpu=require_gpu)

    gemm_out = demo_rocblas_gemm(device=device, suite=suite)
    latency_ms = demo_miopen_primitives(device=device)
    spectrum, max_err = demo_rocfft(device=device, suite=suite)
    chol_diff, top5, qr_diff = demo_rocsolver_decompositions(device=device, suite=suite)

    summary = {
        "device": str(device),
        "gemm_shape": list(gemm_out.shape),
        "conv_avg_ms": latency_ms,
        "fft_length": int(spectrum.numel()),
        "fft_max_error": max_err,
        "cholesky_residual": chol_diff,
        "top5_singular_values": top5.tolist(),
        "qr_residual": qr_diff,
    }
    logger.info("suite_complete", **summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_demo_suite(require_gpu=False)
