"""ROCm accelerated compute engine with deterministic CPU fallback capabilities."""

from __future__ import annotations

from typing import List, Optional

import structlog
import torch


def _configure_logging() -> structlog.stdlib.BoundLogger:
    """Configure structured logging once without overriding active setups."""
    if not structlog.is_configured():
        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            cache_logger_on_first_use=True,
        )
    return structlog.get_logger("hamdgai.rocm_engine")


logger = _configure_logging()


class ROCmComputeSuite:
    """Canonical ROCm/PyTorch compute suite for GEMM, FFT, and Cholesky primitives."""

    def __init__(
        self,
        force_cpu: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        try:
            if device is not None:
                self.device = device
            elif not force_cpu and torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")

            logger.info(
                "Initialized ROCm compute suite",
                device=str(self.device),
                force_cpu=bool(force_cpu),
            )
        except Exception as exc:
            logger.exception("Failed to initialize compute device; falling back to CPU", error=str(exc))
            self.device = torch.device("cpu")

    def execute_gemm(
        self,
        matrix_a: List[List[float]],
        matrix_b: List[List[float]],
    ) -> List[List[float]]:
        """Execute General Matrix Multiplication (GEMM) on the configured target device."""
        if not matrix_a or not matrix_b:
            raise ValueError("Both matrix_a and matrix_b must be non-empty 2D lists.")

        try:
            tensor_a = torch.tensor(matrix_a, dtype=torch.float32, device=self.device)
            tensor_b = torch.tensor(matrix_b, dtype=torch.float32, device=self.device)

            if tensor_a.ndim != 2 or tensor_b.ndim != 2:
                raise ValueError("GEMM inputs must be 2D matrices.")
            if tensor_a.shape[1] != tensor_b.shape[0]:
                raise ValueError(
                    f"Incompatible GEMM dimensions: {tuple(tensor_a.shape)} and {tuple(tensor_b.shape)}."
                )

            result = torch.matmul(tensor_a, tensor_b)
            output: List[List[float]] = result.detach().cpu().tolist()
            logger.info("Executed GEMM", shape=list(result.shape), device=str(self.device))
            return output
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("GEMM execution failed", error=str(exc), device=str(self.device))
            raise RuntimeError(f"ROCm GEMM execution failed: {exc}") from exc

    def execute_fft(self, signal: List[float]) -> List[complex]:
        """Execute 1D Fast Fourier Transform (FFT) on the configured target device."""
        if not signal:
            raise ValueError("Signal input must be a non-empty 1D list.")

        try:
            tensor_signal = torch.tensor(signal, dtype=torch.float32, device=self.device)
            if tensor_signal.ndim != 1:
                raise ValueError("FFT input must be a 1D signal sequence.")

            result = torch.fft.fft(tensor_signal)
            output: List[complex] = [complex(val) for val in result.detach().cpu().tolist()]
            logger.info("Executed 1D FFT", length=len(output), device=str(self.device))
            return output
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("FFT execution failed", error=str(exc), device=str(self.device))
            raise RuntimeError(f"ROCm FFT execution failed: {exc}") from exc

    def execute_cholesky(
        self,
        symmetric_matrix: List[List[float]],
    ) -> List[List[float]]:
        """Execute Cholesky decomposition on a symmetric positive-definite matrix."""
        if not symmetric_matrix:
            raise ValueError("Symmetric matrix input must be non-empty.")

        try:
            tensor_matrix = torch.tensor(
                symmetric_matrix, dtype=torch.float32, device=self.device
            )
            if tensor_matrix.ndim != 2 or tensor_matrix.shape[0] != tensor_matrix.shape[1]:
                raise ValueError("Cholesky input must be a square 2D matrix.")

            result = torch.linalg.cholesky(tensor_matrix)
            output: List[List[float]] = result.detach().cpu().tolist()
            logger.info("Executed Cholesky", shape=list(result.shape), device=str(self.device))
            return output
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("Cholesky execution failed", error=str(exc), device=str(self.device))
            raise RuntimeError(f"ROCm Cholesky execution failed: {exc}") from exc
