---
name: hamdgai-agent-rocm-architect
description: Scaffold, extend, or audit a modular Python 3.11+ AI agent framework with controlled step budgets, grounded RAG retrieval, AMD ROCm PyTorch compute with automatic CPU fallback, Pydantic typed config, structlog and Prometheus observability, FastAPI health checks, Terraform IaC, and pytest CI coverage gates.
---

# hamdGAI — Hybrid Agent Intelligence & AMD Compute Architect

Use this skill whenever the user wants to **build, scaffold, extend, or audit** a reliable, testable Python AI agent system with optional AMD ROCm GPU acceleration and full observability.

## Core Engineering Rules
1. **Every claim matches real code:** Never stub out fake security passes or claim GPU kernels run when falling back to CPU. Surface fallback mode explicitly in logs and health output.
2. **Strict execution budgets:** Every agent control loop enforces a configurable step limit (`AGENT_MAX_STEPS`), typed input/output contracts, centralized exceptions, and clean stop/escalation paths.
3. **Zero hardcoded secrets:** Put all credentials and IDs in `.env.example` placeholders and load them through typed Pydantic settings (`config.py`). Never commit real keys.
4. **Grounded RAG separation:** Keep retrieval (`rag_pipeline.py`) strictly separate from generation so callers can inspect matched sources, similarity scores, and provenance before feeding text to any model.
5. **CPU-safe GPU code:** Write PyTorch/ROCm routines (`rocm_engine.py`) with automatic CPU fallback so CI and developer machines without AMD GPUs can run the full test suite cleanly.

## Target Repository Layout
```text
project/
├── .github/workflows/ci.yml
├── terraform/main.tf
├── tests/
│   ├── test_config.py
│   ├── test_errors.py
│   ├── test_metrics_exporter.py
│   ├── test_rag_pipeline.py
│   ├── test_rocm_engine.py
│   ├── test_rocm_engine_cpu.py
│   └── test_rocm_primitives_demo.py
├── config.py                  # Pydantic settings & env bindings
├── errors.py                  # Centralized exception hierarchy
├── hamdGAI_init.py            # Entry point & bounded agent control loop
├── rag_pipeline.py            # Grounded retrieval & similarity matching
├── rocm_engine.py             # AMD ROCm PyTorch compute + CPU fallback
├── rocm_primitives_demo.py    # GEMM, FFT, convolution & Cholesky demos
├── metrics_exporter.py        # Prometheus metrics exporter
├── health.py                  # FastAPI /health endpoint
├── .env.example               # Placeholder-only env template
├── pyproject.toml
└── requirements-lock.txt
