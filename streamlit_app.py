"""hamdGAI Production Runtime Console — Engineered Agent Loop, Guardrails, RAG & ROCm Compute."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set

import streamlit as st
from openai import OpenAI
from prometheus_client import generate_latest

from config import Settings
from errors import AgentException, BudgetExceededError, ModelInferenceError, ToolExecutionError
from hamdGAI_init import AgentControlLoop, Tool
from metrics_exporter import TelemetryCollector
from rag_pipeline import DEFAULT_DOCUMENTS, RAGPipeline
from rocm_engine import ROCmComputeSuite


class RuntimeSettings(Settings):
    """Extends validated Settings with inference endpoint fields required by AgentControlLoop."""

    rocm_engine_url: str = "http://localhost:8000/v1"
    rocm_model_name: str = "amd/Instinct-Agent-Loop-v1"


class GuardedTool(Tool):
    """Tool wrapper adding permission-based guardrails, latency timing, and trajectory capture."""

    def __init__(
        self,
        name: str,
        description: str,
        schema: Dict[str, Any],
        handler: Any,
        permission_tier: str,
        allowed_tools: Set[str],
        trajectory_sink: List[Dict[str, Any]],
    ) -> None:
        super().__init__(name=name, description=description, schema=schema, handler=handler)
        self.permission_tier = permission_tier
        self.allowed_tools = allowed_tools
        self.trajectory_sink = trajectory_sink

    def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        started = time.perf_counter()
        if self.name not in self.allowed_tools:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            TelemetryCollector.record_tool(self.name, "blocked")
            self.trajectory_sink.append(
                {
                    "phase": "GUARDRAIL_BLOCK",
                    "tool_name": self.name,
                    "permission_tier": self.permission_tier,
                    "arguments": arguments,
                    "status": "blocked",
                    "latency_ms": latency_ms,
                    "output": f"Permission guardrail denied '{self.name}' ({self.permission_tier}).",
                }
            )
            raise ToolExecutionError(
                f"Permission guardrail blocked tool '{self.name}' ({self.permission_tier})."
            )

        with TelemetryCollector.get_step_timer():
            result = super().execute(arguments)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        status = str(result.get("status", "unknown"))
        TelemetryCollector.record_tool(self.name, status)
        self.trajectory_sink.append(
            {
                "phase": "TOOL_EXECUTE",
                "tool_name": self.name,
                "permission_tier": self.permission_tier,
                "arguments": arguments,
                "status": status,
                "latency_ms": latency_ms,
                "output": result,
            }
        )
        return result


class LocalPolicyClient:
    """Deterministic structured-decision policy client implementing the OpenAI chat interface."""

    def __init__(self, inject_schema_fault: bool = False) -> None:
        self.inject_schema_fault = inject_schema_fault
        self.fault_triggered = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model: str, messages: List[Dict[str, str]], temperature: float = 0.0) -> Any:
        user_task = next((m["content"] for m in messages if m["role"] == "user"), "").lower()
        tool_results = [
            m["content"]
            for m in messages
            if m["role"] == "user" and m["content"].startswith("Tool execution result:")
        ]

        if self.inject_schema_fault and not self.fault_triggered:
            self.fault_triggered = True
            decision = {
                "tool_name": "rocm_gemm",
                "arguments": {"matrix_a": "invalid-non-matrix", "matrix_b": [[1.0]]},
            }
            return self._wrap(decision, messages)

        if not tool_results:
            if "fft" in user_task or "signal" in user_task or "spectrum" in user_task:
                decision = {
                    "tool_name": "rocm_fft",
                    "arguments": {"signal": [1.0, 0.5, -0.5, -1.0, 0.25, 0.75, -0.25, 0.0]},
                }
            elif "cholesky" in user_task or "decomp" in user_task or "spd" in user_task:
                decision = {
                    "tool_name": "rocm_cholesky",
                    "arguments": {"symmetric_matrix": [[4.0, 1.0], [1.0, 3.0]]},
                }
            elif "rag" in user_task or "retrieve" in user_task or "knowledge" in user_task:
                decision = {
                    "tool_name": "rag_search",
                    "arguments": {"query": user_task, "top_k": 3},
                }
            else:
                decision = {
                    "tool_name": "rocm_gemm",
                    "arguments": {
                        "matrix_a": [[1.5, 2.0], [3.0, 4.0]],
                        "matrix_b": [[2.0, 0.5], [1.0, 2.5]],
                    },
                }
            return self._wrap(decision, messages)

        last_payload = tool_results[-1].replace("Tool execution result:", "", 1).strip()
        try:
            parsed_last = json.loads(last_payload)
        except json.JSONDecodeError:
            parsed_last = {"raw": last_payload}

        if parsed_last.get("status") == "error" and len(tool_results) == 1:
            # Automatic schema-violation recovery on the next step
            decision = {
                "tool_name": "rocm_gemm",
                "arguments": {
                    "matrix_a": [[1.5, 2.0], [3.0, 4.0]],
                    "matrix_b": [[2.0, 0.5], [1.0, 2.5]],
                },
            }
            return self._wrap(decision, messages)

        summary = {
            "status": "complete",
            "output": f"Completed in {len(tool_results)} tool step(s). Verified output: {json.dumps(parsed_last)}",
        }
        return self._wrap(summary, messages)

    @staticmethod
    def _wrap(decision: Dict[str, Any], messages: List[Dict[str, str]]) -> Any:
        content = json.dumps(decision)
        prompt_tokens = sum(max(1, len(m.get("content", "")) // 4) for m in messages)
        completion_tokens = max(1, len(content) // 4)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )


class ObservableAgentLoop(AgentControlLoop):
    """AgentControlLoop extension recording per-step trajectory, tokens, and Prometheus telemetry."""

    def __init__(
        self,
        config: RuntimeSettings,
        client: Any,
        rag_pipeline: RAGPipeline,
        trajectory_sink: List[Dict[str, Any]],
    ) -> None:
        super().__init__(config=config, client=client, rag_pipeline=rag_pipeline)
        self.trajectory_sink = trajectory_sink
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _build_system_context(self, task: str) -> str:
        started = time.perf_counter()
        ctx = super()._build_system_context(task)
        self.trajectory_sink.append(
            {
                "phase": "RAG_GROUNDING",
                "tool_name": "rag_pipeline",
                "permission_tier": "READ_ONLY",
                "arguments": {"query": task, "top_k": self.rag.top_k},
                "status": "success",
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "output": ctx,
            }
        )
        return ctx

    def _model_decide(self, history: List[Dict[str, str]]) -> Dict[str, Any]:
        started = time.perf_counter()
        decision = super()._model_decide(history)
        prompt_est = sum(max(1, len(m.get("content", "")) // 4) for m in history)
        comp_est = max(1, len(json.dumps(decision)) // 4)
        self.total_prompt_tokens += prompt_est
        self.total_completion_tokens += comp_est
        TelemetryCollector.record_tokens(prompt_est, comp_est)
        self.trajectory_sink.append(
            {
                "phase": "MODEL_DECIDE",
                "tool_name": decision.get("tool_name", "control_loop"),
                "permission_tier": "POLICY",
                "arguments": decision,
                "status": str(decision.get("status", "dispatch")),
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "output": f"tokens(prompt={prompt_est}, completion={comp_est})",
            }
        )
        return decision


def build_compute_tools(
    suite: ROCmComputeSuite,
    rag: RAGPipeline,
    allowed_tools: Set[str],
    trajectory_sink: List[Dict[str, Any]],
) -> List[GuardedTool]:
    def _run_gemm(matrix_a: List[List[float]], matrix_b: List[List[float]]) -> Dict[str, Any]:
        out = suite.execute_gemm(matrix_a, matrix_b)
        return {"device": str(suite.device), "shape": [len(out), len(out[0])], "result": out}

    def _run_fft(signal: List[float]) -> Dict[str, Any]:
        spectrum = suite.execute_fft(signal)
        return {
            "device": str(suite.device),
            "length": len(spectrum),
            "bins": [
                {"real": round(c.real, 4), "imag": round(c.imag, 4), "magnitude": round(abs(c), 4)}
                for c in spectrum
            ],
        }

    def _run_cholesky(symmetric_matrix: List[List[float]]) -> Dict[str, Any]:
        lower = suite.execute_cholesky(symmetric_matrix)
        return {"device": str(suite.device), "lower_triangular": lower}

    def _run_rag_search(query: str, top_k: int = 3) -> Dict[str, Any]:
        passages = rag.retrieve(query, top_k=top_k)
        return rag.grounded_answer(query, passages)

    return [
        GuardedTool(
            name="rocm_gemm",
            description="Execute 2D matrix multiplication via ROCmComputeSuite.",
            schema={
                "type": "object",
                "required": ["matrix_a", "matrix_b"],
                "properties": {
                    "matrix_a": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "matrix_b": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                },
                "additionalProperties": False,
            },
            handler=_run_gemm,
            permission_tier="COMPUTE",
            allowed_tools=allowed_tools,
            trajectory_sink=trajectory_sink,
        ),
        GuardedTool(
            name="rocm_fft",
            description="Execute 1D Fast Fourier Transform via ROCmComputeSuite.",
            schema={
                "type": "object",
                "required": ["signal"],
                "properties": {
                    "signal": {"type": "array", "items": {"type": "number"}},
                },
                "additionalProperties": False,
            },
            handler=_run_fft,
            permission_tier="COMPUTE",
            allowed_tools=allowed_tools,
            trajectory_sink=trajectory_sink,
        ),
        GuardedTool(
            name="rocm_cholesky",
            description="Execute Cholesky decomposition on a symmetric positive-definite matrix.",
            schema={
                "type": "object",
                "required": ["symmetric_matrix"],
                "properties": {
                    "symmetric_matrix": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                },
                "additionalProperties": False,
            },
            handler=_run_cholesky,
            permission_tier="RESTRICTED_COMPUTE",
            allowed_tools=allowed_tools,
            trajectory_sink=trajectory_sink,
        ),
        GuardedTool(
            name="rag_search",
            description="Retrieve and synthesize grounded context from the in-memory corpus.",
            schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "additionalProperties": False,
            },
            handler=_run_rag_search,
            permission_tier="READ_ONLY",
            allowed_tools=allowed_tools,
            trajectory_sink=trajectory_sink,
        ),
    ]


def main() -> None:
    st.set_page_config(
        page_title="hamdGAI — Engineered Agent Loop & Toolkit",
        page_icon="⚡",
        layout="wide",
    )

    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline(top_k=3, documents=DEFAULT_DOCUMENTS)
    if "run_history" not in st.session_state:
        st.session_state.run_history = []

    st.title("hamdGAI — Engineered Agent Control Loop & Toolkit")
    st.caption(
        "Decoupled 5-Layer Architecture: Model • Instructions • Schema-Validated Tools • State & Memory • Control Loop"
    )

    with st.sidebar:
        st.header("Runtime Configuration")
        inference_mode = st.radio(
            "Decision Backend",
            ["Local Structured Policy (Offline-Safe)", "External OpenAI / ROCm vLLM Endpoint"],
        )
        base_url = st.text_input("Engine Base URL", value="https://api.openai.com/v1")
        model_name = st.text_input("Model Identifier", value="gpt-4o-mini")
        api_key = st.text_input(
            "API Key (optional for Local Policy)",
            value=os.getenv("ROCM_API_KEY", ""),
            type="password",
        )
        max_steps = st.slider("Step Budget (max_steps)", min_value=1, max_value=10, value=5)
        top_k = st.slider("RAG top_k", min_value=1, max_value=5, value=3)

        st.divider()
        st.header("Permission Guardrails")
        allow_gemm = st.checkbox("Allow rocm_gemm [COMPUTE]", value=True)
        allow_fft = st.checkbox("Allow rocm_fft [COMPUTE]", value=True)
        allow_cholesky = st.checkbox("Allow rocm_cholesky [RESTRICTED_COMPUTE]", value=True)
        allow_rag = st.checkbox("Allow rag_search [READ_ONLY]", value=True)
        inject_fault = st.checkbox(
            "Inject Schema Violation (Tests Validation + Recovery)",
            value=False,
        )

    allowed_tools: Set[str] = set()
    if allow_gemm:
        allowed_tools.add("rocm_gemm")
    if allow_fft:
        allowed_tools.add("rocm_fft")
    if allow_cholesky:
        allowed_tools.add("rocm_cholesky")
    if allow_rag:
        allowed_tools.add("rag_search")

    suite = ROCmComputeSuite(force_cpu=False)
    rag: RAGPipeline = st.session_state.rag_pipeline
    rag.top_k = top_k

    tab_loop, tab_rag, tab_compute, tab_telemetry = st.tabs(
        [
            "Control Loop & Trajectory",
            "RAG Knowledge Grounding",
            "ROCm Compute Suite",
            "Observability & Prometheus",
        ]
    )

    with tab_loop:
        preset_col1, preset_col2, preset_col3 = st.columns(3)
        default_objective = "Execute ROCm GEMM verification on two 2x2 matrices and report verified dimensions."
        if preset_col1.button("GEMM Kernel Objective", use_container_width=True):
            st.session_state.task_input = default_objective
        if preset_col2.button("1D FFT Signal Objective", use_container_width=True):
            st.session_state.task_input = "Compute 1D FFT spectrum magnitude for the telemetry signal."
        if preset_col3.button("Cholesky SPD Objective", use_container_width=True):
            st.session_state.task_input = "Run Cholesky decomposition on a symmetric positive-definite matrix."

        task_prompt = st.text_area(
            "Agent Objective",
            value=st.session_state.get("task_input", default_objective),
            height=90,
        )

        if st.button("Execute Agent Control Loop", type="primary"):
            trajectory: List[Dict[str, Any]] = []
            cfg = RuntimeSettings(
                rocm_api_key=api_key.strip() or "local-runtime-key",
                azure_subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID", "local-subscription"),
                max_steps=max_steps,
                top_k=top_k,
                rocm_engine_url=base_url.strip(),
                rocm_model_name=model_name.strip(),
            )

            if inference_mode.startswith("External"):
                if not api_key.strip():
                    st.error("Enter an API key in the sidebar for external endpoint execution.")
                    st.stop()
                client: Any = OpenAI(api_key=api_key.strip(), base_url=base_url.strip())
                effective_task = (
                    f"{task_prompt}\n\nRespond ONLY with JSON: "
                    '{"tool_name": "<rocm_gemm|rocm_fft|rocm_cholesky|rag_search>", "arguments": {...}} '
                    'or {"status": "complete", "output": "..."}.'
                )
            else:
                client = LocalPolicyClient(inject_schema_fault=inject_fault)
                effective_task = task_prompt

            loop = ObservableAgentLoop(
                config=cfg,
                client=client,
                rag_pipeline=rag,
                trajectory_sink=trajectory,
            )
            for tool in build_compute_tools(suite, rag, allowed_tools, trajectory):
                loop.register_tool(tool)

            t0 = time.perf_counter()
            try:
                final_output = loop.run(effective_task)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                TelemetryCollector.record_task("success")
                st.success(f"Control Loop Completed in {elapsed_ms} ms")
                st.code(final_output, language="json")
                st.session_state.run_history.insert(
                    0,
                    {
                        "task": task_prompt,
                        "status": "success",
                        "elapsed_ms": elapsed_ms,
                        "prompt_tokens": loop.total_prompt_tokens,
                        "completion_tokens": loop.total_completion_tokens,
                        "trajectory": trajectory,
                    },
                )
            except (ToolExecutionError, BudgetExceededError, ModelInferenceError, AgentException, ValueError) as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                TelemetryCollector.record_task("error")
                st.error(f"{type(exc).__name__}: {exc}")
                st.session_state.run_history.insert(
                    0,
                    {
                        "task": task_prompt,
                        "status": type(exc).__name__,
                        "elapsed_ms": elapsed_ms,
                        "prompt_tokens": loop.total_prompt_tokens,
                        "completion_tokens": loop.total_completion_tokens,
                        "trajectory": trajectory,
                    },
                )

        if st.session_state.run_history:
            latest = st.session_state.run_history[0]
            st.subheader("Latest Execution Trajectory")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Outcome", latest["status"])
            m2.metric("Total Latency", f"{latest['elapsed_ms']} ms")
            m3.metric("Prompt Tokens (est.)", latest["prompt_tokens"])
            m4.metric("Completion Tokens (est.)", latest["completion_tokens"])

            for idx, step in enumerate(latest["trajectory"], start=1):
                with st.expander(
                    f"Step {idx}: {step['phase']} | {step['tool_name']} | {step['status']} ({step['latency_ms']} ms)",
                    expanded=(idx == len(latest["trajectory"])),
                ):
                    st.write("**Permission Tier:**", step["permission_tier"])
                    st.write("**Input / Decision:**")
                    st.json(step["arguments"])
                    st.write("**Output:**")
                    st.write(step["output"])

    with tab_rag:
        st.subheader("In-Memory Corpus Indexing & Grounded Retrieval")
        with st.form("rag_index_form"):
            new_source = st.text_input("Document Source", value="custom-policy")
            new_text = st.text_area(
                "Document Text",
                placeholder="Enter domain knowledge to index into RAGPipeline...",
            )
            if st.form_submit_button("Index Document"):
                added = rag.add_documents([{"source": new_source, "text": new_text}])
                st.info(f"Indexed {added} document(s). Total corpus size: {len(rag._corpus)}")

        rag_query = st.text_input("Retrieval Query", value="ROCm compute primitives observability")
        if st.button("Retrieve & Synthesize Grounded Answer"):
            passages = rag.retrieve(rag_query, top_k=top_k)
            grounded = rag.grounded_answer(rag_query, passages=passages)
            st.json(grounded)

    with tab_compute:
        st.subheader(f"ROCmComputeSuite (Active Target Device: {suite.device})")
        op = st.selectbox("Compute Primitive", ["GEMM (Matrix Multiply)", "1D FFT", "Cholesky Decomposition"])
        if op == "GEMM (Matrix Multiply)":
            a_raw = st.text_input("Matrix A (JSON)", value="[[1.0, 2.0], [3.0, 4.0]]")
            b_raw = st.text_input("Matrix B (JSON)", value="[[2.0, 0.0], [1.0, 2.0]]")
            if st.button("Run GEMM"):
                st.json(suite.execute_gemm(json.loads(a_raw), json.loads(b_raw)))
        elif op == "1D FFT":
            sig_raw = st.text_input("Signal (JSON 1D list)", value="[1.0, 0.0, -1.0, 0.0]")
            if st.button("Run 1D FFT"):
                res = suite.execute_fft(json.loads(sig_raw))
                st.json([{"real": round(c.real, 4), "imag": round(c.imag, 4)} for c in res])
        else:
            spd_raw = st.text_input("Symmetric Positive-Definite Matrix (JSON)", value="[[4.0, 1.0], [1.0, 3.0]]")
            if st.button("Run Cholesky"):
                st.json(suite.execute_cholesky(json.loads(spd_raw)))

    with tab_telemetry:
        st.subheader("Live Prometheus Exposition (`metrics_exporter.py`)")
        raw_metrics = generate_latest().decode("utf-8")
        hamd_lines = [line for line in raw_metrics.splitlines() if "hamdgai_" in line]
        st.code("\n".join(hamd_lines) if hamd_lines else raw_metrics[:2000], language="text")


if __name__ == "__main__":
    main()
