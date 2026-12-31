"""Agent control loop and tool execution boundary for hamdGAI."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import jsonschema
from openai import OpenAI
import structlog

from config import Settings
from errors import BudgetExceededError, ModelInferenceError, ToolExecutionError
from rag_pipeline import RAGPipeline

DEFAULT_RAG_FALLBACK_CONTEXT = "Execute objectives using tools. RAG context unavailable."
DEFAULT_MAX_STEPS = 5
DEFAULT_EMPTY_OUTPUT = ""


def _configure_logging() -> structlog.stdlib.BoundLogger:
    """Configure structured JSON logging once without clobbering existing handlers."""
    if not structlog.is_configured():
        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(),
            ],
            cache_logger_on_first_use=True,
        )
    return structlog.get_logger("hamdgai.control_loop")


logger = _configure_logging()


class Tool:
    """Validated callable tool registered with AgentControlLoop."""

    def __init__(
        self,
        name: str,
        description: str,
        schema: Dict[str, Any],
        handler: Callable[..., Any],
    ) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("Tool name must be a non-empty string.")
        if not isinstance(schema, dict):
            raise ValueError(f"Tool '{name}' schema must be a dictionary.")
        if not callable(handler):
            raise ValueError(f"Tool '{name}' handler must be callable.")

        self.name = name
        self.description = description
        self.schema = schema
        self.handler = handler

    def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Validate arguments against the tool schema, then invoke the handler."""
        payload = arguments if isinstance(arguments, dict) else {}
        try:
            logger.info("Executing tool", tool_name=self.name)
            jsonschema.validate(instance=payload, schema=self.schema)
            runtime_output = self.handler(**payload)
            return {"status": "success", "output": runtime_output}
        except jsonschema.ValidationError as ve:
            logger.error("Schema validation failed", tool_name=self.name, error=str(ve))
            return {"status": "error", "result": f"Schema violation: {ve}"}
        except TypeError as te:
            logger.exception("Parameter mismatch at tool boundary", tool_name=self.name)
            raise ToolExecutionError(
                f"Tool '{self.name}' payload signature violation: {te}"
            ) from te
        except Exception as exc:
            logger.exception("Unexpected tool execution failure", tool_name=self.name)
            raise ToolExecutionError(
                f"Execution failed inside tool '{self.name}': {exc}"
            ) from exc


class AgentControlLoop:
    """Deterministic multi-step agent execution loop with schema-checked tools."""

    def __init__(
        self,
        config: Settings,
        client: Optional[OpenAI] = None,
        rag_pipeline: Optional[RAGPipeline] = None,
    ) -> None:
        self.config = config
        self.max_steps = max(1, int(getattr(config, "max_steps", DEFAULT_MAX_STEPS)))
        top_k = max(1, int(getattr(config, "top_k", 3)))

        self.client = client if client is not None else OpenAI(
            api_key=config.rocm_api_key,
            base_url=config.rocm_engine_url,
        )
        self.rag = rag_pipeline if rag_pipeline is not None else RAGPipeline(top_k=top_k)
        self.tools: Dict[str, Tool] = {}

    def register_tool(self, tool: Tool) -> None:
        """Register or replace a validated tool in the control loop registry."""
        if not isinstance(tool, Tool):
            raise ToolExecutionError("Only Tool instances can be registered.")
        self.tools[tool.name] = tool
        logger.info("Registered tool", tool_name=tool.name)

    def _build_system_context(self, task: str) -> str:
        """Retrieve and ground task context while recording fallback states explicitly."""
        try:
            passages = self.rag.retrieve(task)
            grounded_data = self.rag.grounded_answer(task, passages)
            answer_text = ""
            if isinstance(grounded_data, dict):
                answer_text = str(grounded_data.get("answer", "")).strip()

            if answer_text:
                logger.info(
                    "RAG grounding succeeded",
                    passage_count=len(passages) if isinstance(passages, list) else 0,
                )
                return f"Execute objectives using tools. Context: {answer_text}"

            logger.warning("RAG returned empty grounded answer; using fallback context.")
            return DEFAULT_RAG_FALLBACK_CONTEXT
        except NotImplementedError as nie:
            logger.warning("RAG unimplemented method fallback", reason=str(nie))
            return DEFAULT_RAG_FALLBACK_CONTEXT
        except Exception as exc:
            logger.exception("RAG retrieval or grounding failed; using fallback context", error=str(exc))
            return DEFAULT_RAG_FALLBACK_CONTEXT

    def _model_decide(self, history: List[Dict[str, str]]) -> Dict[str, Any]:
        """Request and parse the next structured action from the inference model."""
        content: Optional[str] = None
        try:
            response = self.client.chat.completions.create(
                model=self.config.rocm_model_name,
                messages=history,  # type: ignore[arg-type]
                temperature=0.0,
            )
            choices = getattr(response, "choices", None) or []
            if not choices or getattr(choices[0], "message", None) is None:
                raise ModelInferenceError("Model response contained no choices or message.")

            content = choices[0].message.content
            if not content or not content.strip():
                raise ModelInferenceError("Model returned an empty response.")

            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ModelInferenceError("Model JSON output must be a dictionary.")
            return parsed

        except ModelInferenceError:
            raise
        except json.JSONDecodeError as jde:
            logger.error(
                "Failed to parse JSON from model output",
                raw_output=content,
                error=str(jde),
            )
            raise ModelInferenceError(f"Malformed model output: {jde}") from jde
        except Exception as exc:
            logger.exception("Model inference failed")
            raise ModelInferenceError(f"Inference error: {exc}") from exc

    def run(self, task: str) -> str:
        """Execute the agent control loop until completion or step budget exhaustion."""
        if not task or not task.strip():
            raise ValueError("Task prompt must be a non-empty string.")

        logger.info("Starting agent run", task=task, max_steps=self.max_steps)
        system_context = self._build_system_context(task)

        history: List[Dict[str, str]] = [
            {"role": "system", "content": system_context},
            {"role": "user", "content": task},
        ]

        for step in range(self.max_steps):
            logger.info("Agent step", current_step=step, max_steps=self.max_steps)
            decision = self._model_decide(history)

            if decision.get("status") == "complete":
                output_val = decision.get("output", DEFAULT_EMPTY_OUTPUT)
                logger.info("Task completed", step=step)
                return "" if output_val is None else str(output_val)

            if "tool_name" in decision:
                tool_name = decision["tool_name"]
                raw_args = decision.get("arguments", {})
                if raw_args is None:
                    raw_args = {}
                if not isinstance(raw_args, dict):
                    raise ModelInferenceError("Tool 'arguments' must be a JSON object.")

                if not isinstance(tool_name, str) or tool_name not in self.tools:
                    raise ToolExecutionError(
                        f"Requested tool '{tool_name}' is not registered."
                    )

                execution_result = self.tools[tool_name].execute(raw_args)
                history.append({"role": "assistant", "content": json.dumps(decision)})
                history.append(
                    {
                        "role": "user",
                        "content": f"Tool execution result: {json.dumps(execution_result)}",
                    }
                )
            else:
                raise ModelInferenceError(
                    "Model returned an invalid decision (missing tool_name or complete status)."
                )

        raise BudgetExceededError(
            f"Agent control loop exceeded max_steps ({self.max_steps}) without completing the task."
        )
