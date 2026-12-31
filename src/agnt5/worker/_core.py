"""Worker implementation for AGNT5 SDK.

Supports functions, entities, workflows, agents, and tools.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Literal

from .. import _sentry
from .._capture import PayloadRedactor, SpanPayloadPolicy
from .._connected_accounts import accounts_metadata, check_deployment_accounts, note_registered
from .._serialization import serialize_to_str
from .._telemetry import (
    ensure_root_otel_handler,
    init_sdk_telemetry,
    run_scope,
    setup_module_logger,
)
from ..exceptions import AutoDiscoveryError, _failure_code
from ..function import FunctionRegistry
from ..progress import Execution
from ..progress import begin_execution as begin_progress_execution
from ..progress import discard_execution as discard_progress_execution
from ..progress import end_execution_scope as end_progress_execution_scope
from ..progress import finish_execution as finish_progress_execution
from ..scorer import (
    BUILTIN_DETERMINISTIC_SCORER_NAMES,
    ScorerRegistry,
    all_builtin_judge_scorers,
    get_builtin_judge_scorer_config,
    register_builtin_scorer_handlers,
)
from ..state import forget_instance_state, keep_pending_reads
from ._discovery import discover_source_paths, discovery_candidates, import_candidates
from ._executors import _RUN_CANCELLED, ExecutorMixin, _pull_terminal_response
from ._prompt_executor import (
    PROMPT_EXECUTOR_COMPONENT_NAME,
    PROMPT_EXECUTOR_INPUT_SCHEMA,
    PROMPT_EXECUTOR_METADATA,
    PROMPT_EXECUTOR_OUTPUT_SCHEMA,
    is_prompt_executor_component,
    prompt_executor_config,
)

logger = setup_module_logger(__name__)

_BUILTIN_COMPONENT_SOURCE = "agnt5_builtin"


def _run_id_of(invocation_id: str) -> str:
    """Run id for an invocation id, dropping any ``:suffix``."""
    return invocation_id.split(":", 1)[0]


class _Attempt:
    """A dispatch of a run that is executing on this worker."""

    def __init__(self, task: asyncio.Task | None, lease_id: str, execution: Execution) -> None:
        self.task = task
        self.lease_id = lease_id
        self.execution = execution
        self._cancelled = False

    def cancel(self) -> None:
        """Stop its handler. Once only: a repeated cancel would interrupt the
        cleanup that the first one started."""
        if self.task is None or self.task.done() or self._cancelled:
            return
        self._cancelled = True
        self.task.cancel()


def _replaced_response(request: Any) -> Any:
    """What an attempt answers once another holds its run: sdk-core sends the
    runtime nothing for ``run.cancelled``."""
    return _pull_terminal_response(request, success=False, event_type=_RUN_CANCELLED)


def _set_positive_int_env(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    os.environ[name] = str(value)


def _configure_worker_environment(
    *,
    coordinator_endpoint: str | None = None,
    project_id: str | None = None,
    deployment_id: str | None = None,
    worker_mode: Literal["push", "pull"] | None = None,
    parked_polling: bool | None = None,
    min_slots: int | None = None,
    max_slots: int | None = None,
    claim_timeout_ms: int | None = None,
) -> None:
    if coordinator_endpoint:
        os.environ["AGNT5_COORDINATOR_ENDPOINT"] = coordinator_endpoint
    if project_id:
        os.environ["AGNT5_PROJECT_ID"] = project_id
    if deployment_id:
        os.environ["AGNT5_DEPLOYMENT_ID"] = deployment_id

    if worker_mode not in (None, "push", "pull"):
        raise ValueError("worker_mode must be 'push' or 'pull'")
    resolved_mode = (
        worker_mode
        or ("pull" if parked_polling else None)
        or os.environ.get("AGNT5_WORKER_MODE")
        or "pull"
    )
    if resolved_mode == "pull" and parked_polling is False:
        raise ValueError("pull workers always use long polling")
    os.environ["AGNT5_WORKER_MODE"] = resolved_mode

    _set_positive_int_env("AGNT5_MIN_SLOTS", min_slots)
    _set_positive_int_env("AGNT5_MAX_SLOTS", max_slots)
    _set_positive_int_env("AGNT5_CLAIM_TIMEOUT_MS", claim_timeout_ms)


def _is_system_component(component: Any) -> bool:
    """Return True for platform-injected components hidden from user summaries."""
    metadata = getattr(component, "metadata", {}) or {}
    return metadata.get("source") == _BUILTIN_COMPONENT_SOURCE


def _max_output_tokens_config(agent: Any) -> dict[str, str]:
    """The largest output a call of the agent can ask for, as registered config.

    It is the agent's ``max_tokens``, else the limit sdk-core sends its model
    when none is set; omitted when neither is known, such as for a provider
    that picks its own limit. Registration only, not a setting.
    """
    from ..lm._bounds import call_max_output_tokens

    max_tokens = getattr(agent, "max_tokens", None)
    model = getattr(agent, "model", None) or ""
    if max_tokens is None and "/" not in model:
        return {}
    provider = model.split("/", 1)[0]
    value = call_max_output_tokens(provider, model, max_tokens)
    return {"max_output_tokens": str(value)} if value > 0 else {}


def _instance_metadata(agent: Any) -> dict[str, str]:
    """An agent's key kind, and a resource's key name, as registered metadata."""
    metadata: dict[str, str] = {}
    if getattr(agent, "per", None):
        metadata["per"] = agent.per
    if getattr(agent, "key_name", None):
        metadata["key_name"] = agent.key_name
    memory = getattr(agent, "memory", None)
    if memory is not None:
        # Studio shows an agent with memory its files and consolidation
        # panel. Metadata values are strings, so this one is JSON.
        consolidation = memory.consolidation
        metadata["memory"] = json.dumps(
            {
                "roots": list(memory.memory_roots),
                "consolidation_cron": consolidation.cron if consolidation else None,
            }
        )
    metadata.update(accounts_metadata(agent))
    return metadata


class Worker(ExecutorMixin):
    """AGNT5 Worker for registering and executing the components.

    The Worker class manages the lifecycle of your service, including:
    - Registration with the AGNT5 platform
    - Automatic discovery of components
    - Message handling and execution
    - Health monitoring

    Example:
        ```python
        from agnt5 import Worker, function

        @function
        async def process_data(ctx: Context, data: str) -> dict:
            return {"result": data.upper()}

        async def main():
            worker = Worker(
                service_name="data-processor",
                service_version="1.0.0",
                coordinator_endpoint="http://localhost:34186"
            )
            await worker.run()

        if __name__ == "__main__":
            asyncio.run(main())
        ```
    """

    def __init__(
        self,
        service_name: str,
        service_version: str = "1.0.0",
        coordinator_endpoint: str | None = None,
        runtime: str = "standalone",
        metadata: dict[str, str] | None = None,
        functions: list | None = None,
        workflows: list | None = None,
        entities: list | None = None,
        agents: list | None = None,
        tools: list | None = None,
        scorers: list | None = None,
        auto_register: bool = False,
        auto_register_paths: list[str] | None = None,
        pyproject_path: str | None = None,
        max_concurrency: int | None = None,
        project_id: str | None = None,
        deployment_id: str | None = None,
        worker_mode: Literal["push", "pull"] | None = None,
        parked_polling: bool | None = None,
        min_slots: int | None = None,
        max_slots: int | None = None,
        claim_timeout_ms: int | None = None,
        activation_artifact_sha256: str | None = None,
        span_payload_redactor: PayloadRedactor | None = None,
    ):
        """Initialize a new Worker with explicit or automatic component registration.

        The Worker supports two registration modes:

        **Explicit Mode:**
        - Register workflows/agents explicitly, their dependencies are auto-included
        - Optionally register standalone functions/tools for direct API invocation

        **Auto-Registration Mode (development):**
        - Automatically discovers all decorated components in source paths
        - Reads source paths from pyproject.toml or uses explicit paths
        - No need to maintain import lists

        Args:
            service_name: Unique name for this service
            service_version: Version string (semantic versioning recommended)
            coordinator_endpoint: Coordinator endpoint URL (default: from env AGNT5_COORDINATOR_ENDPOINT)
            runtime: Runtime type - "standalone", "docker", "kubernetes", etc.
            metadata: Optional service-level metadata
            functions: List of @function decorated handlers (explicit mode). Only these
                are registered and callable directly; omit it to serve every imported
                @function. A workflow step can call any @function either way.
            workflows: List of @workflow decorated handlers (explicit mode). Only these
                are registered and run; omit it to serve every imported @workflow.
            entities: List of Entity classes (explicit mode)
            agents: List of Agent instances (explicit mode)
            tools: List of Tool instances (explicit mode)
            scorers: List of @scorer decorated handlers (explicit mode)
            auto_register: Enable automatic component discovery (default: False)
            auto_register_paths: Explicit source paths to scan (overrides pyproject.toml discovery)
            pyproject_path: Path to pyproject.toml (default: current directory)
            max_concurrency: Max in-flight invocations this worker serves. Sets the
                local pool size and the coordinator's per-priority headroom denominator.
                Defaults to the AGNT5_MAX_CONCURRENCY env var, then 100. Raise it for
                async/IO-bound LLM workflows; lower it for CPU-bound work.
            project_id: Project routing key. Sets AGNT5_PROJECT_ID for parked polling
                and defaults service metadata `project_id` when not already provided.
            deployment_id: Deployment routing key. Sets AGNT5_DEPLOYMENT_ID for parked
                polling and defaults service metadata `deployment_id` when not already provided.
            worker_mode: Assignment mode. Use "pull" for worker-side polling or "push"
                for stream dispatch. Defaults to AGNT5_WORKER_MODE, then pull.
            parked_polling: Deprecated compatibility alias. True implies
                worker_mode="pull"; pull workers always use long polling.
            min_slots: Minimum parked poll slots to keep open.
            max_slots: Maximum parked poll slots.
            claim_timeout_ms: Lease duration for claimed jobs, in milliseconds.
            activation_artifact_sha256: Immutable deployed artifact SHA-256 used
                in durable activation identity. Managed runtimes normally inject it.
            span_payload_redactor: Synchronous hook for opted-in span input/output.
                Receives a detached, credential-redacted JSON-safe value. Return
                a replacement or None to omit it. Errors omit capture.
        """
        self.service_name = service_name
        self.service_version = service_version
        self.coordinator_endpoint = coordinator_endpoint
        self.runtime = runtime
        self._span_payload_policy = SpanPayloadPolicy(span_payload_redactor)

        # Initialize telemetry before autodiscovery and user startup logs so
        # `agnt5 dev` and headless worker boot logs reach OTEL.
        if init_sdk_telemetry(service_name, service_version):
            ensure_root_otel_handler()

        # Initialize metadata with user-provided values
        self.metadata = dict(metadata or {})
        activation_artifact_sha256 = (
            activation_artifact_sha256
            or self.metadata.get("activation_artifact_sha256")
            or os.getenv("AGNT5_ACTIVATION_ARTIFACT_SHA256")
        )
        if activation_artifact_sha256:
            self.metadata.setdefault("activation_artifact_sha256", activation_artifact_sha256)
            os.environ["AGNT5_ACTIVATION_ARTIFACT_SHA256"] = activation_artifact_sha256
        project_id = project_id or self.metadata.get("project_id")
        deployment_id = deployment_id or self.metadata.get("deployment_id")
        _configure_worker_environment(
            coordinator_endpoint=coordinator_endpoint,
            project_id=project_id,
            deployment_id=deployment_id,
            worker_mode=worker_mode,
            parked_polling=parked_polling,
            min_slots=min_slots,
            max_slots=max_slots,
            claim_timeout_ms=claim_timeout_ms,
        )
        if project_id and "project_id" not in self.metadata:
            self.metadata["project_id"] = project_id
        if deployment_id and "deployment_id" not in self.metadata:
            self.metadata["deployment_id"] = deployment_id

        # Auto-populate identity scopes from environment if not provided.
        # `project_id` carries the project routing key. `tenant_id` is
        # reserved for the customer sub-tenant on the dispatch path and is
        # not stamped from the worker's static config — it arrives per
        # request via dispatch metadata.
        if "project_id" not in self.metadata:
            project_id = os.getenv("AGNT5_PROJECT_ID")
            if project_id:
                self.metadata["project_id"] = project_id

        if "deployment_id" not in self.metadata:
            deployment_id = os.getenv("AGNT5_DEPLOYMENT_ID")
            if deployment_id:
                self.metadata["deployment_id"] = deployment_id

        # Import Rust worker
        try:
            from .. import _core as rust_core
            from .._core import PyComponentInfo, PyTriggerSpec, PyWorker, PyWorkerConfig

            self._PyWorker = PyWorker
            self._PyWorkerConfig = PyWorkerConfig
            self._PyComponentInfo = PyComponentInfo
            self._PyTriggerSpec = PyTriggerSpec
            self._PyActivationClient = getattr(rust_core, "PyActivationClient", None)
        except ImportError as e:
            _sentry.capture_exception(
                e,
                context={
                    "service_name": service_name,
                    "service_version": service_version,
                    "error_location": "Worker.__init__",
                    "error_phase": "rust_core_import",
                },
                tags={
                    "sdk_error": "true",
                    "error_type": "import_error",
                    "component": "rust_core",
                },
                level="error",
            )
            raise ImportError(
                f"Failed to import Rust core worker: {e}. "
                "Make sure agnt5 is properly installed with: pip install agnt5"
            ) from e

        # Create Rust worker
        self._rust_config = self._PyWorkerConfig(
            service_name=service_name,
            service_version=service_version,
            service_type=runtime,
            max_concurrency=max_concurrency,
        )
        self._rust_worker = self._PyWorker(self._rust_config)
        self._activation_client = None
        if self._PyActivationClient is not None:
            from ..activation import ActivationClient, NativeActivationTransport

            endpoint = os.getenv("AGNT5_ENGINE_URL") or coordinator_endpoint
            native_activation_client = self._PyActivationClient(endpoint, self._rust_worker)
            self._activation_client = ActivationClient(
                NativeActivationTransport(native_activation_client, endpoint)
            )

        # ChatBot registry: maps agent name -> ChatBot instance
        # Populated when ChatBot instances are passed in the agents list
        self._chatbots: dict[str, Any] = {}

        # In-flight attempts keyed by run_id, for cooperative cancellation. A
        # run can have several: its parts under one lease, or an attempt that
        # lost its lease and the one that replaced it. Populated/cleared by the
        # tracked-invocation wrapper on the event loop thread; read on the same
        # thread via _on_cancel's call_soon_threadsafe callback.
        self._inflight: dict[str, list[_Attempt]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

        # Create entity state adapter with canonical project identity. The Rust
        # state path still uses the legacy `tenant_id` field name internally.
        from .._core import EntityStateManager as RustEntityStateManager
        from .._state_adapter import StateAdapter as EntityStateAdapter

        project_id = self.metadata.get("project_id", "")
        rust_core = RustEntityStateManager(tenant_id=project_id)
        self._entity_state_adapter = EntityStateAdapter(rust_core=rust_core)

        # Create CheckpointClient for step-level memoization
        try:
            from ..checkpoint import CheckpointClient

            self._checkpoint_client = CheckpointClient()
        except Exception as e:
            logger.warning(f"Failed to create CheckpointClient (memoization disabled): {e}")
            self._checkpoint_client = None

        # Initialize Sentry
        from ..version import _get_version

        sdk_version = _get_version()
        sentry_enabled = _sentry.initialize_sentry(
            service_name=service_name,
            service_version=service_version,
            sdk_version=sdk_version,
        )
        if sentry_enabled:
            _sentry.set_context(
                "service",
                {
                    "name": service_name,
                    "version": service_version,
                    "runtime": runtime,
                },
            )
        else:
            logger.debug("SDK telemetry not enabled")

        # Third-party framework capture (openai, google-adk) — attach before
        # component discovery imports user modules so class-level patches are
        # in place ahead of any client construction.
        try:
            from ..integrations import auto_enable as _capture_auto_enable

            _capture_auto_enable()
        except Exception:
            logger.warning("third-party capture auto-enable failed", exc_info=True)

        # Component registration
        # Component kinds whose list (`functions=`, `workflows=`) names what to
        # serve; see _served.
        self._listed_kinds: set[str] = set()
        if auto_register:
            if any([functions, workflows, entities, agents, tools, scorers]):
                logger.warning(
                    "auto_register=True ignores explicit functions/workflows/entities/agents/tools/scorers parameters. "
                    "Remove explicit params or set auto_register=False to use explicit registration."
                )

            if auto_register_paths:
                source_paths = auto_register_paths
            else:
                source_paths = self._discover_source_paths(pyproject_path)

            self._auto_discover_components(source_paths)
        else:
            # Separate ChatBot instances from plain agents.
            # ChatBots wrap agents and register as agent components, but
            # we need to track them separately for webhook dispatch.
            raw_agents = list(agents or [])
            resolved_agents = []
            for a in raw_agents:
                from ..chat import ChatBot

                if isinstance(a, ChatBot):
                    self._chatbots[a.name] = a
                    resolved_agents.append(a.agent)
                    logger.debug(f"Registered ChatBot for agent '{a.name}'")
                else:
                    resolved_agents.append(a)

            self._explicit_components = {
                "functions": list(functions or []),
                "workflows": list(workflows or []),
                "entities": list(entities or []),
                "agents": resolved_agents,
                "tools": list(tools or []),
                "scorers": list(scorers or []),
            }
            self._listed_kinds = {
                kind
                for kind, given in (("functions", functions), ("workflows", workflows))
                if given is not None
            }

            total_explicit = sum(len(v) for v in self._explicit_components.values())
            logger.debug(
                f"Worker initialized: {service_name} v{service_version} (runtime: {runtime}), "
                f"{total_explicit} components registered"
            )

    def register_components(
        self,
        functions: list | None = None,
        workflows: list | None = None,
        entities: list | None = None,
        agents: list | None = None,
        tools: list | None = None,
        scorers: list | None = None,
    ) -> None:
        """Register additional components after Worker initialization.

        This method allows incremental registration of components after the Worker
        has been created. Useful for conditional or dynamic component registration.

        Args:
            functions: List of functions decorated with @function
            workflows: List of workflows decorated with @workflow
            entities: List of entity classes
            agents: List of agent instances
            tools: List of tool instances
            scorers: List of scorers decorated with @scorer
        """
        if functions:
            self._explicit_components["functions"].extend(functions)
            self._listed_kinds.add("functions")
            logger.debug(f"Registered {len(functions)} functions")

        if workflows:
            self._explicit_components["workflows"].extend(workflows)
            self._listed_kinds.add("workflows")
            logger.debug(f"Registered {len(workflows)} workflows")

        if entities:
            self._explicit_components["entities"].extend(entities)
            logger.debug(f"Registered {len(entities)} entities")

        if agents:
            self._explicit_components["agents"].extend(agents)
            logger.debug(f"Registered {len(agents)} agents")

        if tools:
            self._explicit_components["tools"].extend(tools)
            logger.debug(f"Registered {len(tools)} tools")

        if scorers:
            self._explicit_components["scorers"].extend(scorers)
            logger.debug(f"Registered {len(scorers)} scorers")

        total = sum(len(v) for v in self._explicit_components.values())
        logger.info(f"Total components now registered: {total}")

    def _discover_source_paths(self, pyproject_path: str | None = None) -> list[str]:
        """Source directories to scan for components (see ``agnt5.worker._discovery``)."""
        return discover_source_paths(pyproject_path)

    def _auto_discover_components(self, source_paths: list[str]) -> None:
        """Import every module under the source paths so their components register.

        Raises:
            AutoDiscoveryError: if any module fails to import. A worker that
                served only the components it could import would report Ready
                with the rest silently missing (AGNT5-1194).
        """
        failures = import_candidates(discovery_candidates(source_paths))
        for failure in failures:
            logger.error(f"Failed to import {failure.module_name} from {failure.path}: {failure.error}")
            _sentry.capture_exception(
                failure.error,
                context={
                    "service_name": self.service_name,
                    "module_name": failure.module_name,
                    "source_path": str(failure.path),
                    "import_root": str(failure.import_root),
                    "error_location": "_auto_discover_components",
                },
                tags={
                    "sdk_error": "true",
                    "error_type": "auto_registration_failure",
                },
                level="error",
            )
        if failures:
            raise AutoDiscoveryError(failures)

        # Collect components from registries
        from ..agent import AgentRegistry
        from ..tool import ToolRegistry
        from ..workflow import WorkflowRegistry

        functions = [cfg.handler for cfg in FunctionRegistry.all().values()]
        workflows = [cfg.handler for cfg in WorkflowRegistry.all().values()]
        entities: list = []  # Entity API removed in 0.4.0
        agents = list(AgentRegistry.all().values())
        tools = list(ToolRegistry.all().values())
        scorers = [cfg.handler for cfg in ScorerRegistry.all().values()]

        self._explicit_components = {
            "functions": functions,
            "workflows": workflows,
            "entities": entities,
            "agents": agents,
            "tools": tools,
            "scorers": scorers,
        }

        logger.info(
            f"Auto-discovered components: {len(functions)} functions, {len(entities)} entities, "
            f"{len(workflows)} workflows, {len(agents)} agents, {len(tools)} tools, {len(scorers)} scorers"
        )

    def _serialize_schema(self, schema: Any) -> str | None:
        """Serialize a schema to JSON string, returning None if empty."""
        return serialize_to_str(schema) if schema else None

    def _create_component_info(
        self,
        name: str,
        component_type: str,
        metadata: dict | None = None,
        config: dict | None = None,
        input_schema: Any = None,
        output_schema: Any = None,
        definition: Any = None,
        triggers: list | None = None,
    ) -> Any:
        """Create a PyComponentInfo with serialized schemas."""
        py_triggers = [
            self._PyTriggerSpec(
                trigger_id=getattr(trigger, "trigger_id", ""),
                trigger_type=getattr(trigger, "trigger_type", ""),
                event_name=getattr(trigger, "event_name", ""),
                filter_expression=getattr(trigger, "filter_expression", ""),
                input_mapping=getattr(trigger, "input_mapping", ""),
                batch_window_ms=getattr(trigger, "batch_window_ms", 0),
                delay_expression=getattr(trigger, "delay_expression", ""),
                key_field=getattr(trigger, "key_field", ""),
                mapping_provider=getattr(trigger, "mapping_provider", ""),
                thread_field=getattr(trigger, "thread_field", ""),
            )
            for trigger in (triggers or [])
        ]
        return self._PyComponentInfo(
            name=name,
            component_type=component_type,
            metadata=metadata or {},
            config=config or {},
            input_schema=self._serialize_schema(input_schema),
            output_schema=self._serialize_schema(output_schema),
            definition=self._serialize_schema(definition),
            triggers=py_triggers,
        )

    def _served(self, kind: str, registry: Any) -> dict[str, Any]:
        """The functions or workflows this worker registers and runs, by name.

        ``@function`` and ``@workflow`` register every component a module
        defines as soon as it is imported. When ``functions=`` or ``workflows=``
        names the ones to serve, only those count: a workflow left out of the
        list used to register anyway, cron schedule included, and kept running
        after a deploy dropped it (AGNT5-1401). Without a list, every registered
        one is served, as the serverless entrypoint does. A listed component is
        matched by identity, not function name, so ``name="custom"`` works.
        """
        registered = registry.all()
        if kind not in self._listed_kinds:
            return registered
        listed = self._explicit_components[kind]
        return {
            name: config
            for name, config in registered.items()
            if any(
                handler is config.handler or getattr(handler, "_agnt5_config", None) is config
                for handler in listed
            )
        }

    def _served_functions(self) -> dict[str, Any]:
        return self._served("functions", FunctionRegistry)

    def _served_workflows(self) -> dict[str, Any]:
        from ..workflow import WorkflowRegistry

        return self._served("workflows", WorkflowRegistry)

    def _served_agents(self) -> dict[str, Any]:
        """Serve listed agents; nested calls still execute through their object references."""
        return {agent.name: agent for agent in self._explicit_components["agents"]}

    def _served_tools(self) -> dict[str, Any]:
        """Serve listed tools, preserving the omitted-list default of no direct tools."""
        return {tool.name: tool for tool in self._explicit_components["tools"]}

    def _log_unserved(self, kind: str, registry: Any, served: dict[str, Any]) -> None:
        unserved = sorted(registry.all().keys() - served.keys())
        if unserved:
            logger.info(f"Not serving {kind} left out of Worker({kind}=...): {', '.join(unserved)}")

    def _discover_components(self) -> list:
        """Discover explicit components (functions, entities, workflows, agents, tools).

        Returns:
            List of PyComponentInfo instances for all components
        """
        components = []

        # Process functions
        served_functions = self._served_functions()
        self._log_unserved("functions", FunctionRegistry, served_functions)
        for config in served_functions.values():

            config_dict = {}
            if config.retries:
                config_dict.update(
                    {
                        "max_attempts": str(config.retries.max_attempts),
                        "initial_interval_ms": str(config.retries.initial_interval_ms),
                        "max_interval_ms": str(config.retries.max_interval_ms),
                    }
                )
            if config.backoff:
                config_dict.update(
                    {
                        "backoff_type": config.backoff.type.value,
                        "backoff_multiplier": str(config.backoff.multiplier),
                    }
                )

            components.append(
                self._create_component_info(
                    name=config.name,
                    component_type="function",
                    metadata=config.metadata,
                    config=config_dict,
                    input_schema=config.input_schema,
                    output_schema=config.output_schema,
                )
            )

        if PROMPT_EXECUTOR_COMPONENT_NAME not in served_functions:
            components.append(
                self._create_component_info(
                    name=PROMPT_EXECUTOR_COMPONENT_NAME,
                    component_type="function",
                    metadata=PROMPT_EXECUTOR_METADATA,
                    config={},
                    input_schema=PROMPT_EXECUTOR_INPUT_SCHEMA,
                    output_schema=PROMPT_EXECUTOR_OUTPUT_SCHEMA,
                )
            )

        # Entity API removed in 0.4.0 - entities list is always empty

        from ..workflow import WorkflowRegistry

        # Process workflows
        served_workflows = self._served_workflows()
        self._log_unserved("workflows", WorkflowRegistry, served_workflows)
        for config in served_workflows.values():

            components.append(
                self._create_component_info(
                    name=config.name,
                    component_type="workflow",
                    metadata=config.metadata,
                    config={},
                    input_schema=config.input_schema,
                    output_schema=config.output_schema,
                    triggers=config.triggers,
                )
            )

        # Process agents
        from ..agent.core import _approval_expiry_config

        check_deployment_accounts(self._served_agents().values())
        note_registered(self._served_agents().values())
        for agent in self._served_agents().values():
            # Build agent definition with tool schemas
            tool_schemas = []
            for tool_name, tool in agent.tools.items():
                tool_schemas.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.input_schema,
                        # The runtime reads each tool's care from the agent's
                        # registration, never from the call, so a keyed agent's
                        # confirmation tool waits for approval before it runs.
                        "requires_confirmation": bool(getattr(tool, "confirmation", False)),
                    }
                )

            definition = {
                "instructions": agent.instructions,
                "model": agent.model,
                "max_iterations": agent.max_iterations,
                "tools": tool_schemas,
                "handoffs": [h.agent.name for h in agent.handoffs] if agent.handoffs else [],
            }

            components.append(
                self._create_component_info(
                    name=agent.name,
                    component_type="agent",
                    # The platform reads `per` (and a resource's `key_name`)
                    # to send calls to the agent into its instances' inboxes.
                    metadata=_instance_metadata(agent),
                    config={
                        "model": agent.model,
                        "max_iterations": str(agent.max_iterations),
                        # The runtime computes the agent's default run cost
                        # cap from the largest call it can make.
                        **_max_output_tokens_config(agent),
                        # The runtime fixes each approval request's expiry
                        # from this when the request is made.
                        **_approval_expiry_config(agent),
                    },
                    definition=definition,
                    # Registered as a workflow's are, so the runtime matches
                    # the agent's webhooks and events.
                    triggers=getattr(agent, "triggers", None),
                )
            )

        # Process tools
        for tool in self._served_tools().values():
            components.append(
                self._create_component_info(
                    name=tool.name,
                    component_type="tool",
                    metadata={},
                    config={
                        "confirmation": str(tool.confirmation),
                    },
                    input_schema=tool.input_schema,
                    output_schema=tool.output_schema,
                )
            )

        registered_scorer_names: set[str] = set()

        # Process explicit/custom scorers
        for scorer_handler in self._explicit_components.get("scorers", []):
            scorer_name = getattr(scorer_handler, "_scorer_name", scorer_handler.__name__)
            config = ScorerRegistry.get(scorer_name)
            if not config:
                logger.warning(f"Scorer '{scorer_name}' not found in ScorerRegistry")
                continue

            components.append(
                self._create_component_info(
                    name=config.name,
                    component_type="scorer",
                    metadata={
                        "scope": config.scope,
                        "description": config.description,
                    },
                    config={},
                    input_schema=None,  # Scorers use standardized ScorerRequest
                    output_schema=None,  # Scorers use standardized ScorerResult
                )
            )
            registered_scorer_names.add(config.name)

        # AGNT5-owned deterministic built-ins are routable worker capabilities,
        # but native SDK-core intercepts them before Python component dispatch.
        for scorer_name in BUILTIN_DETERMINISTIC_SCORER_NAMES:
            if scorer_name in registered_scorer_names:
                continue
            components.append(
                self._create_component_info(
                    name=scorer_name,
                    component_type="scorer",
                    metadata={"source": _BUILTIN_COMPONENT_SOURCE},
                    config={},
                    input_schema=None,
                    output_schema=None,
                )
            )
            registered_scorer_names.add(scorer_name)

        # AGNT5-owned judge built-ins fall through to their Python handlers.
        for scorer_name, config in all_builtin_judge_scorers().items():
            if scorer_name in registered_scorer_names:
                continue
            components.append(
                self._create_component_info(
                    name=config.name,
                    component_type="scorer",
                    metadata={
                        "scope": config.scope,
                        "description": config.description,
                        "source": _BUILTIN_COMPONENT_SOURCE,
                    },
                    config={},
                    input_schema=None,
                    output_schema=None,
                )
            )
            registered_scorer_names.add(config.name)

        # MCP servers defined in code (AGNT5-1569): each registers as an "mcp"
        # component whose definition names the tools above. The platform
        # validates it and publishes the server whole or not at all.
        from ..mcp.publish import MCPServerRegistry, check_views_budget, valid_server_name

        published_servers = [s for s in MCPServerRegistry.all().values() if s.published]
        # Their views ride in this registration; past the budget it would be
        # refused whole, so say why here instead.
        check_views_budget(published_servers)
        for server in published_servers:
            if not valid_server_name(server.info.id):
                logger.error(
                    f"MCP server {server.info.id!r} will be refused: its name is part of its URL, "
                    "so use lowercase letters, digits, '-' and '_' (up to 63 characters)"
                )
            components.append(
                self._create_component_info(
                    name=server.info.id,
                    component_type="mcp",
                    metadata={},
                    config={},
                    definition=server.definition(),
                )
            )

        return components

    def _create_message_handler(self) -> Any:
        """Create the message handler that will be called by Rust worker.

        Handles function, entity, and workflow components.
        """

        def resolve_coro(request: Any) -> Any:
            """Resolve the handler coroutine for a request (no task tracking)."""
            component_name = request.component_name
            component_type = request.component_type
            input_data = request.input_data

            logger.debug(
                f"Handling {component_type} request: {component_name}, "
                f"input size: {len(input_data)} bytes"
            )

            # Functions
            if component_type == "function":
                function_config = self._served_functions().get(component_name)
                if function_config:
                    return self._execute_function(function_config, input_data, request)
                if is_prompt_executor_component(component_name):
                    return self._execute_function(
                        prompt_executor_config(component_name),
                        input_data,
                        request,
                    )

            # Entities - removed in 0.4.0
            elif component_type == "entity":
                error_msg = (
                    f"Entity API was removed in 0.4.0. Entity '{component_name}' not supported."
                )
                logger.error(error_msg)

            # Workflows
            elif component_type == "workflow":
                workflow_config = self._served_workflows().get(component_name)
                if workflow_config:
                    return self._execute_workflow(workflow_config, input_data, request)

            # Tools
            elif component_type == "tool":
                tool = self._served_tools().get(component_name)
                if tool:
                    return self._execute_tool(tool, input_data, request)

            # Agents
            elif component_type == "agent":
                # Inbound chat-provider event (ADR-009): route to the ChatBot
                # when the target is one AND the input is the unified inbound
                # event envelope. A chatbot's agent also serves direct calls,
                # so we discriminate by envelope shape, not by identity alone.
                chatbot = self._chatbots.get(component_name) if self._chatbots else None
                if chatbot is not None and self._is_inbound_event(input_data):
                    return self._execute_chat_webhook(chatbot, input_data, request)

                agent = self._served_agents().get(component_name)
                if agent:
                    return self._execute_agent(agent, input_data, request)

            # Scorers
            elif component_type == "scorer":
                scorer_config = get_builtin_judge_scorer_config(
                    component_name
                ) or ScorerRegistry.get(component_name)
                if scorer_config:
                    return self._execute_scorer(scorer_config, input_data, request)

            # Not found or unsupported
            error_msg = f"Component '{component_name}' of type '{component_type}' not found"
            logger.error(error_msg)

            async def error_response():
                return self._create_error_response(request, error_msg)

            return error_response()

        def handle_message(request: Any) -> Any:
            """Handle incoming execution requests - returns coroutine for Rust to await.

            Wraps the resolved handler coroutine so the running asyncio.Task
            registers itself by run_id, enabling cooperative cancellation
            (a CancelExecution → task.cancel() → CancelledError in the handler).

            resolve_coro runs synchronously here and logs while it dispatches,
            so it gets the run scope too -- otherwise those lines reach the
            control plane unattributed (AGNT5-1070).
            """
            with run_scope(_run_id_of(request.invocation_id)):
                coro = resolve_coro(request)
            return self._track_invocation(request.invocation_id, coro, request)

        return handle_message

    def _track_invocation(self, invocation_id: str, coro: Any, request: Any = None) -> Any:
        """Wrap a handler coroutine so its task self-registers by run_id."""
        run_id = _run_id_of(invocation_id)
        lease_id = (getattr(request, "metadata", None) or {}).get("lease_id") or ""

        async def _tracked():
            # ctx.progress reports of this dispatch share one reporter, which
            # closes when it ends; a retry of the run gets a new one.
            execution, execution_token = begin_progress_execution()
            attempts = self._inflight.setdefault(run_id, [])
            for earlier in attempts:
                # The runtime hands a run out under a new lease only once the
                # old one is lost, so an attempt still here under another lease
                # is over. Dispatches under one lease are parts of one attempt.
                if lease_id and earlier.lease_id and earlier.lease_id != lease_id:
                    earlier.execution.replaced = True
                    discard_progress_execution(earlier.execution)
                    earlier.cancel()
            attempt = _Attempt(asyncio.current_task(), lease_id, execution)
            attempts.append(attempt)
            try:
                # Binds run_id for every log record emitted while the handler
                # runs, so SDK-internal lines are attributable to the run and
                # not only the ones that happen to print the id (AGNT5-1070).
                with run_scope(run_id):
                    result = await coro
                    if execution.replaced:
                        return _replaced_response(request)
                    # A pull run's terminal rides in the response: write the
                    # run's last ctx.progress report, and keep its reads of
                    # durable state, before handing it back.
                    await finish_progress_execution(execution)
                    await keep_pending_reads(invocation_id)
                    return result
            except BaseException as error:
                discard_progress_execution(execution)
                if execution.replaced and isinstance(error, (Exception, asyncio.CancelledError)):
                    # However it ended, that is no failure of the run.
                    return _replaced_response(request)
                raise
            finally:
                forget_instance_state(invocation_id)
                end_progress_execution_scope(execution_token)
                # Only its own entry: a newer attempt may still be running.
                attempts.remove(attempt)
                if not attempts:
                    self._inflight.pop(run_id, None)

        return _tracked()

    def _on_cancel(self, run_id: str) -> None:
        """Cancel the in-flight attempts of run_id (called from Rust).

        Invoked on a non-loop thread holding the GIL, so schedule the actual
        cancel onto the event loop thread where the task lives.
        """
        loop = self._loop
        if loop is None:
            return

        def _do_cancel() -> None:
            for attempt in self._inflight.get(run_id, ()):
                attempt.cancel()

        try:
            loop.call_soon_threadsafe(_do_cancel)
        except RuntimeError:
            # Loop already closed — nothing to cancel.
            pass

    def _is_inbound_event(self, input_data: bytes) -> bool:
        """True if input_data is the unified inbound-event envelope (ADR-009).

        Identified by shape — a `source` plus a string `body` — not a magic
        flag, and distinct from a normal agent input. Lets a chatbot's agent
        still serve direct (non-event) invocations.
        """
        import json

        try:
            data = json.loads(input_data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return False
        return isinstance(data, dict) and "source" in data and "body" in data

    def _execute_chat_webhook(self, chatbot: Any, input_data: bytes, request: Any) -> Any:
        """Execute an inbound chat-provider event via the ChatBot wrapper.

        The gateway delivers the unified envelope (ADR-009 D4):
        { "source": "slack", "event_type": "...", "headers": {...},
          "body": "...", "integration_id": "..." }
        The gateway has already verified the signature (D5), so the SDK does
        not re-verify. The envelope carries no bot token, since run input is
        stored with the run's history: a hosted worker fetches it by
        ``integration_id`` with its workload identity, and otherwise the
        token configured on the ChatBot is used. An older gateway's
        ``bot_token`` is still honored.
        """
        import json

        from ..chat.credentials import default_source

        async def _run():
            from .._core import PyExecuteComponentResponse

            try:
                envelope = json.loads(input_data)
                source = envelope["source"]
                headers = envelope.get("headers", {})
                body = envelope.get("body", "").encode("utf-8")
                bot_token = envelope.get("bot_token") or await default_source().get(
                    envelope.get("integration_id") or ""
                )

                logger.info(f"Inbound chat event: source={source}, bot={chatbot.name}")

                result = await chatbot.handle_webhook(source, headers, body, bot_token)

                # If the handler returns a challenge response, send it back
                output = json.dumps(result) if result else "{}"
                return PyExecuteComponentResponse(
                    invocation_id=request.invocation_id,
                    success=True,
                    output_data=output.encode("utf-8"),
                    state_update=None,
                    error_message=None,
                    metadata={},
                    event_type="run.completed",
                    content_index=0,
                    sequence=0,
                    attempt=getattr(request, "attempt", 0),
                )
            except Exception as e:
                logger.error(f"Chat event execution failed: {e}", exc_info=True)
                return PyExecuteComponentResponse(
                    invocation_id=request.invocation_id,
                    success=False,
                    output_data=b"",
                    state_update=None,
                    error_message=str(e),
                    metadata={"error_code": _failure_code(e)},
                    event_type="run.failed",
                    content_index=0,
                    sequence=0,
                    attempt=getattr(request, "attempt", 0),
                )

        return _run()

    def _print_startup_banner(self, components: list) -> None:
        """Print startup banner with component tree and dashboard link."""
        import os

        visible_components = [comp for comp in components if not _is_system_component(comp)]

        # Group components by type
        by_type: dict[str, list[str]] = {}
        for comp in visible_components:
            comp_type = comp.component_type
            if comp_type not in by_type:
                by_type[comp_type] = []
            by_type[comp_type].append(comp.name)

        # Service header
        print(f"\n  {self.service_name} v{self.service_version}")
        print("  " + "─" * 40)

        # Component tree
        type_order = ["workflow", "function", "agent", "tool", "scorer"]
        type_icons = {
            "workflow": "◆",
            "function": "ƒ",
            "agent": "●",
            "tool": "◇",
            "scorer": "★",
        }

        for comp_type in type_order:
            if comp_type in by_type:
                icon = type_icons.get(comp_type, "•")
                names = by_type[comp_type]
                print(f"  {icon} {comp_type}s ({len(names)})")
                for i, name in enumerate(sorted(names)):
                    is_last = i == len(names) - 1
                    prefix = "└──" if is_last else "├──"
                    print(f"    {prefix} {name}")

        # Dashboard link. `agnt5 dev` injects this only when it can resolve a
        # project-specific Studio URL.
        dashboard_url = os.getenv("AGNT5_DASHBOARD_URL", "").strip()
        print("  " + "─" * 40)
        if dashboard_url:
            print(f"  Dashboard: {dashboard_url}")
        print()

    def _activation_client_for_metadata(
        self, metadata: dict[str, str] | None
    ) -> Any | None:
        if (metadata or {}).get("durable_activation_v1") != "true":
            return None
        if self._activation_client is None:
            from ..exceptions import ActivationError, ActivationErrorCode

            raise ActivationError(
                ActivationErrorCode.DURABILITY_UNAVAILABLE,
                "runtime negotiated durable_activation_v1 but the native activation client is unavailable",
            )
        return self._activation_client


    def _install_span_payload_capture(self) -> None:
        """Give the native layer the span payload policy, if it can record anything.

        The environment that configures capture is read here, as the worker
        starts, so a setting made after `Worker()` but before `run()` counts.
        A worker that captures nothing installs no policy, so its runs never
        call into Python for span payloads.
        """
        if self._span_payload_policy.enabled():
            self._rust_worker.set_span_payload_capture(self._span_payload_policy.capture)
    async def run(self) -> None:
        """Run the worker (register and start message loop).

        This method will:
        1. Discover all registered @function and @workflow handlers
        2. Register with the coordinator
        3. Create a shared Python event loop for all function executions
        4. Enter the message processing loop
        5. Block until shutdown

        This is the main entry point for your worker service.
        """
        try:
            # Register Python handlers for built-in scorers (e.g. llm_judge)
            # that fall through the Rust fast path
            register_builtin_scorer_handlers()

            components = self._discover_components()
            self._print_startup_banner(components)
            self._rust_worker.set_components(components)

            if self.metadata:
                self._rust_worker.set_service_metadata(self.metadata)

            # Configure entity state manager
            if (
                hasattr(self._entity_state_adapter, "_rust_core")
                and self._entity_state_adapter._rust_core
            ):
                self._rust_worker.set_entity_state_manager(self._entity_state_adapter._rust_core)

            loop = asyncio.get_running_loop()
            self._loop = loop
            self._rust_worker.set_event_loop(loop)
            handler = self._create_message_handler()
            self._rust_worker.set_message_handler(handler)
            # Cooperative cancellation: Rust calls this with a run_id when a
            # CancelExecution arrives, and we cancel the matching asyncio.Task.
            self._rust_worker.set_cancel_handler(self._on_cancel)
            self._install_span_payload_capture()
            self._rust_worker.initialize()

            # sdk-core grows the worker's slots past its base only while the
            # event loop keeps up, so tell it how late the loop runs.
            from ._lag import report_event_loop_lag

            lag_probe = loop.create_task(report_event_loop_lag(self._rust_worker.report_runtime_lag))
            try:
                await self._rust_worker.run()
            finally:
                lag_probe.cancel()

        except asyncio.CancelledError:
            pass

        except Exception as e:
            logger.error(
                f"Worker failed to start or encountered critical error: {e}",
                exc_info=True,
            )
            _sentry.capture_exception(
                e,
                context={
                    "service_name": self.service_name,
                    "service_version": self.service_version,
                    "error_location": "Worker.run",
                    "error_phase": "worker_lifecycle",
                },
                tags={
                    "sdk_error": "true",
                    "error_type": "worker_failure",
                    "severity": "critical",
                },
                level="error",
            )
            raise

        finally:
            logger.info("Flushing Sentry events before shutdown...")
            _sentry.flush(timeout=5.0)
            logger.info("Worker shutdown complete")
