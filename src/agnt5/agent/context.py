"""Agent execution context with conversation state management."""

import copy
import logging
import time
import warnings
import weakref
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from .._capture import span_payload_policy
from .._ids import generate_cid
from .._telemetry import ContextLogger
from ..context import Context
from ..exceptions import StateLoadError
from ..lm import Message

if TYPE_CHECKING:
    from .crons import _RunCrons
    from .outbox import SentMessage
    from .timers import _RunTimers

logger = logging.getLogger(__name__)



class AgentContext(Context):
    """
    Context for agent execution with conversation state management.

    Extends base Context with:
    - State management via EntityStateManager
    - Conversation history persistence
    - Context inheritance (child agents share parent's state)

    Three initialization modes:
    1. Standalone: Creates own state manager (playground testing)
    2. Inherit WorkflowContext: Shares parent's state manager
    3. Inherit parent AgentContext: Shares parent's state manager

    Example:
        ```python
        # Standalone agent with conversation history
        ctx = AgentContext(run_id="session-1", agent_name="tutor")
        result = await agent.run("Hello", context=ctx)
        result = await agent.run("Continue", context=ctx)  # Remembers previous message

        # Agent in workflow - shares workflow state
        @workflow
        async def research_workflow(ctx: WorkflowContext):
            agent_result = await research_agent.run("Find AI trends", context=ctx)
            # Agent has access to workflow state via inherited context
        ```
    """

    # Whether an agent is running on this context.
    _agent_running = False
    # What a child agent started beside others reads as its history.
    _starting_history: Optional[List[Message]] = None
    # The context this one was copied from, which makes the state and memory
    # that both use.
    _copied_from: Optional["AgentContext"] = None

    def __init__(
        self,
        run_id: str,
        agent_name: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        state_manager: Optional[Any] = None,
        parent_context: Optional[Context] = None,
        attempt: int = 0,
        runtime_context: Optional[Any] = None,
        is_streaming: bool = False,
        worker: Optional[Any] = None,
        correlation_id: Optional[str] = None,
        parent_correlation_id: Optional[str] = None,
        trace_metadata: Optional[dict[str, str]] = None,
    ):
        """
        Initialize agent context.

        Args:
            run_id: Unique execution identifier
            agent_name: Name of the agent
            session_id: Session identifier for conversation history (default: run_id)
            user_id: User identifier for user-scoped state (optional)
            state_manager: Optional state manager (for context inheritance)
            parent_context: Parent context to inherit state from
            attempt: Retry attempt number
            runtime_context: RuntimeContext for trace correlation
            is_streaming: Whether this is a streaming request (for real-time SSE log delivery)
            worker: PyWorker instance for event queueing
            correlation_id: Unique identifier for this agent execution (auto-generated if not provided)
            parent_correlation_id: Parent's correlation ID for event hierarchy
        """
        # Inherit is_streaming and worker from parent context if not explicitly provided
        if parent_context and not is_streaming:
            is_streaming = getattr(parent_context, '_is_streaming', False)
        if parent_context and not worker:
            worker = getattr(parent_context, '_worker', None)

        # Generate correlation IDs for agent execution if not provided
        if not correlation_id:
            correlation_id = generate_cid()
        if not parent_correlation_id:
            parent_correlation_id = getattr(parent_context, '_correlation_id', '') if parent_context else ''

        memo_namespace = None
        if parent_context and hasattr(parent_context, "allocate_memo_child_scope"):
            memo_namespace = parent_context.allocate_memo_child_scope("agent", agent_name)

        # Initialize parent Context with memoization enabled by default for agents
        # This ensures LLM and tool calls are automatically journaled for replay
        super().__init__(
            run_id=run_id,
            correlation_id=correlation_id,
            parent_correlation_id=parent_correlation_id,
            attempt=attempt,
            runtime_context=runtime_context,
            is_streaming=is_streaming,
            session_id=session_id,
            enable_memoization=True,  # Agents get memoization by default
            worker=worker,
            trace_metadata=trace_metadata,
            memo_namespace=memo_namespace,
        )
        if parent_context is not None:
            self._span_payload_policy = span_payload_policy(parent_context)
        self._activation_client = getattr(parent_context, "_activation_client", None)
        if isinstance(parent_context, Context) and parent_context.run_id == run_id:
            # Sibling agents share the owning invocation's allocation state.
            self._activation_sequences = parent_context._activation_sequences


        self._agent_name = agent_name
        self._session_id = session_id or run_id
        self._user_id = user_id  # Optional user identifier for user-scoped state
        self.parent_context = parent_context  # Store for context chain traversal

        # Determine state adapter based on parent context
        from .._state_adapter import StateAdapter as EntityStateAdapter
        from .._state_adapter import _get_state_adapter

        if state_manager:
            # Explicit state adapter provided (parameter name kept for backward compat)
            self._state_adapter = state_manager
        elif parent_context:
            # Try to inherit state adapter from parent
            try:
                # Check if parent is WorkflowContext or AgentContext
                if hasattr(parent_context, '_workflow_entity'):
                    # WorkflowContext - get state adapter from worker context
                    self._state_adapter = _get_state_adapter()
                elif hasattr(parent_context, '_state_adapter'):
                    # Parent AgentContext - share state adapter
                    self._state_adapter = parent_context._state_adapter
                elif hasattr(parent_context, '_state_manager'):
                    # Backward compatibility: parent has old _state_manager
                    self._state_adapter = parent_context._state_manager
                else:
                    # FunctionContext or base Context - create new state adapter
                    self._state_adapter = EntityStateAdapter()
            except RuntimeError:
                # _get_state_adapter() failed (not in worker context) - create standalone
                self._state_adapter = EntityStateAdapter()
        else:
            # Try to get from worker context first
            try:
                self._state_adapter = _get_state_adapter()
            except RuntimeError:
                # Standalone - create new state adapter
                self._state_adapter = EntityStateAdapter()

        # Conversation key for state storage (used for in-memory state)
        self._conversation_key = f"agent:{agent_name}:{self._session_id}:messages"
        # Entity key for database persistence (without :messages suffix to match API expectations)
        self._entity_key = f"agent:{agent_name}:{self._session_id}"

        # Determine storage mode: "workflow" if parent is WorkflowContext, else "standalone"
        self._storage_mode = "standalone"  # Default mode
        self._workflow_entity = None

        if parent_context and hasattr(parent_context, '_workflow_entity'):
            # Agent is running within a workflow - store conversation in workflow state
            self._storage_mode = "workflow"
            self._workflow_entity = parent_context._workflow_entity
            logger.debug(
                f"Agent '{agent_name}' using workflow storage mode "
                f"(workflow entity: {self._workflow_entity.key})"
            )

    def _for_nested_agent(self) -> "AgentContext":
        """This context for an agent that runs inside the agent using it.

        A running agent marks its place in the run, its sandbox and its
        conversation on its context. Several nested agents can run at once,
        so each marks its own copy. The counts that name records stay shared,
        and so do state and memory: each keeps the version it last saved, so
        with one per copy the writes of all but one would be refused.
        """

        self.__dict__.setdefault("_eval_tool_fault_counts", {})
        nested = copy.copy(self)
        nested._copied_from = self._copied_from or self
        nested._agent_running = False
        nested._starting_history = None
        nested._agent_data = dict(getattr(self, "_agent_data", {}))
        # Log lines name the correlation of the context they are bound to.
        nested._logger = ContextLogger(
            self._logger.logger,
            {**self._logger.extra, "_agnt5_context_ref": weakref.ref(nested)},
        )
        return nested

    @property
    def timers(self) -> "_RunTimers":
        """Timers on this run's own agent instance (preview).

        Available in any run of an agent declared with ``per=...``::

            timer = await ctx.timers.set(timedelta(hours=4), "Check the CI run", key="ci")
        """
        from .timers import _RunTimers

        timers = self.__dict__.get("_timers")
        if timers is None:
            timers = self.__dict__["_timers"] = _RunTimers(self)
        return timers

    async def send(
        self,
        text: str,
        *,
        to: Optional[str] = None,
        key: Optional[str] = None,
    ) -> "SentMessage":
        """Send a message from this run's agent instance (preview).

        The message goes to ``to``, a user id in your identity space, or,
        without ``to``, to a ``user`` instance's own user. It joins this
        run's thread, and the project's webhook subscriptions that select
        ``message`` deliver it. ``key`` is an optional name the message
        history shows.

        Returns once the message is recorded, with its id and
        ``status="queued"``; it never waits for a delivery::

            message = await ctx.send("Your card was charged twice for this order.")

        Raises:
            SendRefusedError: the runtime refused the message, and recorded
                nothing; ``reason`` is the refusal's code, such as
                ``"waiting_limit"``.
            AgentInstancesUnavailableError: this run isn't an agent instance's
                run (``reason="not_an_instance"``), or the runtime doesn't
                offer sends (``reason="unsupported_runtime"``).
        """
        from .outbox import _RunOutbox

        outbox = self.__dict__.get("_outbox")
        if outbox is None:
            outbox = self.__dict__["_outbox"] = _RunOutbox(self)
        return await outbox.send(text, to=to, key=key)

    @property
    def crons(self) -> "_RunCrons":
        """Recurring crons on this run's own agent instance (preview).

        Available in any run of an agent declared with ``per=...``::

            await ctx.crons.set(
                "weekly-summary",
                cron="0 9 * * 1",
                timezone="Europe/Berlin",
                content="Summarize last week's reviews.",
            )
        """
        from .crons import _RunCrons

        crons = self.__dict__.get("_crons")
        if crons is None:
            crons = self.__dict__["_crons"] = _RunCrons(self)
        return crons

    @property
    def state(self):
        """
        Get run-scoped state manager for coordination and control flow.

        In a keyed agent's instance run, this is the instance's durable state:
        values kept across its runs, each change a new version. Pass
        ``ephemeral=True`` to ``set`` for a value that lasts only for the run.

        In every other run, run-scoped state is ephemeral and cleared when
        the run completes.
        Use this for coordination within a single workflow execution:
        - Phase tracking
        - Agent completion flags
        - Iteration counters
        - Temporary configuration

        Returns:
            StateManager for run-scoped key-value operations

        Example:
            # Run-scoped state (cleared after workflow completes)
            await ctx.state.set("phase", "research")
            phase = await ctx.state.get("phase")
            await ctx.state.set("agents_completed", ["researcher", "writer"])
        """
        from ..state import StateManager, is_durable_run

        owner = self._copied_from or self
        if is_durable_run(self._trace_metadata):
            # The runtime stamped this run durable: ctx.state is the
            # instance's state, and every context of the run shares one, so
            # its reads and changes are counted and kept together.
            root = owner
            while (
                isinstance(root.parent_context, AgentContext)
                and root.parent_context.run_id == self.run_id
            ):
                root = root.parent_context._copied_from or root.parent_context
            if not hasattr(root, '_run_state_manager'):
                root._run_state_manager = StateManager(
                    state_adapter=root._state_adapter,
                    scope="run",
                    scope_id=root._run_id,
                    _durable_context=root,
                )
            return root._run_state_manager

        if not hasattr(owner, '_run_state_manager'):
            owner._run_state_manager = StateManager(
                state_adapter=self._state_adapter,
                scope="run",
                scope_id=self._run_id,
            )
        return owner._run_state_manager

    @property
    def session(self):
        """
        Get session context with state property.

        Session-scoped state persists across multiple turns in a conversation.
        Use this for multi-turn conversation state:
        - Conversation context
        - User preferences (session-specific)
        - Ongoing task state

        Returns:
            SessionContext with state property

        Example:
            # Session-scoped state (multi-turn conversation)
            await ctx.session.state.set("context", {"topic": "travel"})
            context = await ctx.session.state.get("context")
        """
        from ..state import SessionContext

        owner = self._copied_from or self
        if not hasattr(owner, '_session_context'):
            owner._session_context = SessionContext(
                state_adapter=self._state_adapter,
                session_id=self._session_id,
            )
        return owner._session_context

    @property
    def user(self):
        """
        Get user context with state property.

        User-scoped state persists across all sessions for a specific user.
        Use this for long-term user preferences:
        - UI theme
        - Language preference
        - User settings

        Returns:
            UserContext with state property, or None if no user_id provided

        Example:
            # User-scoped state (long-term preferences)
            if ctx.user:
                await ctx.user.state.set("theme", "dark")
                theme = await ctx.user.state.get("theme", "light")
        """
        if not self._user_id:
            return None

        from ..state import UserContext

        owner = self._copied_from or self
        if not hasattr(owner, '_user_context'):
            owner._user_context = UserContext(
                state_adapter=self._state_adapter,
                user_id=self._user_id,
            )
        return owner._user_context

    @property
    def memory(self):
        """
        Get unified memory accessor.

        Provides:
        - KV memory: ctx.memory.get/set/delete (session-scoped by default)
        - Scoped KV: ctx.memory.user(), ctx.memory.run(), ctx.memory.global_()
        - Working memory: ctx.memory.working
        - Semantic memory: ctx.memory.semantic (if configured at worker level)

        Returns:
            MemoryAccessor instance

        Example:
            # KV memory (session-scoped by default)
            await ctx.memory.set("theme", "dark")
            theme = await ctx.memory.get("theme", "light")

            # User-scoped KV
            await ctx.memory.user().set("lang", "en")

            # Working memory
            wm = await ctx.memory.working.get()

            # Semantic (if configured)
            if ctx.memory.semantic:
                results = await ctx.memory.semantic.search("preferences")
        """
        from ..memory import MemoryAccessor

        owner = self._copied_from or self
        if not hasattr(owner, '_memory_accessor'):
            owner._memory_accessor = MemoryAccessor(
                state_adapter=self._state_adapter,
                session_id=self._session_id,
                user_id=self._user_id,
                run_id=self._run_id,
                semantic_provider=getattr(self, '_semantic_provider', None),
                tenant_id=(self._trace_metadata or {}).get("tenant_id"),
                deployment_id=(self._trace_metadata or {}).get("deployment_id"),
            )

        return owner._memory_accessor

    @property
    def conversation(self):
        """
        Get conversation memory for this session.

        Provides message history management:
        - ctx.conversation.add(role, content) — record a message
        - ctx.conversation.get_messages(limit) — load history
        - ctx.conversation.get_as_lm_messages(limit) — history as LM Messages
        - ctx.conversation.clear() — wipe history

        Returns:
            ConversationAccessor instance

        Example:
            await ctx.conversation.add("user", user_input)
            history = await ctx.conversation.get_as_lm_messages(limit=20)
        """
        from ..memory import ConversationAccessor

        owner = self._copied_from or self
        if not hasattr(owner, '_conversation_accessor'):
            owner._conversation_accessor = ConversationAccessor(
                state_adapter=self._state_adapter,
                session_id=self._session_id,
                component_name=self._agent_name,
            )

        return owner._conversation_accessor

    @property
    def session_id(self) -> str:
        """Get session identifier for this agent context."""
        return self._session_id

    async def _get_initial_conversation_history(self) -> List[Message]:
        """Freeze this agent invocation's initial history before changing the session."""
        if getattr(self, "_session_history_managed", False):
            return []
        if (self._trace_metadata or {}).get("durable_activation_v1") != "true":
            return await self._read_starting_history()

        from .._serialization import deserialize, serialize
        from ..activation import (
            ActivationKind,
            ActivationRecoveryPolicy,
            activation_request_from_context,
        )
        from ..exceptions import ActivationError, ActivationErrorCode
        from ..lm import MessageRole

        if self._activation_client is None:
            raise ActivationError(
                ActivationErrorCode.DURABILITY_UNAVAILABLE,
                "runtime negotiated durable_activation_v1 but no activation client is available",
            )

        # The selector is immutable; the live history belongs in the receipt's
        # output. This separate allocation family leaves model/tool keys intact.
        selector = {
            "schema_version": 1,
            "agent_name": self._agent_name,
            "session_id": self._session_id,
            "storage_mode": self._storage_mode,
        }
        request = activation_request_from_context(
            self,
            kind=ActivationKind.STEP,
            stable_key=self.allocate_activation_key("agent_history", self._agent_name),
            input_value=selector,
            recovery_policy=ActivationRecoveryPolicy.IDEMPOTENT_RETRY,
            display_name=f"{self._agent_name}: initial conversation history",
            input_data=selector,
        )

        def decode_history(output: bytes) -> List[Message]:
            return [
                Message(
                    role=MessageRole(message["role"]),
                    content=message["content"],
                    tool_calls=message.get("tool_calls"),
                    tool_call_id=message.get("tool_call_id"),
                )
                for message in deserialize(output)
            ]

        started = time.monotonic()
        # Do not make the snapshot the active parent: subsequent model/tool
        # activations must retain their existing logical identities. Awaiting the
        # receipt prevents session writes or model calls after an unknown outcome.
        messages, _receipt = await self._activation_client.run(
            request,
            self._read_starting_history,
            encode_output=serialize,
            decode_output=decode_history,
            latency_ms=lambda: int((time.monotonic() - started) * 1000),
            failure_error_code="AGENT_HISTORY_READ_FAILED",
            failure_retryable=True,
            # A read changes nothing, but the native bridge accepts only
            # UNKNOWN and refuses the failure otherwise, hiding the read's own
            # error. The retry policy decides the next attempt either way.
            failure_external_outcome_certainty="UNKNOWN",
        )
        return messages

    async def _read_starting_history(self) -> List[Message]:
        if self._starting_history is not None:
            return list(self._starting_history)
        return await self.get_conversation_history()

    async def get_conversation_history(self) -> List[Message]:
        """
        Retrieve conversation history.

        In a workflow it comes from the workflow's state; otherwise from the
        AgentSession entity.

        Returns:
            List of Message objects from conversation history

        Raises:
            StateLoadError: If the history could not be read.
        """
        if getattr(self, "_session_history_managed", False):
            return []
        if self._storage_mode == "workflow":
            return await self._load_from_workflow_state()
        return await self._load_from_entity_storage()

    async def _load_from_workflow_state(self) -> List[Message]:
        """Load conversation history from workflow entity state."""
        key = f"agent.{self._agent_name}"
        agent_data = self._workflow_entity.state.get(key, {})
        messages_data = agent_data.get("messages", [])

        # Convert dict representations back to Message objects
        return self._convert_dicts_to_messages(messages_data)

    async def _load_from_entity_storage(self) -> List[Message]:
        """Load conversation history from AgentSession entity (standalone mode)."""
        entity_type = "AgentSession"
        entity_key = self._entity_key

        # Load session data via adapter (Rust handles cache + platform load)
        # Use session scope with session_id for proper entity isolation
        session_data = await self._state_adapter.load_state(
            entity_type,
            entity_key,
            scope="session",
            scope_id=self._session_id,
        )

        # Extract messages from session object
        if isinstance(session_data, dict) and "messages" in session_data:
            # New format with session metadata
            messages_data = session_data["messages"]
        elif isinstance(session_data, list):
            # Old format - just messages array
            messages_data = session_data
        else:
            # No messages found
            messages_data = []

        # Convert dict representations back to Message objects
        return self._convert_dicts_to_messages(messages_data)

    def _convert_dicts_to_messages(self, messages_data: list) -> List[Message]:
        """Convert list of message dicts to Message objects."""
        from ..lm import MessageRole

        messages = []
        for msg_dict in messages_data:
            if isinstance(msg_dict, dict):
                role = msg_dict.get("role", "user")
                content = msg_dict.get("content", "")
                if role == "user":
                    messages.append(Message.user(content))
                elif role == "assistant":
                    messages.append(Message.assistant(content))
                else:
                    # Generic message - create with MessageRole enum
                    msg_role = (
                        MessageRole(role)
                        if role in ("user", "assistant", "system")
                        else MessageRole.USER
                    )
                    msg = Message(role=msg_role, content=content)
                    messages.append(msg)
            else:
                # Already a Message object
                messages.append(msg_dict)

        return messages

    async def save_conversation_history(self, messages: List[Message]) -> None:
        """
        Save conversation history to state and persist to database.

        Uses the EntityStateAdapter which delegates to Rust core for version-checked saves.
        If running within a workflow, saves to workflow entity state instead.

        Args:
            messages: List of Message objects to persist
        """
        if getattr(self, "_session_history_managed", False):
            return
        if self._storage_mode == "workflow":
            await self._save_to_workflow_state(messages)
        else:
            await self._save_to_entity_storage(messages)

    async def _save_to_workflow_state(self, messages: List[Message]) -> None:
        """Save conversation history to workflow entity state."""
        # Convert Message objects to dict for JSON serialization
        messages_data = []
        for msg in messages:
            messages_data.append({
                "role": msg.role.value if hasattr(msg.role, 'value') else str(msg.role),
                "content": msg.content,
                "timestamp": time.time()
            })

        # Build agent data structure
        key = f"agent.{self._agent_name}"
        try:
            current_data = self._workflow_entity.state.get(key, {})
        except StateLoadError:
            # Only the time it began is read here, and the messages replace
            # a conversation that is lost.
            current_data = {}
        now = time.time()

        agent_data = {
            "session_id": self._session_id,
            "agent_name": self._agent_name,
            "created_at": current_data.get("created_at", now),
            "last_message_time": now,
            "message_count": len(messages_data),
            "messages": messages_data,
            "metadata": getattr(self, '_custom_metadata', {})
        }

        # Store in workflow state (WorkflowEntity handles persistence)
        self._workflow_entity.state.set(key, agent_data)
        logger.info(f"Saved conversation to workflow state: {key} ({len(messages_data)} messages)")

    async def _save_to_entity_storage(self, messages: List[Message]) -> None:
        """
        Save conversation history to AgentSession entity (standalone mode).

        DEPRECATED: This method saves to entity storage which is the legacy approach.
        In the runs-first architecture, conversation history is derived from runs
        (each run = one turn). New conversations should not need to call this
        as the platform automatically records run inputs/outputs.
        """
        warnings.warn(
            "Saving conversation history to entity storage is deprecated. "
            "In the new architecture, conversation history is derived from runs. "
            "This method will be removed in a future version.",
            DeprecationWarning,
            stacklevel=3
        )

        # Convert Message objects to dict for JSON serialization
        messages_data = []
        for msg in messages:
            messages_data.append({
                "role": msg.role.value if hasattr(msg.role, 'value') else str(msg.role),
                "content": msg.content,
                "timestamp": time.time()  # Add timestamp for each message
            })

        entity_type = "AgentSession"
        entity_key = self._entity_key

        # Load current state with version for optimistic locking
        # Use session scope with session_id for proper entity isolation
        current_state, current_version = await self._state_adapter.load_with_version(
            entity_type,
            entity_key,
            scope="session",
            scope_id=self._session_id,
        )

        # Build session object with metadata
        now = time.time()

        # Get custom metadata from instance variable or preserve from loaded state
        custom_metadata = getattr(self, '_custom_metadata', current_state.get("metadata", {}))

        session_data = {
            "session_id": self._session_id,
            "agent_name": self._agent_name,
            "created_at": current_state.get("created_at", now),  # Preserve existing or set new
            "last_message_time": now,
            "message_count": len(messages_data),
            "messages": messages_data,
            "metadata": custom_metadata  # Save custom metadata
        }

        # Save to platform via adapter (Rust handles optimistic locking)
        # Use session scope with session_id for proper entity isolation
        try:
            new_version = await self._state_adapter.save_state(
                entity_type,
                entity_key,
                session_data,
                current_version,
                scope="session",
                scope_id=self._session_id,
            )
            logger.info(
                f"Persisted conversation history: {entity_key} "
                f"(version {current_version} -> {new_version})"
            )
        except Exception as e:
            logger.error(f"Failed to persist conversation history to database: {e}")
            # Don't fail - conversation is still in memory for this execution

    async def get_metadata(self) -> Dict[str, Any]:
        """
        Get conversation session metadata.

        Returns session metadata including:
        - created_at: Timestamp of first message (float, Unix timestamp)
        - last_activity: Timestamp of last message (float, Unix timestamp)
        - message_count: Number of messages in conversation (int)
        - custom: Dict of user-provided custom metadata

        Returns:
            Dictionary with metadata. If no conversation exists yet, returns defaults.

        Example:
            ```python
            metadata = await context.get_metadata()
            print(f"Session created: {metadata['created_at']}")
            print(f"User ID: {metadata['custom'].get('user_id')}")
            ```
        """
        if self._storage_mode == "workflow":
            return await self._get_metadata_from_workflow()
        else:
            return await self._get_metadata_from_entity()

    async def _get_metadata_from_workflow(self) -> Dict[str, Any]:
        """Get metadata from workflow entity state."""
        key = f"agent.{self._agent_name}"
        agent_data = self._workflow_entity.state.get(key, {})

        if not agent_data:
            # No conversation exists yet - return defaults
            return {
                "created_at": None,
                "last_activity": None,
                "message_count": 0,
                "custom": getattr(self, '_custom_metadata', {})
            }

        messages = agent_data.get("messages", [])
        return {
            "created_at": agent_data.get("created_at"),
            "last_activity": agent_data.get("last_message_time"),
            "message_count": len(messages),
            "custom": agent_data.get("metadata", {})
        }

    async def _get_metadata_from_entity(self) -> Dict[str, Any]:
        """Get metadata from AgentSession entity (standalone mode)."""
        entity_type = "AgentSession"
        entity_key = self._entity_key

        # Load session data with session scope
        session_data = await self._state_adapter.load_state(
            entity_type,
            entity_key,
            scope="session",
            scope_id=self._session_id,
        )

        if not session_data:
            # No conversation exists yet - return defaults
            return {
                "created_at": None,
                "last_activity": None,
                "message_count": 0,
                "custom": getattr(self, '_custom_metadata', {})
            }

        messages = session_data.get("messages", [])

        # Derive timestamps from messages if available
        created_at = session_data.get("created_at")
        last_activity = session_data.get("last_message_time")

        return {
            "created_at": created_at,
            "last_activity": last_activity,
            "message_count": len(messages),
            "custom": session_data.get("metadata", {})
        }

    def update_metadata(self, **kwargs) -> None:
        """
        Update custom session metadata.

        Metadata will be persisted alongside conversation history on next save.
        Use this to store application-specific data like user_id, preferences, etc.

        Args:
            **kwargs: Key-value pairs to store as metadata

        Example:
            ```python
            # Store user identification and preferences
            context.update_metadata(
                user_id="user-123",
                subscription_tier="premium",
                preferences={"theme": "dark", "language": "en"}
            )

            # Later retrieve it
            metadata = await context.get_metadata()
            user_id = metadata["custom"]["user_id"]
            ```

        Note:
            - Metadata is merged with existing metadata (doesn't replace)
            - Changes persist on next save_conversation_history() call
            - Use simple JSON-serializable types (str, int, float, dict, list)
        """
        if not hasattr(self, '_custom_metadata'):
            self._custom_metadata = {}
        self._custom_metadata.update(kwargs)
