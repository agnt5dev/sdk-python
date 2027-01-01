use crate::blocking::block_on_sync;
use crate::entity_state::EntityStateManager;
use crate::types::{PyComponentInfo, PyExecuteComponentRequest, PyExecuteComponentResponse};
use agnt5_sdk_core::journal_queue::JournalEventQueue;
use agnt5_sdk_core::pb::{
    dispatch_component_response, runtime_message, ComponentInfo, ComponentType,
    DispatchComponentRequest, DispatchComponentResponse, RuntimeMessage, ServiceMessage,
};
use agnt5_sdk_core::worker::{Worker, WorkerConfig};
use agnt5_sdk_core::RuntimeLagReporter;
use anyhow;
use opentelemetry::global;
use opentelemetry::trace::{Span, TraceContextExt};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_async_runtimes::{into_future_with_locals, TaskLocals};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::Mutex as AsyncMutex;
use tracing;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;
// Removed baggage import - using span inheritance instead
use std::collections::HashMap;

// Global unified journal event queue for cross-thread access
// This replaces the separate span and log export queues
static JOURNAL_QUEUE: OnceLock<JournalEventQueue> = OnceLock::new();

const DEFAULT_SPAN_PAYLOAD_ATTRIBUTE_MAX_BYTES: usize = 8192;

#[cfg(test)]
mod payload_tests {
    use super::*;
    use opentelemetry::trace::{Tracer, TracerProvider};
    use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
    use pyo3::ffi::c_str;
    use pyo3::types::PyModule;
    use std::ffi::CString;

    #[test]
    fn capture_policy_reaches_native_span_exporter() {
        Python::initialize();
        Python::attach(|py| {
            let source = CString::new(include_str!("../src/agnt5/_capture.py")).unwrap();
            let module =
                PyModule::from_code(py, &source, c_str!("_capture.py"), c_str!("capture_policy"))
                    .unwrap();
            let globals = module.dict();
            py.run(
                c_str!(
                    r#"
import asyncio
for key in ("AGNT5_CAPTURE_CONTENT_MODE", "AGNT5_LLM_CAPTURE_CONTENT", "AGNT5_CAPTURE",
            "AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES"):
    os.environ.pop(key, None)
calls = []
def redact(value):
    calls.append(value)
    value["message"] = "application redacted"
    return value
def broken(value):
    raise RuntimeError("synthetic-hook-secret")
def cancelled(value):
    raise asyncio.CancelledError("synthetic-hook-secret")
def bom_result(value):
    return '\ufeff{"message":"application redacted","bot_token":"synthetic-hook-secret"}'
policy = SpanPayloadPolicy(redact)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
            let capture = Mutex::new(Some(
                module
                    .getattr("policy")
                    .unwrap()
                    .getattr("capture")
                    .unwrap()
                    .unbind(),
            ));
            let exporter = InMemorySpanExporter::default();
            let provider = SdkTracerProvider::builder()
                .with_simple_exporter(exporter.clone())
                .build();
            let tracer = provider.tracer("payload-regression");
            let data = br#"{"message":"private message","nested":{"bot_token":"synthetic-bot-secret","Authorization":"synthetic-auth-secret"},"body":"\ufeff{\"bot_token\":\"synthetic-embedded-secret\"}"}"#;
            let mut bom_data = b"\xef\xbb\xbf".to_vec();
            bom_data.extend_from_slice(data);
            for scenario in [
                "unconfigured",
                "default",
                "opt-in",
                "bom-bytes",
                "hook-bom",
                "disabled",
                "hook-error",
                "hook-cancelled",
                "bridge-error",
                "zero-cap",
            ] {
                let setup = match scenario {
                    "opt-in" => "os.environ['AGNT5_CAPTURE_CONTENT_MODE'] = 'full'",
                    "disabled" => "os.environ['AGNT5_CAPTURE'] = 'off'",
                    "hook-bom" => "policy._redactor = bom_result",
                    "hook-error" => "os.environ.pop('AGNT5_CAPTURE'); policy._redactor = broken",
                    "hook-cancelled" => "policy._redactor = cancelled",
                    "zero-cap" => "os.environ['AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES'] = '0'",
                    _ => "pass",
                };
                py.run(&CString::new(setup).unwrap(), Some(&globals), None)
                    .unwrap();
                if scenario == "bridge-error" {
                    *capture.lock().unwrap() = Some(module.getattr("broken").unwrap().unbind());
                }
                let mut span = tracer.start(scenario);
                let payload = if scenario == "bom-bytes" {
                    bom_data.as_slice()
                } else {
                    data
                };
                for direction in ["input", "output"] {
                    let attributes = if scenario == "unconfigured" {
                        span_payload_attributes(&Mutex::new(None), direction, payload)
                    } else {
                        span_payload_attributes(&capture, direction, payload)
                    };
                    span.set_attributes(attributes);
                }
                span.end();
            }
            provider.force_flush().unwrap();
            let spans = exporter.get_finished_spans().unwrap();
            assert_eq!(spans.len(), 10);
            for span in spans {
                let attributes: HashMap<_, _> = span
                    .attributes
                    .iter()
                    .map(|attribute| (attribute.key.as_str(), attribute.value.to_string()))
                    .collect();
                for direction in ["input", "output"] {
                    let key = format!("{}.data", direction);
                    assert!(attributes.contains_key(format!("{}.size_bytes", direction).as_str()));
                    if matches!(span.name.as_ref(), "opt-in" | "bom-bytes" | "hook-bom") {
                        let value = &attributes[key.as_str()];
                        assert!(value.contains("application redacted"));
                        assert!(!value.contains("synthetic-"));
                        assert!(!value.contains("private message"));
                    } else {
                        assert!(!attributes.contains_key(key.as_str()));
                    }
                }
            }
            assert_eq!(module.getattr("calls").unwrap().len().unwrap(), 4);
            assert!(String::from_utf8_lossy(data).contains("synthetic-bot-secret"));
            py.run(
                c_str!(
                    "os.environ.pop('AGNT5_CAPTURE_CONTENT_MODE', None); \
                     os.environ.pop('AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES', None)"
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }
}

/// A response for an attempt that ended without settling its run: the run
/// was cancelled, or another attempt holds it.
fn is_cancelled_response(event_type: &str) -> bool {
    event_type == "run.cancelled"
}

#[cfg(test)]
mod cancelled_response_tests {
    use super::is_cancelled_response;

    #[test]
    fn only_a_cancelled_run_ends_without_a_function_error() {
        assert!(is_cancelled_response("run.cancelled"));
        for event_type in ["", "run.completed", "run.failed", "function.completed"] {
            assert!(!is_cancelled_response(event_type));
        }
    }
}

fn span_payload_attribute_max_bytes() -> usize {
    match std::env::var("AGNT5_SPAN_ATTRIBUTE_VALUE_MAX_BYTES") {
        Ok(value) => value.parse::<usize>().unwrap_or(0),
        Err(_) => DEFAULT_SPAN_PAYLOAD_ATTRIBUTE_MAX_BYTES,
    }
}

fn span_payload_attributes(
    capture: &Mutex<Option<Py<PyAny>>>,
    direction: &str,
    data: &[u8],
) -> Vec<opentelemetry::KeyValue> {
    let mut attributes = vec![opentelemetry::KeyValue::new(
        format!("{}.size_bytes", direction),
        data.len() as i64,
    )];
    let max_bytes = span_payload_attribute_max_bytes();
    if max_bytes == 0 {
        return attributes;
    }
    // A worker that captures no payloads installs no policy. Check that
    // before taking the GIL and copying the payload into Python, which every
    // run otherwise did twice for nothing.
    if capture.lock().map_or(true, |policy| policy.is_none()) {
        return attributes;
    }
    let preview = Python::attach(|py| -> Option<(String, bool)> {
        let callback = capture.lock().ok()?.as_ref()?.clone_ref(py);
        callback
            .call1(py, (PyBytes::new(py, data),))
            .ok()?
            .extract(py)
            .ok()?
    });
    if let Some((mut preview, mut truncated)) = preview {
        if preview.len() > max_bytes {
            let mut end = max_bytes;
            while !preview.is_char_boundary(end) {
                end -= 1;
            }
            preview.truncate(end);
            truncated = true;
        }
        attributes.push(opentelemetry::KeyValue::new(
            format!("{}.data", direction),
            preview,
        ));
        attributes.push(opentelemetry::KeyValue::new(
            format!("{}.truncated", direction),
            truncated,
        ));
    }
    attributes
}

fn sdk_core_builtin_scorer_response(
    worker_id: String,
    request: &DispatchComponentRequest,
) -> Option<ServiceMessage> {
    if request.component_type != ComponentType::Scorer as i32 {
        return None;
    }

    let result = agnt5_sdk_core::eval::builtin_scorer::execute(
        &request.component_name,
        &request.input_data,
    )?;
    let output_data = serde_json::to_vec(&result).unwrap_or_default();
    let response = DispatchComponentResponse {
        invocation_id: request.invocation_id.clone(),
        success: true,
        result: Some(dispatch_component_response::Result::OutputData(output_data)),
        error_message: String::new(),
        metadata: request.metadata.clone(),
        event_type: "run.completed".to_string(),
        content_index: 0,
        sequence: 0,
        attempt: 0,
        source_timestamp_ns: 0,
        lease_id: request.lease_id.clone(),
    };

    Some(ServiceMessage {
        worker_id,
        metadata: HashMap::new(),
        message_type: Some(
            agnt5_sdk_core::pb::service_message::MessageType::FunctionResponse(response),
        ),
    })
}

/// Set the global journal event queue (called from Worker initialization)
pub fn set_journal_queue(queue: JournalEventQueue) {
    let _ = JOURNAL_QUEUE.set(queue);
}

/// Get the global journal event queue (called from emit functions)
pub fn get_journal_queue() -> Option<&'static JournalEventQueue> {
    JOURNAL_QUEUE.get()
}

#[pyclass]
#[derive(Clone)]
pub struct PyWorkerConfig {
    pub service_name: String,
    pub service_version: String,
    pub service_type: String,
    pub max_concurrency: Option<u32>,
}

#[pymethods]
impl PyWorkerConfig {
    #[new]
    #[pyo3(signature = (service_name, service_version, service_type, max_concurrency=None))]
    pub fn new(
        service_name: String,
        service_version: String,
        service_type: String,
        max_concurrency: Option<u32>,
    ) -> Self {
        Self {
            service_name,
            service_version,
            service_type,
            max_concurrency,
        }
    }
}

impl From<PyWorkerConfig> for WorkerConfig {
    fn from(config: PyWorkerConfig) -> Self {
        let mut wc = WorkerConfig::new(
            config.service_name,
            config.service_version,
            config.service_type,
        );
        // An explicit value from Python wins over the env-var seed applied
        // in `WorkerConfig::new`.
        if config.max_concurrency.is_some() {
            wc.max_concurrency = config.max_concurrency;
        }
        // This binding handles the tool policy's outcomes, CommitApprovalWait
        // and a TOOL begin's requires_confirmation, so it may claim them.
        wc.tool_policy_v1 = true;
        // The workflow layer leaves runtime-recorded step results out of a
        // pause and replays them from the runtime on resume, so it may claim
        // resume_state_by_reference_v1. The runtime offers it only behind its
        // own flag, and without the offer a pause carries every result.
        wc.resume_state_by_reference_v1 = true;
        // ActivationClient.run fails a step's or tool's attempt in place of
        // running its code when the runtime answers INJECTED_FAULT.
        wc.injected_faults_v1 = true;
        wc
    }
}

#[cfg(test)]
mod worker_config_tests {
    use super::*;

    #[test]
    fn the_binding_says_it_can_fail_a_call_in_place_of_running_it() {
        let config = PyWorkerConfig::new("svc".into(), "1".into(), "worker".into(), None);
        assert!(WorkerConfig::from(config).injected_faults_v1);
    }
}

#[pyclass]
pub struct PyWorker {
    config: PyWorkerConfig,
    pub(crate) worker: Arc<Mutex<Option<Worker>>>,
    message_handler: Arc<Mutex<Option<Py<PyAny>>>>,
    span_payload_capture: Arc<Mutex<Option<Py<PyAny>>>>,
    /// Python callback invoked with a run_id when a CancelExecution arrives,
    /// so the Python layer can cancel the matching asyncio.Task.
    cancel_handler: Arc<Mutex<Option<Py<PyAny>>>>,
    components: Arc<Mutex<Vec<ComponentInfo>>>,
    service_metadata: Arc<Mutex<HashMap<String, String>>>,
    // TaskLocals stores reference to Python event loop for concurrent async execution
    // This enables using into_future_with_locals instead of spawn_blocking + asyncio.run()
    event_loop_locals: Arc<Mutex<Option<TaskLocals>>>,
    // Entity state manager for database persistence
    entity_state_manager: Arc<AsyncMutex<Option<Arc<EntityStateManager>>>>,
    /// Takes the event loop's lag to sdk-core, which grows the worker's slots
    /// past its base only while the loop keeps up. Set when the worker is
    /// initialized.
    lag_reporter: std::sync::Mutex<Option<RuntimeLagReporter>>,
}

#[pymethods]
impl PyWorker {
    /// Create a new PyWorker
    #[new]
    #[pyo3(signature = (config))]
    fn new(config: PyWorkerConfig) -> PyResult<Self> {
        Ok(Self {
            config,
            worker: Arc::new(Mutex::new(None)),
            message_handler: Arc::new(Mutex::new(None)),
            span_payload_capture: Arc::new(Mutex::new(None)),
            cancel_handler: Arc::new(Mutex::new(None)),
            components: Arc::new(Mutex::new(Vec::new())),
            service_metadata: Arc::new(Mutex::new(HashMap::new())),
            event_loop_locals: Arc::new(Mutex::new(None)),
            entity_state_manager: Arc::new(AsyncMutex::new(None)),
            lag_reporter: std::sync::Mutex::new(None),
        })
    }

    /// Report how far behind the worker runs, in seconds. sdk-core adds
    /// slots above the worker's base limit only while this stays low. Before
    /// the worker is initialized it does nothing.
    fn report_runtime_lag(&self, seconds: f64) {
        let reporter = match self.lag_reporter.lock() {
            Ok(reporter) => reporter.clone(),
            Err(_) => None,
        };
        if let Some(reporter) = reporter {
            reporter.report(lag_duration(seconds));
        }
    }

    fn set_span_payload_capture(&self, capture: Py<PyAny>) -> PyResult<()> {
        *self.span_payload_capture.lock().map_err(|_| {
            pyo3::exceptions::PyRuntimeError::new_err("Payload capture lock unavailable")
        })? = Some(capture);
        Ok(())
    }

    /// Set entity state manager for database persistence
    fn set_entity_state_manager(&self, manager: Py<EntityStateManager>) -> PyResult<()> {
        let rust_manager = Python::attach(|py| -> PyResult<Arc<EntityStateManager>> {
            let manager_ref = manager.borrow(py);
            Ok(Arc::new(EntityStateManager {
                tenant_id: manager_ref.tenant_id.clone(),
                cache: manager_ref.cache.clone(),
                pending_requests: manager_ref.pending_requests.clone(),
                request_sender: manager_ref.request_sender.clone(),
                request_senders: manager_ref.request_senders.clone(),
                max_retries: manager_ref.max_retries,
                base_delay_ms: manager_ref.base_delay_ms,
            }))
        })?;

        // Store manager - use try_lock since we're not in async context
        // This is safe because we're called during initialization before any concurrent access
        match self.entity_state_manager.try_lock() {
            Ok(mut manager_guard) => {
                *manager_guard = Some(rust_manager);
                log::debug!("Entity state manager configured for worker");
                Ok(())
            }
            Err(_) => {
                let err_msg = "Failed to set entity state manager: lock already held";
                log::error!("{}", err_msg);
                Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg))
            }
        }
    }

    /// Set the message handler callback
    fn set_message_handler(&self, handler: Py<PyAny>) -> PyResult<()> {
        log::debug!("Setting message handler for PyWorker");

        let mut handler_guard = self.message_handler.lock().map_err(|e| {
            let err_msg = format!("Failed to lock message handler: {}", e);
            log::error!("{}", err_msg);
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
        })?;
        *handler_guard = Some(handler);

        log::debug!("Message handler set successfully");
        Ok(())
    }

    /// Set the cancel handler callback. Invoked with a run_id (str) when a
    /// CancelExecution arrives so the Python layer can cancel the matching
    /// in-flight asyncio.Task.
    fn set_cancel_handler(&self, handler: Py<PyAny>) -> PyResult<()> {
        let mut guard = self.cancel_handler.lock().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Failed to lock cancel handler: {}",
                e
            ))
        })?;
        *guard = Some(handler);
        log::debug!("Cancel handler set successfully");
        Ok(())
    }

    /// Set components for the worker
    fn set_components(&self, py_components: Vec<PyComponentInfo>) -> PyResult<()> {
        log::debug!("Setting {} components for PyWorker", py_components.len());

        let components: Vec<ComponentInfo> = py_components
            .into_iter()
            .map(|py_comp| py_comp.into())
            .collect();

        let mut components_guard = self.components.lock().map_err(|e| {
            let err_msg = format!("Failed to lock components: {}", e);
            log::error!("{}", err_msg);
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
        })?;
        *components_guard = components.clone();

        if let Ok(mut worker_guard) = self.worker.lock() {
            if let Some(worker) = worker_guard.as_mut() {
                worker.set_components(components);
            }
        }

        log::debug!("Components set successfully");
        Ok(())
    }

    /// Set service-level metadata
    fn set_service_metadata(&self, metadata: HashMap<String, String>) -> PyResult<()> {
        let mut guard = self.service_metadata.lock().map_err(|e| {
            let err_msg = format!("Failed to lock service metadata: {}", e);
            log::error!("{}", err_msg);
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
        })?;
        *guard = metadata.clone();

        if let Ok(mut worker_guard) = self.worker.lock() {
            if let Some(worker) = worker_guard.as_mut() {
                worker.set_metadata(metadata);
            }
        }
        Ok(())
    }

    /// Waits until this run's queued stream events have left the journal queue,
    /// so the run's next durable checkpoint cannot overtake them.
    ///
    /// Returns an awaitable that resolves to whether they left in time. It
    /// gives up after `STREAM_DELIVERY_CEILING`, so a stalled sender cannot
    /// hold the stream. Waiting runs on the Tokio runtime and holds neither the
    /// event loop nor a thread-pool thread.
    fn wait_for_stream_delivery<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let queue = {
            let worker_guard = self.worker.lock().map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "Failed to lock worker: {}",
                    e
                ))
            })?;
            worker_guard
                .as_ref()
                .ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("Worker not initialized")
                })?
                .journal_queue()
        };

        future_into_py(py, async move {
            let delivered = crate::stream_delivery::wait_for_stream_delivery(
                &queue,
                &run_id,
                crate::stream_delivery::STREAM_DELIVERY_CEILING,
            )
            .await;
            if !delivered {
                log::debug!(
                    "Stream events for run_id={} still queued after {:?}",
                    run_id,
                    crate::stream_delivery::STREAM_DELIVERY_CEILING
                );
            }
            Ok(delivered)
        })
    }

    /// Queue a journal event through the unified event emission API
    ///
    /// This method provides a single entry point for all event emission,
    /// routing to either immediate (streaming) or buffered (checkpoint) delivery
    /// based on the is_streaming flag.
    ///
    /// # Arguments
    /// * `invocation_id` - Run ID for this invocation
    /// * `event_type` - Event type (e.g., "workflow.step.started", "agent.completed")
    /// * `event_data` - JSON payload as bytes
    /// * `content_index` - Index for parallel content blocks (streaming only)
    /// * `sequence` - Monotonic sequence number for ordering
    /// * `metadata` - Dictionary of metadata (tenant_id, deployment_id, etc.)
    /// * `source_timestamp_ns` - Nanosecond timestamp when event was created
    /// * `is_streaming` - If true, use immediate delivery; otherwise buffered
    /// * `correlation_id` - Optional ID for pairing started/completed events
    /// * `parent_correlation_id` - Optional parent correlation ID for hierarchy
    #[pyo3(signature = (invocation_id, event_type, event_data, content_index, sequence, metadata, source_timestamp_ns, is_streaming, correlation_id=None, parent_correlation_id=None))]
    fn queue_event(
        &self,
        invocation_id: String,
        event_type: String,
        event_data: Vec<u8>,
        content_index: i32,
        sequence: i64,
        metadata: HashMap<String, String>,
        source_timestamp_ns: i64,
        is_streaming: bool,
        correlation_id: Option<String>,
        parent_correlation_id: Option<String>,
    ) -> PyResult<()> {
        let data_bytes = event_data;
        let correlation_id_str = correlation_id.unwrap_or_default();
        let parent_correlation_id_str = parent_correlation_id.unwrap_or_default();

        let worker_guard = self.worker.lock().map_err(|e| {
            let err_msg = format!("Failed to lock worker: {}", e);
            log::error!("{}", err_msg);
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
        })?;

        if let Some(ref worker) = *worker_guard {
            if is_streaming {
                // Immediate delivery via delta queue
                worker
                    .queue_delta(
                        invocation_id,
                        event_type,
                        data_bytes,
                        content_index,
                        sequence,
                        metadata,
                        source_timestamp_ns,
                        correlation_id_str,
                        parent_correlation_id_str,
                    )
                    .map_err(|e| {
                        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                            "Failed to queue event (streaming): {}",
                            e
                        ))
                    })?;
            } else {
                // Buffered delivery via checkpoint queue
                worker
                    .queue_checkpoint(
                        invocation_id,
                        event_type,
                        data_bytes,
                        sequence,
                        metadata,
                        source_timestamp_ns,
                        correlation_id_str,
                        parent_correlation_id_str,
                    )
                    .map_err(|e| {
                        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                            "Failed to queue event (buffered): {}",
                            e
                        ))
                    })?;
            }
        } else {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Worker not initialized",
            ));
        }

        Ok(())
    }

    /// Emit a checkpoint event synchronously and wait for acknowledgement
    ///
    /// This method blocks until the platform acknowledges that the event has been
    /// persisted to the journal. This ensures correct event ordering for lifecycle
    /// events that affect workflow state.
    ///
    /// # Arguments
    /// * `run_id` - The run ID this checkpoint belongs to
    /// * `event_type` - The event type (e.g., "approval.requested", "workflow.step.paused")
    /// * `event_data` - JSON-encoded event payload
    /// * `sequence_number` - Sequence number for ordering within execution
    /// * `metadata` - Dictionary of metadata
    /// * `source_timestamp_ns` - Nanosecond timestamp when event was created
    /// * `timeout_ms` - Timeout in milliseconds to wait for acknowledgement (default: 5000)
    ///
    /// # Returns
    /// None if successful, raises exception on error
    ///
    /// # Note
    /// This is a TRULY SYNCHRONOUS function that blocks the calling thread until
    /// the platform acknowledges the checkpoint. It uses std::sync primitives internally
    /// and does NOT require a Python event loop.
    ///
    /// This function releases the Python GIL with `py.detach()`, allowing other
    /// Python threads to run. The calling thread remains blocked, including any
    /// asyncio event loop running on that thread. Async callers use emit_event_async.
    #[pyo3(signature = (run_id, event_type, event_data, sequence_number, metadata, source_timestamp_ns, timeout_ms=5000))]
    fn emit_event_sync(
        &self,
        py: Python<'_>,
        run_id: String,
        event_type: String,
        event_data: Vec<u8>,
        sequence_number: i64,
        metadata: HashMap<String, String>,
        source_timestamp_ns: i64,
        timeout_ms: u64,
    ) -> PyResult<()> {
        let data_bytes = event_data;

        // traceparent is injected by the Python EventEmitter's base_metadata
        // (populated from request.metadata in _executors.py). No Rust-side
        // fallback needed — avoids py.import() + attribute lookups on every emit.

        // Get the worker (using std::sync::Mutex, not tokio)
        let worker = {
            let worker_guard = self.worker.lock().map_err(|e| {
                let err_msg = format!("Failed to lock worker: {}", e);
                log::error!("{}", err_msg);
                pyo3::exceptions::PyRuntimeError::new_err(err_msg)
            })?;
            worker_guard
                .as_ref()
                .ok_or_else(|| {
                    log::error!("Worker not initialized");
                    pyo3::exceptions::PyRuntimeError::new_err("Worker not initialized")
                })?
                .clone()
        };

        // Wait for the checkpoint acknowledgement with the GIL released, using the
        // same shared-runtime wait as every other synchronous binding. Other Python
        // threads can run, but this thread's asyncio loop cannot.
        let result = block_on_sync(py, async move {
            worker
                .emit_checkpoint_sync(
                    run_id,
                    event_type,
                    data_bytes,
                    sequence_number,
                    metadata,
                    source_timestamp_ns,
                    timeout_ms,
                )
                .await
        })?;

        result.map_err(|e| {
            let err_msg = format!("Failed to emit checkpoint sync: {}", e);
            log::error!("{}", err_msg);
            pyo3::exceptions::PyRuntimeError::new_err(err_msg)
        })?;

        Ok(())
    }

    /// Emit a checkpoint event asynchronously, returning a Python awaitable.
    ///
    /// Unlike emit_event_sync which blocks on a thread via block_on(), this method
    /// uses future_into_py to return a native Python coroutine. The gRPC call runs
    /// on the tokio runtime without occupying a thread pool slot, and the Python
    /// event loop is free to schedule other tasks while awaiting.
    #[pyo3(signature = (run_id, event_type, event_data, sequence_number, metadata, source_timestamp_ns, timeout_ms=5000))]
    fn emit_event_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        event_type: String,
        event_data: Vec<u8>,
        sequence_number: i64,
        metadata: HashMap<String, String>,
        source_timestamp_ns: i64,
        timeout_ms: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let data_bytes = event_data;

        // traceparent is injected by the Python EventEmitter's base_metadata.

        // Clone the worker while GIL is held (brief std::sync::Mutex lock)
        let worker = {
            let worker_guard = self.worker.lock().map_err(|e| {
                let err_msg = format!("Failed to lock worker: {}", e);
                log::error!("{}", err_msg);
                pyo3::exceptions::PyRuntimeError::new_err(err_msg)
            })?;
            worker_guard
                .as_ref()
                .ok_or_else(|| {
                    log::error!("Worker not initialized");
                    pyo3::exceptions::PyRuntimeError::new_err("Worker not initialized")
                })?
                .clone()
        };

        // Return a Python awaitable — the gRPC call runs on tokio, no thread pool
        future_into_py(py, async move {
            worker
                .emit_checkpoint_sync(
                    run_id,
                    event_type,
                    data_bytes,
                    sequence_number,
                    metadata,
                    source_timestamp_ns,
                    timeout_ms,
                )
                .await
                .map_err(|e| {
                    let err_msg = format!("Failed to emit checkpoint async: {}", e);
                    log::error!("{}", err_msg);
                    pyo3::exceptions::PyRuntimeError::new_err(err_msg)
                })?;
            Ok(())
        })
    }

    /// Set a timer by key on the agent instance of `run_id` (async).
    ///
    /// `metadata` is the run's dispatch metadata; the core worker adds the
    /// lease authority it holds. `delay_ms` is never negative: Python checks
    /// it first. Resolves to a `PyInstanceTimer`, or raises
    /// `InstanceTimerError(code, message, retryable)`.
    #[pyo3(signature = (run_id, metadata, key, delay_ms, content, step_key, thread_id))]
    #[allow(clippy::too_many_arguments)]
    fn set_instance_timer_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        key: Option<String>,
        delay_ms: i64,
        content: Vec<u8>,
        step_key: String,
        thread_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        let delay = u64::try_from(delay_ms)
            .map(std::time::Duration::from_millis)
            .map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("delay_ms must not be negative")
            })?;
        future_into_py(py, async move {
            let timer = worker
                .set_instance_timer(
                    run_id,
                    metadata,
                    agnt5_sdk_core::instance_timers::SetInstanceTimer {
                        key,
                        delay,
                        content,
                        step_key,
                        thread_id,
                    },
                )
                .await
                .map_err(crate::instance_timers::instance_timer_error)?;
            Ok(crate::instance_timers::PyInstanceTimer::from(timer))
        })
    }

    /// Cancel the timer with `key` on the agent instance of `run_id` (async).
    ///
    /// Resolves to a `PyInstanceTimerCancel` saying what the cancel found,
    /// or raises `InstanceTimerError(code, message, retryable)`.
    #[pyo3(signature = (run_id, metadata, key, step_key))]
    fn cancel_instance_timer_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        key: String,
        step_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        future_into_py(py, async move {
            let cancel = worker
                .cancel_instance_timer(run_id, metadata, key, step_key)
                .await
                .map_err(crate::instance_timers::instance_timer_error)?;
            Ok(crate::instance_timers::PyInstanceTimerCancel::from(cancel))
        })
    }

    /// Change a value of the agent instance of `run_id` (async).
    ///
    /// `op` is `set`, `delete`, `edit`, `append` or `clear_ephemeral`.
    /// `expect_version` and `expect_new` together say what version the key
    /// must be at; neither writes without a check. `reads` are
    /// `(read_id, result)` pairs the run hasn't kept yet. Resolves to a
    /// `PyInstanceStateChange` whose `outcome` says how it was decided, or
    /// raises `InstanceStateError(code, message, retryable)`.
    #[pyo3(signature = (
        run_id, metadata, op, key, step_key, *, value=None, ephemeral=false,
        old_text=String::new(), new_text=String::new(), text=String::new(),
        expect_version=None, expect_new=false, tool_step=None, model_proposed=None,
        reads=Vec::new()
    ))]
    #[allow(clippy::too_many_arguments)]
    fn change_instance_state_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        op: &str,
        key: String,
        step_key: String,
        value: Option<Vec<u8>>,
        ephemeral: bool,
        old_text: String,
        new_text: String,
        text: String,
        expect_version: Option<u64>,
        expect_new: bool,
        tool_step: Option<String>,
        model_proposed: Option<bool>,
        reads: Vec<(String, Vec<u8>)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        use agnt5_sdk_core::instance_state::{ChangeInstanceState, Expect, StateOp};
        let worker = self.core_worker()?;
        let op = match op {
            "set" => StateOp::Set {
                value: value.ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("a set needs a value")
                })?,
                ephemeral,
            },
            "delete" => StateOp::Delete,
            "edit" => StateOp::Edit { old_text, new_text },
            "append" => StateOp::Append { text },
            "clear_ephemeral" => StateOp::ClearEphemeral,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown state operation {other:?}"
                )))
            }
        };
        let expect = match (expect_new, expect_version) {
            (true, None) => Expect::New,
            (false, Some(version)) => Expect::Version(version),
            (false, None) => Expect::Any,
            (true, Some(_)) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "pass expect_version or expect_new, not both",
                ))
            }
        };
        let change = ChangeInstanceState {
            key,
            op,
            expect,
            step_key,
            tool_step,
            model_proposed,
            reads: crate::instance_state::kept_reads(reads),
        };
        future_into_py(py, async move {
            let result = worker
                .change_instance_state(run_id, metadata, change)
                .await
                .map_err(crate::instance_state::instance_state_error)?;
            Ok(crate::instance_state::PyInstanceStateChange::from(result))
        })
    }

    /// Read the state of the agent instance of `run_id` (async): one `key`,
    /// or every key under `prefix`. Resolves to a `PyInstanceStateRead`, or
    /// raises `InstanceStateError(code, message, retryable)`.
    #[pyo3(signature = (run_id, metadata, *, key=None, prefix=None, with_values=true, read_id=String::new(), min_offset=0))]
    #[allow(clippy::too_many_arguments)]
    fn read_instance_state_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        key: Option<String>,
        prefix: Option<String>,
        with_values: bool,
        read_id: String,
        min_offset: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        use agnt5_sdk_core::instance_state::{ReadInstanceState, ReadSelector};
        let worker = self.core_worker()?;
        let selector = match (key, prefix) {
            (Some(key), None) => ReadSelector::Key(key),
            (None, Some(prefix)) => ReadSelector::Prefix(prefix),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "pass exactly one of key and prefix",
                ))
            }
        };
        let read = ReadInstanceState {
            selector,
            with_values,
            read_id,
            min_offset,
        };
        future_into_py(py, async move {
            let read = worker
                .read_instance_state(run_id, metadata, read)
                .await
                .map_err(crate::instance_state::instance_state_error)?;
            Ok(crate::instance_state::PyInstanceStateRead::from(read))
        })
    }

    /// Keep `(read_id, result)` reads of `run_id` that no change carried
    /// (async). Resolves to the record's offset.
    #[pyo3(signature = (run_id, metadata, reads))]
    fn keep_instance_state_reads_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        reads: Vec<(String, Vec<u8>)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        let reads = crate::instance_state::kept_reads(reads);
        future_into_py(py, async move {
            worker
                .keep_instance_state_reads(run_id, metadata, reads)
                .await
                .map_err(crate::instance_state::instance_state_error)
        })
    }

    /// The change log of the agent instance of `run_id`, newest first
    /// (async). Resolves to a `PyInstanceStateHistory`.
    #[pyo3(signature = (run_id, metadata, *, key=None, by_run_id=None, limit=50, before=None))]
    #[allow(clippy::too_many_arguments)]
    fn instance_state_history_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        key: Option<String>,
        by_run_id: Option<String>,
        limit: u32,
        before: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        let query = agnt5_sdk_core::instance_state::InstanceStateHistoryQuery {
            key,
            by_run_id,
            limit,
            before,
        };
        future_into_py(py, async move {
            let history = worker
                .instance_state_history(run_id, metadata, query)
                .await
                .map_err(crate::instance_state::instance_state_error)?;
            Ok(crate::instance_state::PyInstanceStateHistory::from(history))
        })
    }

    /// Set a cron by key on the agent instance of `run_id` (async), or
    /// replace the one with that key from its next occurrence.
    ///
    /// `missed` is `fire_once` or `skip`: Python checks it first. Resolves to
    /// a `PyInstanceCronSet`, whose outcome says whether the runtime set it or
    /// refused it, or raises `InstanceCronError(code, message, retryable)`.
    #[pyo3(signature = (run_id, metadata, key, cron, timezone, content, thread_id, missed, step_key))]
    #[allow(clippy::too_many_arguments)]
    fn set_instance_cron_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        key: String,
        cron: String,
        timezone: String,
        content: Vec<u8>,
        thread_id: Option<String>,
        missed: String,
        step_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        let missed = missed
            .parse::<agnt5_sdk_core::instance_crons::MissedFire>()
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        future_into_py(py, async move {
            let set = worker
                .set_instance_cron(
                    run_id,
                    metadata,
                    agnt5_sdk_core::instance_crons::SetInstanceCron {
                        key,
                        cron,
                        timezone,
                        content,
                        thread_id,
                        missed,
                        step_key,
                    },
                )
                .await
                .map_err(crate::instance_crons::instance_cron_error)?;
            Ok(crate::instance_crons::PyInstanceCronSet::from(set))
        })
    }

    /// Cancel the cron with `key` on the agent instance of `run_id` (async).
    ///
    /// Resolves to a `PyInstanceCronCancel` saying what the cancel found, or
    /// raises `InstanceCronError(code, message, retryable)`.
    #[pyo3(signature = (run_id, metadata, key, step_key))]
    fn cancel_instance_cron_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        key: String,
        step_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        future_into_py(py, async move {
            let cancel = worker
                .cancel_instance_cron(run_id, metadata, key, step_key)
                .await
                .map_err(crate::instance_crons::instance_cron_error)?;
            Ok(crate::instance_crons::PyInstanceCronCancel::from(cancel))
        })
    }

    /// The active crons of the agent instance of `run_id`, by key (async).
    ///
    /// Resolves to a list of `PyInstanceCron`, or raises
    /// `InstanceCronError(code, message, retryable)`.
    #[pyo3(signature = (run_id, metadata))]
    fn list_instance_crons_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        future_into_py(py, async move {
            let crons = worker
                .list_instance_crons(run_id, metadata)
                .await
                .map_err(crate::instance_crons::instance_cron_error)?;
            Ok(crons
                .into_iter()
                .map(crate::instance_crons::PyInstanceCron::from)
                .collect::<Vec<_>>())
        })
    }

    /// Send a message from the agent instance of `run_id` (async).
    ///
    /// `metadata` is the run's dispatch metadata; the core worker adds the
    /// lease authority it holds. Resolves to a `PyInstanceMessageOutcome`,
    /// sent or refused, or raises `InstanceMessageError(code, message,
    /// retryable)` when the call itself failed.
    #[pyo3(signature = (run_id, metadata, text, to, key, step_key))]
    #[allow(clippy::too_many_arguments)]
    fn send_instance_message_async<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        metadata: HashMap<String, String>,
        text: String,
        to: Option<String>,
        key: Option<String>,
        step_key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let worker = self.core_worker()?;
        future_into_py(py, async move {
            let outcome = worker
                .send_instance_message(
                    run_id,
                    metadata,
                    agnt5_sdk_core::instance_messages::SendInstanceMessage {
                        text,
                        to,
                        key,
                        step_key,
                    },
                )
                .await
                .map_err(crate::instance_messages::instance_message_error)?;
            Ok(crate::instance_messages::PyInstanceMessageOutcome::from(outcome))
        })
    }

    /// Emit a batch of events in a single AppendBatch RPC (async).
    ///
    /// Reduces gRPC overhead by sending multiple non-terminal events together.
    /// Each event is a tuple: (run_id, event_type, event_data, sequence, metadata, timestamp_ns)
    #[pyo3(signature = (events,))]
    fn emit_event_batch_async<'py>(
        &self,
        py: Python<'py>,
        events: Vec<(String, String, Vec<u8>, i64, HashMap<String, String>, i64)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Data already arrives as bytes — no conversion needed
        let events_bytes = events;

        let worker = {
            let worker_guard = self.worker.lock().map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("Failed to lock worker: {}", e))
            })?;
            worker_guard
                .as_ref()
                .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Worker not initialized"))?
                .clone()
        };

        future_into_py(py, async move {
            worker
                .emit_checkpoint_batch(events_bytes)
                .await
                .map_err(|e| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to emit batch: {}",
                        e
                    ))
                })?;
            Ok(())
        })
    }

    /// Set the Python event loop for concurrent async execution
    ///
    /// This method stores a reference to the Python event loop via TaskLocals.
    /// The stored event loop will be used to execute Python async functions
    /// concurrently without the overhead of spawn_blocking + asyncio.run().
    ///
    /// This enables true concurrent execution of Python async functions on the
    /// same event loop, allowing 100+ concurrent requests without thread pool
    /// bottlenecks.
    ///
    /// # Arguments
    /// * `event_loop` - The Python asyncio event loop object
    fn set_event_loop(&self, py: Python, event_loop: Py<PyAny>) -> PyResult<()> {
        log::debug!("Setting Python event loop for concurrent async execution");

        // Create TaskLocals from the event loop
        // TaskLocals stores a reference to the Python event loop that can be
        // used across Rust async tasks via into_future_with_locals()
        let task_locals = TaskLocals::new(event_loop.bind(py).clone());

        let mut guard = self.event_loop_locals.lock().map_err(|e| {
            let err_msg = format!("Failed to lock event loop locals: {}", e);
            log::error!("{}", err_msg);
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
        })?;
        *guard = Some(task_locals);

        log::debug!("Event loop set successfully");
        Ok(())
    }

    /// Initialize the worker with components
    fn initialize(&self) -> PyResult<()> {
        log::debug!(
            "Initializing PyWorker for service: {}",
            self.config.service_name
        );

        let worker_config: WorkerConfig = self.config.clone().into();

        let components = self
            .components
            .lock()
            .map_err(|e| {
                let err_msg = format!("Failed to lock components: {}", e);
                log::error!("{}", err_msg);
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
            })?
            .clone();

        let metadata = self
            .service_metadata
            .lock()
            .map_err(|e| {
                let err_msg = format!("Failed to lock service metadata: {}", e);
                log::error!("{}", err_msg);
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
            })?
            .clone();

        let worker = Worker::new(worker_config, components, metadata);

        // Set global unified journal queue for cross-thread access from emit functions
        // This replaces separate span and log export queues with a single unified queue
        set_journal_queue(worker.journal_queue());
        log::debug!("Global unified journal event queue configured");
        // Each initialize() builds a new core worker, so a worker run again
        // reports to the core worker that is running now.
        if let Ok(mut reporter) = self.lag_reporter.lock() {
            *reporter = Some(worker.runtime_lag_reporter());
        }

        let mut worker_guard = self.worker.lock().map_err(|e| {
            let err_msg = format!("Failed to lock worker: {}", e);
            log::error!("{}", err_msg);
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(err_msg)
        })?;
        *worker_guard = Some(worker);

        log::debug!("PyWorker initialized successfully");
        Ok(())
    }

    /// Run the worker
    fn run<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        log::debug!(
            "Starting PyWorker run for service: {}",
            self.config.service_name
        );

        // Initialize worker if not already done
        let needs_init = self
            .worker
            .lock()
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("Worker mutex poisoned: {}", e))
            })?
            .is_none();

        if needs_init {
            log::debug!("Worker not initialized, initializing now");
            self.initialize()?;
        }

        let worker_arc = self.worker.clone();
        let handler_arc = self.message_handler.clone();
        let span_payload_capture = self.span_payload_capture.clone();
        let cancel_handler_arc = self.cancel_handler.clone();
        let event_loop_locals_arc = self.event_loop_locals.clone();
        let entity_state_manager_arc = self.entity_state_manager.clone();
        let service_name = self.config.service_name.clone();

        future_into_py(py, async move {
            let worker = {
                let worker_guard = worker_arc.lock().map_err(|e| {
                    let err_msg = format!("Failed to lock worker: {}", e);
                    log::error!("{}", err_msg);
                    pyo3::exceptions::PyRuntimeError::new_err(err_msg)
                })?;
                worker_guard
                    .as_ref()
                    .ok_or_else(|| {
                        log::error!("Worker not initialized");
                        pyo3::exceptions::PyRuntimeError::new_err("Worker not initialized")
                    })?
                    .clone()
            };

            // Register the cooperative cancel hook: when a CancelExecution
            // arrives, sdk-core calls this with the run_id, and we forward it
            // to the Python cancel handler (which cancels the asyncio.Task).
            {
                let cancel_handler_for_hook = cancel_handler_arc.clone();
                worker.set_cancel_hook(move |run_id: String| {
                    let guard = match cancel_handler_for_hook.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    if let Some(cb) = guard.as_ref() {
                        Python::attach(|py| {
                            if let Err(e) = cb.call1(py, (run_id.clone(),)) {
                                log::warn!("Cancel handler call failed for {}: {}", run_id, e);
                            }
                        });
                    }
                });
            }

            // Create message handler that calls Python callback
            // Now uses `Fn + Clone` to support concurrent execution
            let message_handler = {
                let handler_arc_clone = handler_arc.clone();
                let span_payload_capture_clone = span_payload_capture.clone();
                let event_loop_locals_clone = event_loop_locals_arc.clone();
                let entity_state_manager_clone = entity_state_manager_arc.clone();
                move |runtime_message: RuntimeMessage,
                      tx: agnt5_sdk_core::flume::Sender<ServiceMessage>| {
                    let handler_arc_inner = handler_arc_clone.clone();
                    let span_payload_capture_inner = span_payload_capture_clone.clone();
                    let event_loop_locals_inner = event_loop_locals_clone.clone();
                    let entity_state_manager_inner = entity_state_manager_clone.clone();
                    async move {
                        Self::handle_runtime_message(
                            handler_arc_inner,
                            span_payload_capture_inner,
                            event_loop_locals_inner,
                            entity_state_manager_inner,
                            runtime_message,
                            tx,
                        )
                        .await
                    }
                }
            };

            log::debug!("Starting worker event loop for service: {}", service_name);

            match worker.run(message_handler).await {
                Ok(()) => {
                    log::debug!(
                        "Worker event loop ended normally for service: {}",
                        service_name
                    );
                    Ok(())
                }
                Err(e) => {
                    let err_msg = format!("Worker run failed: {}", e);
                    log::error!("{}", err_msg);
                    Err(pyo3::exceptions::PyRuntimeError::new_err(err_msg))
                }
            }
        })
    }
}

impl PyWorker {
    /// The connected core worker, cloned out of its lock.
    fn core_worker(&self) -> PyResult<Worker> {
        self.worker
            .lock()
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("Failed to lock worker: {e}"))
            })?
            .as_ref()
            .cloned()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Worker not initialized"))
    }

    /// Handle runtime message by calling Python callback
    async fn handle_runtime_message(
        handler_arc: Arc<Mutex<Option<Py<PyAny>>>>,
        span_payload_capture: Arc<Mutex<Option<Py<PyAny>>>>,
        event_loop_locals_arc: Arc<Mutex<Option<TaskLocals>>>,
        entity_state_manager_arc: Arc<AsyncMutex<Option<Arc<EntityStateManager>>>>,
        runtime_message: RuntimeMessage,
        tx: agnt5_sdk_core::flume::Sender<ServiceMessage>,
    ) -> Result<Option<ServiceMessage>, agnt5_sdk_core::error::SdkError> {
        let request_route_id = match runtime_message.message_data.as_ref() {
            Some(runtime_message::MessageData::DispatchComponent(request)) => {
                let run = |key: &str| request.metadata.get(key).cloned();
                Some((
                    request.invocation_id.clone(),
                    run("run_id").unwrap_or_else(|| request.invocation_id.clone()),
                    run(crate::entity_state::SAVED_DATA_METADATA_KEY).unwrap_or_default(),
                ))
            }
            _ => None,
        };
        let route_registration = {
            let manager_guard = entity_state_manager_arc.lock().await;
            if let Some(ref manager) = *manager_guard {
                // Keep the fallback current for legacy operations that do not
                // carry a dispatch route. Pull handlers use the scoped sender
                // below because each concurrent parked slot owns its own
                // short-lived response channel.
                manager.set_request_sender(tx.clone()).await;
                if let Some((route_id, run_id, environment)) = request_route_id.as_ref() {
                    let registration_id = manager
                        .set_request_sender_for_route(
                            route_id.clone(),
                            tx.clone(),
                            run_id.clone(),
                            environment.clone(),
                        )
                        .await;
                    Some((manager.clone(), route_id.clone(), registration_id))
                } else {
                    None
                }
            } else {
                None
            }
        };

        let result = Self::handle_runtime_message_inner(
            handler_arc,
            span_payload_capture,
            event_loop_locals_arc,
            entity_state_manager_arc,
            runtime_message,
            tx,
        )
        .await;
        if let Some((manager, route_id, registration_id)) = route_registration {
            manager
                .clear_request_sender_for_route(&route_id, &registration_id)
                .await;
        }
        result
    }

    async fn handle_runtime_message_inner(
        handler_arc: Arc<Mutex<Option<Py<PyAny>>>>,
        span_payload_capture: Arc<Mutex<Option<Py<PyAny>>>>,
        event_loop_locals_arc: Arc<Mutex<Option<TaskLocals>>>,
        entity_state_manager_arc: Arc<AsyncMutex<Option<Arc<EntityStateManager>>>>,
        runtime_message: RuntimeMessage,
        tx: agnt5_sdk_core::flume::Sender<ServiceMessage>,
    ) -> Result<Option<ServiceMessage>, agnt5_sdk_core::error::SdkError> {
        // Handle the message based on type
        match runtime_message.message_data {
            Some(runtime_message::MessageData::DispatchComponent(invoke_request)) => {
                if let Some(response) = sdk_core_builtin_scorer_response(
                    runtime_message.worker_id.clone(),
                    &invoke_request,
                ) {
                    tracing::debug!(
                        component.name = %invoke_request.component_name,
                        invocation.id = %invoke_request.invocation_id,
                        "Handled built-in scorer in SDK core"
                    );
                    return Ok(Some(response));
                }

                // Do not hold a `tracing::Span::enter()` guard across this async
                // handler. Tokio may poll it on different threads, which corrupts
                // tracing's thread-local span stack under concurrency. The Python
                // execution future below uses `.instrument(execution_span)`, which
                // is the async-safe propagation mechanism.

                // Extract trace context from request metadata
                let parent_context =
                    agnt5_sdk_core::extract_context_from_runtime_message(&invoke_request.metadata);

                // Extract canonical project identity from request metadata.
                // The local Rust variable is named `tenant_id` because the
                // surrounding code uses the legacy field name; the metadata
                // key is `project_id`.
                let tenant_id = invoke_request
                    .metadata
                    .get("project_id")
                    .cloned()
                    .unwrap_or_default();
                let deployment_id = invoke_request
                    .metadata
                    .get("deployment_id")
                    .cloned()
                    .unwrap_or_default();

                // Clone tenant_id before it's moved into RuntimeContext (needed for journal export later)
                let tenant_id_for_journal_early = tenant_id.clone();

                // Create RuntimeContext with extracted OTel context for Python access
                // This provides Python with run_id, trace_id, span_id, tenant_id, deployment_id for logging correlation
                // is_streaming flag enables child spans and logs to be exported to journal for SSE streaming
                let runtime_context = agnt5_sdk_core::RuntimeContext::with_trace_context(
                    invoke_request.invocation_id.clone(), // run_id
                    invoke_request.service_name.clone(),
                    invoke_request.component_name.clone(),
                    tenant_id,
                    deployment_id,
                    invoke_request.metadata.clone(),
                    parent_context.clone(),
                    std::sync::Arc::new(agnt5_sdk_core::DummyStateManager),
                    invoke_request.is_streaming, // Pass streaming flag for child span journal export
                );

                // Note: invocation.id will be handled by tracing span and Python log forwarding

                // Convert component_type from i32 to string for telemetry
                let component_type_str =
                    match ComponentType::try_from(invoke_request.component_type)
                        .unwrap_or(ComponentType::Function)
                    {
                        ComponentType::Function => "function",
                        ComponentType::Flow => "flow",
                        ComponentType::Object => "object",
                        ComponentType::Entity => "entity",
                        ComponentType::Task => "task",
                        ComponentType::Workflow => "workflow",
                        ComponentType::Agent => "agent",
                        ComponentType::Tool => "tool",
                        ComponentType::Mcp => "mcp",
                        ComponentType::Scorer => "scorer",
                        ComponentType::Unspecified => "unspecified",
                    };

                // Create OpenTelemetry span for component execution
                // Clone parent_context since we need it both for span creation and context attachment
                let mut otel_span = agnt5_sdk_core::create_component_span(
                    &invoke_request.component_name,
                    component_type_str,
                    &invoke_request.service_name,
                    &runtime_message.worker_id,
                    &invoke_request.invocation_id,
                    Some(parent_context.clone()),
                    Some(&invoke_request.metadata),
                );

                // Record execution request metric
                agnt5_sdk_core::record_execution_request(
                    &invoke_request.component_name,
                    component_type_str,
                );

                for attribute in span_payload_attributes(
                    &span_payload_capture,
                    "input",
                    &invoke_request.input_data,
                ) {
                    otel_span.set_attribute(attribute);
                }

                // Add is_streaming attribute for journal exporter filtering
                // Only spans with this attribute set to true will be exported to the journal
                if invoke_request.is_streaming {
                    otel_span
                        .set_attribute(opentelemetry::KeyValue::new("agnt5.is_streaming", true));
                }

                // IMPORTANT: Attach the span to the parent context so Python code executes inside it
                // This ensures Python logs and operations are children of this span
                // and maintains the distributed trace link to the gateway/coordinator
                // Using parent_context.with_span() instead of Context::current_with_span()
                // is critical - it preserves the extracted trace context from the gateway
                let cx = parent_context.with_span(otel_span);

                // Clone fields needed for span before moving invoke_request
                let component_name = invoke_request.component_name.clone();
                let invocation_id = invoke_request.invocation_id.clone();

                // Capture fields needed for journal export (only used if is_streaming)
                let is_streaming_request = invoke_request.is_streaming;
                let tenant_id_for_journal = if tenant_id_for_journal_early.is_empty() {
                    None
                } else {
                    Some(tenant_id_for_journal_early)
                };
                let execution_start_nano = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as i64)
                    .unwrap_or(0);
                // Extract parent span ID from context if available
                let parent_span_id_for_journal: Option<String> = {
                    let parent_span = cx.span();
                    let parent_ctx = parent_span.span_context();
                    let parent_str = parent_ctx.span_id().to_string();
                    if parent_str == "0000000000000000" || parent_str.is_empty() {
                        None
                    } else {
                        Some(parent_str)
                    }
                };

                // Convert to Python types
                let mut py_request = PyExecuteComponentRequest::from(invoke_request);

                // CRITICAL: Inject trace context into request metadata for Python LM calls
                // This enables trace propagation across the Python async boundary
                {
                    use opentelemetry::propagation::Injector;

                    // Helper struct to inject into HashMap
                    struct HashMapInjector<'a>(&'a mut HashMap<String, String>);
                    impl<'a> Injector for HashMapInjector<'a> {
                        fn set(&mut self, key: &str, value: String) {
                            self.0.insert(key.to_string(), value);
                        }
                    }

                    let mut injector = HashMapInjector(&mut py_request.metadata);
                    global::get_text_map_propagator(|propagator| {
                        propagator.inject_context(&cx, &mut injector);
                    });
                }

                // Attach RuntimeContext to request for Python access to correlation IDs
                py_request.runtime_context = Some(crate::PyRuntimeContext {
                    inner: std::sync::Arc::new(runtime_context),
                });

                // Call Python handler and get coroutine
                // Clone tx for potential use inside async context
                let tx_clone = tx.clone();
                let worker_id = runtime_message.worker_id.clone();

                // Create a tracing span for this execution
                // CRITICAL: Use OpenTelemetrySpanExt to explicitly set the OpenTelemetry context
                // This ensures logs emitted within this span have the correct trace_id/span_id
                let execution_span = tracing::info_span!(
                    "python_component_execution",
                    component.name = %component_name,
                    component.type = component_type_str,
                    run.id = %invocation_id
                );

                // CRITICAL: Set the OpenTelemetry context on the tracing span
                // This makes the OTel context available when the span is entered
                execution_span.set_parent(cx.clone());

                // Track execution start time for duration metrics
                let execution_start = std::time::Instant::now();

                // Execute Python handler using shared event loop for concurrent execution
                // This approach uses into_future_with_locals() to execute Python async functions
                // on the same event loop that was created at worker startup, enabling true
                // concurrent execution without spawn_blocking overhead.
                //
                // Benefits over spawn_blocking + asyncio.run():
                // - No thread pool bottleneck (was limited to ~8-16 concurrent executions)
                // - Lower overhead (no need to create new event loop per request)
                // - True concurrency (100+ async functions on same event loop)
                //
                // Use async move block and instrument it with the span to propagate trace context
                let result = async move {
                    // Call Python handler and execute on shared event loop. One
                    // GIL hand-off takes the handler, the event loop's locals and
                    // starts the run: each hand-off from a Tokio thread costs a
                    // GIL acquisition, which convoys under load.
                    let rust_future = Python::attach(|py| -> Result<_, agnt5_sdk_core::error::SdkError> {
                        let to_sdk_error = |what: &str, e: PyErr| {
                            let err_msg = format!("{}: {}", what, e);
                            log::error!("{}", err_msg);
                            agnt5_sdk_core::error::SdkError::Other(anyhow::anyhow!(err_msg))
                        };
                        let lock_error = |what: &str, cause: &dyn std::fmt::Display| {
                            let err_msg = format!("Failed to lock {}: {}", what, cause);
                            log::error!("{}", err_msg);
                            agnt5_sdk_core::error::SdkError::Other(anyhow::anyhow!(err_msg))
                        };
                        let handler = handler_arc
                            .lock()
                            .map_err(|e| lock_error("message handler", &e))?
                            .as_ref()
                            .map(|handler| handler.clone_ref(py))
                            .ok_or_else(|| {
                                log::error!("No message handler set");
                                agnt5_sdk_core::error::SdkError::Other(anyhow::anyhow!(
                                    "No message handler set"
                                ))
                            })?;
                        let task_locals: TaskLocals = event_loop_locals_arc
                            .lock()
                            .map_err(|e| lock_error("event loop locals", &e))?
                            .as_ref()
                            .ok_or_else(|| {
                                let err_msg = "Event loop not initialized. Call set_event_loop() first.";
                                log::error!("{}", err_msg);
                                agnt5_sdk_core::error::SdkError::Other(anyhow::anyhow!(err_msg))
                            })?
                            .clone();

                        // Inside this instrumented block the python_component_execution span
                        // is current. Hand its trace headers to the run so LLM spans become
                        // children of this execution span, not the original gateway span.
                        let mut trace_metadata: HashMap<String, String> = HashMap::new();
                        {
                            use opentelemetry::propagation::Injector;

                            struct HashMapInjector<'a>(&'a mut HashMap<String, String>);
                            impl<'a> Injector for HashMapInjector<'a> {
                                fn set(&mut self, key: &str, value: String) {
                                    self.0.insert(key.to_string(), value);
                                }
                            }

                            // Entering a tracing span does not make it OpenTelemetry's current
                            // context, so read the execution span's context from the span itself.
                            let current_ctx = tracing::Span::current().context();
                            opentelemetry::global::get_text_map_propagator(|propagator| {
                                propagator.inject_context(&current_ctx, &mut HashMapInjector(&mut trace_metadata));
                            });
                        }

                        // The run gets its own context: the handler's synchronous part runs
                        // in it, and the coroutine is scheduled with it, so nothing the run
                        // sets leaks onto this Tokio thread or into the next run it dispatches.
                        let run_context = crate::run_context::new_run_context(py, trace_metadata)
                            .map_err(|e| to_sdk_error("Failed to create run context", e))?;
                        let request = py_request
                            .into_pyobject(py)
                            .map_err(|e| to_sdk_error("Failed to convert request", e))?
                            .into_any();
                        let py_result = crate::run_context::run_in(&run_context, handler.bind(py), request)
                            .map_err(|e| to_sdk_error("Failed to call Python handler", e))?;

                        // Coroutine, Task, Future, or anything else with __await__.
                        let is_awaitable = crate::run_context::is_awaitable(&py_result).unwrap_or(false);
                        if !is_awaitable {
                            // A plain value is already the result. There is nothing to
                            // schedule on the event loop, so settle it on the Rust side.
                            log::warn!("Handler returned a non-awaitable value; using it as the result");
                            return Ok(futures::future::Either::Left(std::future::ready(Ok(py_result.unbind()))));
                        }

                        let locals = task_locals.with_context(run_context);
                        let future = into_future_with_locals(&locals, py_result)
                            .map_err(|e| to_sdk_error("Failed to convert Python awaitable to Rust Future", e))?;
                        Ok(futures::future::Either::Right(future))
                    })?;

                    rust_future
                        .await
                        .map_err(|e| {
                            let err_msg = format!("Python async execution failed: {}", e);
                            log::error!("{}", err_msg);
                            agnt5_sdk_core::error::SdkError::Other(anyhow::anyhow!(err_msg))
                        })
                }
                .instrument(execution_span)
                .await?;

                // Process the result
                let result = Python::attach(
                    |py| -> Result<Option<ServiceMessage>, agnt5_sdk_core::error::SdkError> {
                        let py_result = result.bind(py);

                        // Check if streaming was handled via delta queue (Python returns None)
                        if py_result.is_none() {
                            log::debug!("Streaming function completed via delta queue");
                            return Ok(None);
                        }

                        // A list is the legacy streaming case, kept for backward
                        // compatibility. Check the type rather than trying the list
                        // conversion first: nearly every run returns one response,
                        // and a failed conversion builds a Python exception.
                        if !py_result.is_instance_of::<PyExecuteComponentResponse>() {
                            if let Ok(py_list) = py_result.extract::<Vec<PyExecuteComponentResponse>>()
                            {
                                // Send each response via tx
                                for py_response in py_list.into_iter() {
                                    // Convert to Rust types
                                    let rust_response: DispatchComponentResponse = py_response.into();

                                    // Create ServiceMessage
                                    let service_message = ServiceMessage {
                                                worker_id: worker_id.clone(),
                                                metadata: std::collections::HashMap::new(),
                                                message_type: Some(
                                                    agnt5_sdk_core::pb::service_message::MessageType::FunctionResponse(rust_response)
                                                ),
                                            };

                                    // Send via channel (blocking send)
                                    if let Err(e) = tx_clone.send(service_message) {
                                        log::error!("Failed to send streaming chunk: {}", e);
                                        return Err(agnt5_sdk_core::error::SdkError::Other(
                                            anyhow::anyhow!("Failed to send streaming chunk: {}", e),
                                        ));
                                    }
                                }

                                // Return None to indicate we handled sending ourselves
                                return Ok(None);
                            }
                        }

                        // Not a list, try single response (non-streaming case)
                        match py_result.extract::<PyExecuteComponentResponse>() {
                            Ok(py_response) => {
                                // Calculate execution duration
                                let execution_duration_ms =
                                    execution_start.elapsed().as_millis() as i64;

                                // Record span result based on success/error
                                let span = cx.span();

                                span.set_attribute(opentelemetry::KeyValue::new(
                                    "component.execution_ms",
                                    execution_duration_ms,
                                ));
                                for attribute in span_payload_attributes(
                                    &span_payload_capture,
                                    "output",
                                    &py_response.output_data,
                                ) {
                                    span.set_attribute(attribute);
                                }

                                if is_cancelled_response(&py_response.event_type) {
                                    // The run was cancelled or another attempt
                                    // holds it: its outcome is settled elsewhere,
                                    // and the worker logged run.cancelled or
                                    // run.superseded. Not a failure of the
                                    // function, so the span carries no error.
                                    span.set_attribute(opentelemetry::KeyValue::new(
                                        "function.status",
                                        "cancelled",
                                    ));
                                } else if py_response.success {
                                    span.set_attribute(opentelemetry::KeyValue::new(
                                        "function.status",
                                        "success",
                                    ));
                                    span.set_attribute(opentelemetry::KeyValue::new(
                                        "function.output_size",
                                        py_response.output_data.len() as i64,
                                    ));
                                    span.set_status(opentelemetry::trace::Status::Ok);
                                } else {
                                    let error_msg = py_response
                                        .error_message
                                        .as_deref()
                                        .unwrap_or("Unknown error");
                                    span.set_attribute(opentelemetry::KeyValue::new(
                                        "function.status",
                                        "error",
                                    ));
                                    span.set_attribute(opentelemetry::KeyValue::new(
                                        "function.error",
                                        error_msg.to_string(),
                                    ));

                                    // Add stack trace if available from metadata
                                    if let Some(stack_trace) =
                                        py_response.metadata.get("stack_trace")
                                    {
                                        span.set_attribute(opentelemetry::KeyValue::new(
                                            "exception.stacktrace",
                                            stack_trace.clone(),
                                        ));
                                    }
                                    if let Some(error_type) = py_response.metadata.get("error_type")
                                    {
                                        span.set_attribute(opentelemetry::KeyValue::new(
                                            "exception.type",
                                            error_type.clone(),
                                        ));
                                    }

                                    span.set_status(opentelemetry::trace::Status::error(
                                        error_msg.to_string(),
                                    ));
                                }

                                // Convert back to Rust types
                                let rust_response: DispatchComponentResponse = py_response.into();

                                // Create ServiceMessage
                                let service_message = ServiceMessage {
                                        worker_id: worker_id.clone(),
                                        metadata: std::collections::HashMap::new(),
                                        message_type: Some(
                                            agnt5_sdk_core::pb::service_message::MessageType::FunctionResponse(rust_response)
                                        ),
                                    };

                                Ok(Some(service_message))
                            }
                            Err(e) => {
                                let err_msg = format!("Failed to extract Python response: {}", e);
                                log::error!("{}", err_msg);
                                let span = cx.span();
                                span.set_attribute(opentelemetry::KeyValue::new(
                                    "function.status",
                                    "error",
                                ));
                                span.set_attribute(opentelemetry::KeyValue::new(
                                    "function.error",
                                    err_msg.clone(),
                                ));
                                span.set_status(opentelemetry::trace::Status::error(
                                    err_msg.clone(),
                                ));
                                Err(agnt5_sdk_core::error::SdkError::Other(anyhow::anyhow!(
                                    err_msg
                                )))
                            }
                        }
                    },
                )?;

                // Note: Span export to journal has been removed.
                // Spans are no longer persisted. Trace correlation is done via runs.trace_id lookup.
                // This simplifies the architecture and removes unnecessary data from journal_events.

                // Suppress unused variable warnings for fields that were used for span export
                let _ = is_streaming_request;
                let _ = tenant_id_for_journal;
                let _ = execution_start_nano;
                let _ = parent_span_id_for_journal;
                let _ = component_name;

                // Span will be automatically ended when _span_guard is dropped
                // This ensures proper span lifecycle management

                Ok(result)
            }
            Some(runtime_message::MessageData::RegisterServiceResponse(_)) => {
                log::debug!(
                    "Ignoring RegisterServiceResponse message (type: {})",
                    runtime_message.message_type as i32
                );
                Ok(None)
            }
            Some(runtime_message::MessageData::GetComponents(_)) => {
                log::debug!(
                    "Ignoring GetComponents message (type: {})",
                    runtime_message.message_type as i32
                );
                Ok(None)
            }
            Some(runtime_message::MessageData::RuntimeServiceResponse(response)) => {
                // Route to EntityStateManager
                {
                    let manager_guard = entity_state_manager_arc.lock().await;
                    if let Some(ref manager) = *manager_guard {
                        log::debug!(
                            "Routing RuntimeServiceResponse to EntityStateManager (request_id: {})",
                            response.request_id
                        );
                        manager.handle_response(response).await;
                    } else {
                        log::debug!(
                            "Received RuntimeServiceResponse but no EntityStateManager configured (request_id: {})",
                            response.request_id
                        );
                    }
                }
                Ok(None)
            }
            Some(runtime_message::MessageData::HealthResponse(_)) => Ok(None),
            Some(runtime_message::MessageData::CancelExecution(_)) => {
                log::debug!(
                    "Ignoring CancelExecution message (type: {})",
                    runtime_message.message_type as i32
                );
                Ok(None)
            }
            Some(runtime_message::MessageData::CoordinatorDraining(_)) => {
                // CoordinatorDraining is handled by the SDK core dispatch loop
                // before messages are queued to the Python handler. Keep this
                // arm for exhaustiveness if a future path routes it here.
                log::debug!(
                    "Ignoring CoordinatorDraining message (type: {})",
                    runtime_message.message_type as i32
                );
                Ok(None)
            }
            Some(runtime_message::MessageData::CheckpointAck(_)) => {
                // CheckpointAck messages are handled in the Rust core dispatch loop
                // and should not reach here. Log if they do.
                log::warn!(
                    "Unexpected CheckpointAck message reached Python handler (type: {})",
                    runtime_message.message_type as i32
                );
                Ok(None)
            }
            None => {
                log::debug!(
                    "Ignoring message with no data (type: {})",
                    runtime_message.message_type as i32
                );
                Ok(None)
            }
        }
    }
}

/// A reported lag as a `Duration`. Anything not a number reads as no lag;
/// a huge or infinite delay reads as an hour, far past any limit, so it
/// never panics converting.
fn lag_duration(seconds: f64) -> std::time::Duration {
    if seconds.is_nan() {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::from_secs_f64(seconds.clamp(0.0, 3600.0))
}

#[cfg(test)]
mod lag_duration_tests {
    use super::lag_duration;
    use std::time::Duration;

    #[test]
    fn a_reported_lag_converts_without_panicking() {
        assert_eq!(lag_duration(0.05), Duration::from_millis(50));
        assert_eq!(lag_duration(-1.0), Duration::ZERO);
        assert_eq!(lag_duration(f64::NAN), Duration::ZERO);
        assert_eq!(lag_duration(f64::INFINITY), Duration::from_secs(3600));
        assert_eq!(lag_duration(1e30), Duration::from_secs(3600));
    }
}
