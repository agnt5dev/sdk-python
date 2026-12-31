//! Python bridge to the credential broker's address and this worker's token.
//!
//! For `ctx.http` alone. The token stays between this module and the
//! transport that sends it, and never reaches the developer's code.

use agnt5_sdk_core::credential_broker;
use pyo3::exceptions::PyConnectionError;
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;

/// The broker's base URL, or `None` where this process has no worker
/// credential to show it.
#[pyfunction]
pub fn credential_broker_base_url() -> Option<String> {
    credential_broker::base_url()
}

/// The signed proof that this worker holds the run, or `None` for a run that
/// acts for nobody. For the transport alone, like the token.
#[pyfunction]
pub fn credential_broker_run_lease(run_id: &str) -> Option<String> {
    credential_broker::run_lease(run_id)
}

/// The broker's base URL and the worker's current token, or `None` as above.
/// Raises `ConnectionError` while the token isn't available yet.
#[pyfunction]
pub fn credential_broker_access(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    future_into_py(py, async move {
        credential_broker::access()
            .await
            .map(|access| access.map(|access| (access.base_url, access.token)))
            .map_err(|error| PyConnectionError::new_err(error.to_string()))
    })
}
