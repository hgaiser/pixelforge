//! Logging for the crate's device tests.

/// Route the validation layer's messages to the test output, as
/// `tests/common` does. Every device test in the crate calls it, so the first
/// test to run does not decide the filter for the others.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_test_writer()
            .try_init();
    });
}
