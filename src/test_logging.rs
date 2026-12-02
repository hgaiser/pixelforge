//! Logging for the crate's device tests.

use ash::vk;

/// Route the validation layer's messages to the test output, as
/// `tests/common` does. Every device test in the crate calls it, so the first
/// test to run does not decide the filter for the others.
///
/// It also keeps the Vulkan driver loaded, as `tests/common` does: the crate's
/// device tests build more contexts than the NVIDIA driver can be loaded in
/// one process (about 26 times).
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        keep_driver_loaded();
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_test_writer()
            .try_init();
    });
}

/// Hold the driver's libraries for the life of the test process with one
/// instance that is never destroyed. The loader would otherwise unload the
/// driver with each test's last instance.
fn keep_driver_loaded() {
    let Ok(entry) = (unsafe { ash::Entry::load() }) else {
        return;
    };
    let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    // The instance is never destroyed, and the entry must not unload the
    // loader under it.
    if unsafe { entry.create_instance(&create_info, None) }.is_ok() {
        std::mem::forget(entry);
    }
}
