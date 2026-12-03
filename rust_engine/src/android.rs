//! Android entry point (built as a `cdylib` with `cargo apk` / `xbuild`).

use winit::event_loop::EventLoop;
use winit::platform::android::EventLoopBuilderExtAndroid;
use winit::platform::android::activity::AndroidApp;

use crate::app::{AppConfig, run_with_event_loop};

/// Called by the `android-activity` glue when the activity starts.
#[allow(unsafe_code)] // `no_mangle` is required for the native activity entry point.
#[unsafe(no_mangle)]
fn android_main(app: AndroidApp) {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info));
    let event_loop = match EventLoop::builder().with_android_app(app).build() {
        Ok(l) => l,
        Err(e) => {
            log::error!("cannot create the event loop: {e}");
            return;
        }
    };
    if let Err(e) = run_with_event_loop(event_loop, AppConfig::mobile()) {
        log::error!("{e}");
    }
}
