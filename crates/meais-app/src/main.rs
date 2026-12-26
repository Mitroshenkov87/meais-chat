#![forbid(unsafe_code)]

use meais_app::{icons::load_window_icon, MeaisApp};
use meais_core::MeaisPaths;
use tracing_subscriber::EnvFilter;

#[cfg(windows)]
fn default_renderer() -> eframe::Renderer {
    eframe::Renderer::Glow
}

#[cfg(not(windows))]
fn default_renderer() -> eframe::Renderer {
    eframe::Renderer::default()
}

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("meais=info")),
        )
        .with_target(false)
        .try_init()
        .ok();
    meais_core::cleanup::spawn_orphan_sweep();

    let paths = MeaisPaths::resolve().unwrap_or_else(|error| {
        eprintln!("Unable to resolve MEAIS paths: {error}");
        std::process::exit(2);
    });
    paths.ensure_dirs().unwrap_or_else(|error| {
        eprintln!("Unable to initialize MEAIS directories: {error}");
        std::process::exit(2);
    });

    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title("MEAIS Chat")
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([1100.0, 700.0]);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        renderer: default_renderer(),
        ..Default::default()
    };
    eframe::run_native(
        "MEAIS Chat",
        options,
        Box::new(move |creation| Ok(Box::new(MeaisApp::new(creation, paths.clone())?))),
    )
}
