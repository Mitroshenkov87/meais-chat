#![forbid(unsafe_code)]

pub mod commands;
pub mod control;
pub mod i18n;
pub mod icons;
pub mod job_runtime;
pub mod jobs;
pub mod python_setup;
pub mod session;
pub mod setup_wizard;
pub mod shell;
pub mod shortcuts;
pub mod state;
pub mod theme;
pub mod ui;
pub mod views;

pub use shell::MeaisApp;
pub use state::{AppState, Overlay, StudioTab};
