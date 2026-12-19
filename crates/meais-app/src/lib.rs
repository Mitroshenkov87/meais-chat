#![forbid(unsafe_code)]

pub mod icons;
pub mod shell;
pub mod state;
pub mod theme;
pub mod views;

pub use shell::MeaisApp;
pub use state::{AppState, Overlay, StudioTab};
