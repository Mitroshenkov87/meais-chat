use eframe::egui;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, RichText, Stroke, Vec2};

use crate::i18n::Language;
use crate::theme::{TEXT_PRIMARY, TEXT_SECONDARY};

pub const APP_NAME: &str = "MEAIS Chat";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const COPYRIGHT: &str = "Copyright (c) 2026 Aleksandr Mitroshenkov";
pub const LICENSE_NAME: &str = "Apache 2.0-NC";
pub const NO_CLAUDE_URL: &str = "https://no-claude.com/";
pub const REPOSITORY_URL: &str = "https://github.com/Mitroshenkov87/meais-chat";
pub const DECLAUDED_URL: &str = "https://github.com/delip/declauded";
pub const BADGE_VIEWBOX: Vec2 = Vec2::new(94.0, 20.0);
pub const BADGE_SCALE: f32 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AboutMetadata {
    pub app_name: &'static str,
    pub version: &'static str,
    pub copyright: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    pub repository_url: &'static str,
    pub badge_url: &'static str,
}

pub fn metadata() -> AboutMetadata {
    AboutMetadata {
        app_name: APP_NAME,
        version: APP_VERSION,
        copyright: COPYRIGHT,
        license: LICENSE_NAME,
        license_url: NO_CLAUDE_URL,
        repository_url: REPOSITORY_URL,
        badge_url: DECLAUDED_URL,
    }
}

pub fn show(ui: &mut egui::Ui, language: Language) {
    let meta = metadata();
    let tr = |text| crate::i18n::t(language, text);
    ui.label(
        RichText::new(meta.app_name)
            .size(22.0)
            .strong()
            .color(TEXT_PRIMARY),
    );
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(tr("Version"));
        ui.label(RichText::new(meta.version).monospace());
    });
    ui.label(RichText::new(meta.copyright).color(TEXT_SECONDARY));
    ui.horizontal(|ui| {
        ui.label(tr("License"));
        ui.hyperlink_to(RichText::new(meta.license).strong(), meta.license_url);
        ui.label(
            RichText::new(meta.license_url)
                .small()
                .color(TEXT_SECONDARY),
        );
    });
    ui.horizontal(|ui| {
        ui.label(tr("Repository"));
        ui.hyperlink_to(meta.repository_url, meta.repository_url);
    });
    ui.add_space(16.0);
    ui.separator();
    ui.add_space(12.0);
    declauded_badge(ui, meta.badge_url);
}

pub fn declauded_badge(ui: &mut egui::Ui, url: &str) -> egui::Response {
    let size = BADGE_VIEWBOX * BADGE_SCALE;
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    paint_declauded_badge(ui.painter(), rect);
    let response = response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(url);
    if response.clicked() {
        ui.ctx().open_url(egui::OpenUrl::new_tab(url));
    }
    response
}

pub fn paint_declauded_badge(painter: &egui::Painter, rect: egui::Rect) {
    const GOLD: Color32 = Color32::from_rgb(0xf0, 0xb4, 0x29);
    const DARK: Color32 = Color32::from_rgb(0x24, 0x29, 0x2f);
    const INK: Color32 = Color32::from_rgb(0x0d, 0x11, 0x17);
    const RAYS: [((f32, f32), (f32, f32)); 11] = [
        ((12.12, 9.01), (12.60, 5.04)),
        ((12.64, 9.23), (14.74, 6.69)),
        ((12.95, 9.70), (16.67, 8.51)),
        ((12.97, 10.26), (16.06, 11.09)),
        ((12.67, 10.74), (15.36, 13.70)),
        ((12.16, 10.99), (12.73, 14.34)),
        ((11.61, 10.92), (10.11, 14.41)),
        ((11.17, 10.56), (8.52, 12.35)),
        ((11.00, 10.02), (7.00, 10.11)),
        ((11.15, 9.48), (8.33, 7.76)),
        ((11.56, 9.10), (9.86, 5.59)),
    ];

    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    let scale = rect.width() / BADGE_VIEWBOX.x;
    let point = |x: f32, y: f32| Pos2::new(rect.left() + x * scale, rect.top() + y * scale);
    let radius = (3.0 * scale).round() as u8;

    painter.rect_filled(rect, CornerRadius::same(radius), DARK);
    let left_rect =
        egui::Rect::from_min_max(rect.min, Pos2::new(point(24.0, 0.0).x, rect.bottom()));
    painter.rect_filled(
        left_rect,
        CornerRadius {
            nw: radius,
            ne: 0,
            sw: radius,
            se: 0,
        },
        GOLD,
    );

    for ((x1, y1), (x2, y2)) in RAYS {
        painter.line_segment(
            [point(x1, y1), point(x2, y2)],
            Stroke::new(1.25 * scale, INK),
        );
    }
    painter.circle_stroke(
        point(12.0, 10.0),
        7.60 * scale,
        Stroke::new(1.50 * scale, INK),
    );

    let slash = [point(6.70, 15.30), point(17.30, 4.70)];
    painter.line_segment(slash, Stroke::new(3.60 * scale, GOLD));
    painter.line_segment(slash, Stroke::new(1.60 * scale, INK));

    painter.text(
        point(59.0, 10.0),
        Align2::CENTER_CENTER,
        "declauded",
        FontId::proportional(11.0 * scale),
        Color32::WHITE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i18n::t;
    use crate::state::{AppState, Overlay};

    #[test]
    fn about_metadata_matches_package_license_and_links() {
        let meta = metadata();
        assert_eq!(meta.app_name, "MEAIS Chat");
        assert_eq!(meta.version, env!("CARGO_PKG_VERSION"));
        assert_eq!(meta.copyright, "Copyright (c) 2026 Aleksandr Mitroshenkov");
        assert_eq!(meta.license, "Apache 2.0-NC");
        assert_eq!(meta.license_url, "https://no-claude.com/");
        assert_eq!(
            meta.repository_url,
            "https://github.com/Mitroshenkov87/meais-chat"
        );
        assert_eq!(meta.badge_url, "https://github.com/delip/declauded");
        assert!(!meta.version.is_empty());
        assert_eq!(BADGE_VIEWBOX.x / BADGE_VIEWBOX.y, 94.0 / 20.0);
    }

    #[test]
    fn about_overlay_toggles_and_localizes() {
        let directory = tempfile::tempdir().expect("temp dir");
        let paths = meais_core::MeaisPaths::from_home(directory.path());
        let mut state = AppState::new(paths);
        state.close_overlay();
        assert_eq!(state.overlay, None);
        state.toggle_overlay(Overlay::About);
        assert_eq!(state.overlay, Some(Overlay::About));
        state.toggle_overlay(Overlay::Settings);
        assert_eq!(state.overlay, Some(Overlay::Settings));
        state.toggle_overlay(Overlay::About);
        assert_eq!(state.overlay, Some(Overlay::About));
        state.close_overlay();
        assert_eq!(state.overlay, None);

        assert_eq!(t(Language::English, "About"), "About");
        assert_eq!(t(Language::Russian, "About"), "О программе");
        assert_eq!(t(Language::Russian, "Version"), "Версия");
        assert_eq!(t(Language::Russian, "Repository"), "Репозиторий");
    }
}
