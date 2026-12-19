use egui::{Color32, Context, Rounding, FontId, Frame, Margin, RichText, Stroke, Ui, Visuals};
use meais_core::theme::{ColorRgba, SpacingScale, ThemeMode, ThemeTokens, TypographyScale};

pub const CANVAS: Color32 = Color32::from_rgb(11, 19, 38);
pub const PANEL: Color32 = Color32::from_rgb(20, 35, 66);
pub const ELEVATED: Color32 = Color32::from_rgb(28, 46, 82);
pub const BORDER: Color32 = Color32::from_rgb(36, 58, 102);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 244, 255);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(159, 178, 212);
pub const CYAN: Color32 = Color32::from_rgb(76, 201, 255);
pub const GOLD: Color32 = Color32::from_rgb(235, 185, 98);
pub const SUCCESS: Color32 = Color32::from_rgb(72, 199, 142);
pub const WARNING: Color32 = Color32::from_rgb(240, 174, 78);
pub const ERROR: Color32 = Color32::from_rgb(255, 111, 105);

pub fn apply_orb_core_theme(ctx: &Context) {
    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = CANVAS;
    visuals.window_fill = PANEL;
    visuals.extreme_bg_color = CANVAS;
    visuals.faint_bg_color = ELEVATED;
    visuals.code_bg_color = Color32::from_rgb(9, 17, 34);
    visuals.hyperlink_color = CYAN;
    visuals.warn_fg_color = WARNING;
    visuals.error_fg_color = ERROR;
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(76, 201, 255, 62);
    visuals.selection.stroke = Stroke::new(1.0, CYAN);
    visuals.window_stroke = Stroke::new(1.0, BORDER);
    visuals.window_rounding = Rounding::same(12.0);

    visuals.widgets.noninteractive.bg_fill = PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    visuals.widgets.noninteractive.rounding = Rounding::same(8.0);

    visuals.widgets.inactive.bg_fill = PANEL;
    visuals.widgets.inactive.weak_bg_fill = PANEL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.rounding = Rounding::same(8.0);

    visuals.widgets.hovered.bg_fill = ELEVATED;
    visuals.widgets.hovered.weak_bg_fill = ELEVATED;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2, TEXT_PRIMARY);
    visuals.widgets.hovered.rounding = Rounding::same(8.0);

    visuals.widgets.active.bg_fill = ELEVATED;
    visuals.widgets.active.weak_bg_fill = ELEVATED;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, GOLD);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, TEXT_PRIMARY);
    visuals.widgets.active.rounding = Rounding::same(8.0);

    visuals.widgets.open.bg_fill = ELEVATED;
    visuals.widgets.open.weak_bg_fill = ELEVATED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, CYAN);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.open.rounding = Rounding::same(8.0);

    let mut style = (*ctx.style()).clone();
    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(10.0, 10.0);
    style.spacing.button_padding = egui::vec2(12.0, 8.0);
    style.spacing.indent = 20.0;
    style.spacing.scroll.bar_width = 9.0;
    style.spacing.scroll.handle_min_length = 28.0;
    style.spacing.menu_margin = Margin::same(8.0);
    style.spacing.window_margin = Margin::same(16.0);
    style.text_styles.insert(egui::TextStyle::Small, FontId::proportional(12.0));
    style.text_styles.insert(egui::TextStyle::Body, FontId::proportional(14.0));
    style.text_styles.insert(egui::TextStyle::Button, FontId::proportional(14.0));
    style.text_styles.insert(egui::TextStyle::Heading, FontId::proportional(23.0));
    style.text_styles.insert(egui::TextStyle::Monospace, FontId::monospace(13.0));
    ctx.set_style(style);
}

pub fn orb_core_tokens() -> ThemeTokens {
    ThemeTokens {
        mode: ThemeMode::Dark,
        background: rgba(CANVAS),
        surface: rgba(PANEL),
        surface_raised: rgba(ELEVATED),
        text_primary: rgba(TEXT_PRIMARY),
        text_secondary: rgba(TEXT_SECONDARY),
        accent: rgba(CYAN),
        accent_hover: rgba(Color32::from_rgb(118, 216, 255)),
        border: rgba(BORDER),
        success: rgba(SUCCESS),
        warning: rgba(WARNING),
        error: rgba(ERROR),
        selection: ColorRgba::new(76.0 / 255.0, 201.0 / 255.0, 1.0, 0.24),
        spacing: SpacingScale::default(),
        typography: TypographyScale::default(),
    }
}

fn rgba(color: Color32) -> ColorRgba {
    ColorRgba::new(
        f32::from(color.r()) / 255.0,
        f32::from(color.g()) / 255.0,
        f32::from(color.b()) / 255.0,
        f32::from(color.a()) / 255.0,
    )
}

pub fn card_frame() -> Frame {
    Frame::none()
        .fill(PANEL)
        .stroke(Stroke::new(1.0, BORDER))
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::same(14.0))
}

pub fn section_header(ui: &mut Ui, title: &str, subtitle: Option<&str>) {
    ui.vertical(|ui| {
        ui.label(RichText::new(title).size(18.0).strong().color(TEXT_PRIMARY));
        if let Some(subtitle) = subtitle {
            ui.label(RichText::new(subtitle).size(12.0).color(TEXT_SECONDARY));
        }
    });
}

pub fn gold_badge(ui: &mut Ui, text: impl Into<String>) -> egui::Response {
    badge(ui, text.into(), GOLD)
}

pub fn cyan_pill(ui: &mut Ui, text: impl Into<String>) -> egui::Response {
    badge(ui, text.into(), CYAN)
}

fn badge(ui: &mut Ui, text: String, color: Color32) -> egui::Response {
    Frame::none()
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, color.gamma_multiply(0.65)))
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::symmetric(8.0, 3.0))
        .show(ui, |ui| ui.label(RichText::new(text).size(11.0).strong().color(color)))
        .inner
}

pub fn status_dot(ui: &mut Ui, color: Color32, label: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 3.5, color);
        ui.label(RichText::new(label).size(12.0).color(TEXT_SECONDARY));
    });
}

pub fn secondary(text: impl Into<String>) -> RichText {
    RichText::new(text).color(TEXT_SECONDARY)
}
