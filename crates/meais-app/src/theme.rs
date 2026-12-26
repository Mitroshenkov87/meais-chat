use std::path::PathBuf;
use std::sync::Arc;

use ab_glyph::{Font, FontArc};
use egui::{
    Button, Color32, Context, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame,
    Margin, Response, RichText, Stroke, Ui, Visuals,
};
use meais_core::theme::{ColorRgba, SpacingScale, ThemeMode, ThemeTokens, TypographyScale};

pub const CANVAS: Color32 = Color32::from_rgb(11, 11, 12);
pub const PANEL: Color32 = Color32::from_rgb(20, 20, 22);
pub const ELEVATED: Color32 = Color32::from_rgb(29, 29, 32);
pub const BORDER: Color32 = Color32::from_rgb(44, 44, 48);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(245, 240, 229);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(202, 196, 184);
pub const TEXT_DISABLED: Color32 = Color32::from_rgb(182, 177, 167);
pub const HONEY: Color32 = Color32::from_rgb(255, 182, 39);
pub const HONEY_HOVER: Color32 = Color32::from_rgb(255, 209, 102);
pub const DEEP_HONEY: Color32 = Color32::from_rgb(201, 138, 18);
pub const SUCCESS: Color32 = Color32::from_rgb(121, 201, 139);
pub const WARNING: Color32 = Color32::from_rgb(240, 179, 91);
pub const ERROR: Color32 = Color32::from_rgb(242, 139, 130);
pub const HOVER_FILL: Color32 = Color32::from_rgb(39, 37, 32);

pub const PAGE_TITLE_SIZE: f32 = 20.0;
pub const SECTION_SIZE: f32 = 16.0;
pub const BODY_SIZE: f32 = 14.0;
pub const CAPTION_SIZE: f32 = 12.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeRole {
    PageTitle,
    Section,
    Body,
    Caption,
}

impl TypeRole {
    pub fn size(self) -> f32 {
        match self {
            Self::PageTitle => PAGE_TITLE_SIZE,
            Self::Section => SECTION_SIZE,
            Self::Body => BODY_SIZE,
            Self::Caption => CAPTION_SIZE,
        }
    }

    pub fn rich_text(self, text: impl Into<String>) -> RichText {
        RichText::new(text.into()).size(self.size())
    }

    pub fn text(self, text: impl Into<String>) -> RichText {
        let text = self.rich_text(text).color(TEXT_PRIMARY);
        match self {
            Self::PageTitle | Self::Section => text.strong(),
            Self::Body | Self::Caption => text,
        }
    }
}

pub const SPACE_1: f32 = 4.0;
pub const SPACE_2: f32 = 8.0;
pub const SPACE_3: f32 = 12.0;
pub const SPACE_4: f32 = 16.0;
pub const SPACE_6: f32 = 24.0;
pub const SPACE_8: f32 = 32.0;
pub const CONTROL_HEIGHT: f32 = 32.0;
pub const SIDEBAR_ROW_HEIGHT: f32 = 44.0;
pub const SIDEBAR_WIDTH: f32 = 256.0;
pub const SIDEBAR_COLLAPSED_WIDTH: f32 = 64.0;
pub const RIGHT_PANEL_WIDTH: f32 = 344.0;
pub const RIGHT_PANEL_MIN_WIDTH: f32 = 280.0;
pub const RIGHT_PANEL_MAX_WIDTH: f32 = 440.0;
pub const RIGHT_PANEL_COLLAPSED_WIDTH: f32 = 56.0;
pub const RADIUS_SMALL: f32 = 4.0;
pub const RADIUS: f32 = 8.0;

pub fn apply_theme(ctx: &Context) {
    install_cyrillic_fallback(ctx);
    ctx.set_theme(egui::Theme::Dark);
    let style = graphite_style();
    ctx.set_style_of(egui::Theme::Dark, style.clone());
    ctx.set_style_of(egui::Theme::Light, style);
}

fn install_cyrillic_fallback(ctx: &Context) {
    let mut definitions = FontDefinitions::default();
    let missing = [FontFamily::Proportional, FontFamily::Monospace]
        .into_iter()
        .filter(|family| !family_has_cyrillic(&definitions, family))
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return;
    }
    let Some(bytes) = read_cyrillic_system_font() else {
        return;
    };
    let name = "meais-cyrillic-fallback".to_owned();
    definitions
        .font_data
        .insert(name.clone(), Arc::new(FontData::from_owned(bytes)));
    for family in missing {
        definitions
            .families
            .entry(family)
            .or_default()
            .push(name.clone());
    }
    ctx.set_fonts(definitions);
}

fn family_has_cyrillic(definitions: &FontDefinitions, family: &FontFamily) -> bool {
    definitions
        .families
        .get(family)
        .into_iter()
        .flatten()
        .filter_map(|name| definitions.font_data.get(name))
        .any(|data| font_has_cyrillic(data.font.as_ref().as_ref()))
}

fn font_has_cyrillic(bytes: &[u8]) -> bool {
    FontArc::try_from_vec(bytes.to_vec()).is_ok_and(|font| {
        ['Я', 'я', 'Ж', 'ж']
            .into_iter()
            .all(|character| font.glyph_id(character).0 != 0)
    })
}

fn read_cyrillic_system_font() -> Option<Vec<u8>> {
    cyrillic_font_candidates().into_iter().find_map(|path| {
        std::fs::read(path)
            .ok()
            .filter(|bytes| font_has_cyrillic(bytes))
    })
}

#[cfg(target_os = "linux")]
fn cyrillic_font_candidates() -> Vec<PathBuf> {
    [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/local/share/fonts/DejaVuSans.ttf",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect()
}

#[cfg(windows)]
fn cyrillic_font_candidates() -> Vec<PathBuf> {
    let windows = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let fonts = windows.join("Fonts");
    ["segoeui.ttf", "arial.ttf"]
        .into_iter()
        .map(|name| fonts.join(name))
        .collect()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn cyrillic_font_candidates() -> Vec<PathBuf> {
    Vec::new()
}

fn graphite_style() -> egui::Style {
    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.weak_text_color = Some(TEXT_SECONDARY);
    // Keep disabled controls readable against graphite instead of fading their text toward it.
    visuals.disabled_alpha = 1.0;
    visuals.panel_fill = CANVAS;
    visuals.window_fill = PANEL;
    visuals.extreme_bg_color = CANVAS;
    visuals.faint_bg_color = ELEVATED;
    visuals.code.bg_color = CANVAS;
    visuals.hyperlink_color = HONEY;
    visuals.warn_fg_color = WARNING;
    visuals.error_fg_color = ERROR;
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(201, 138, 18, 112);
    visuals.selection.stroke = Stroke::new(1.0_f32, HONEY);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.window_corner_radius = CornerRadius::same(RADIUS as u8);

    visuals.widgets.noninteractive.bg_fill = PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(RADIUS as u8);

    visuals.widgets.inactive.bg_fill = ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(RADIUS as u8);

    visuals.widgets.hovered.bg_fill = HOVER_FILL;
    visuals.widgets.hovered.weak_bg_fill = HOVER_FILL;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, HONEY);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, HONEY_HOVER);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(RADIUS as u8);

    visuals.widgets.active.bg_fill = DEEP_HONEY;
    visuals.widgets.active.weak_bg_fill = DEEP_HONEY;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, HONEY_HOVER);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, CANVAS);
    visuals.widgets.active.corner_radius = CornerRadius::same(RADIUS as u8);

    visuals.widgets.open.bg_fill = ELEVATED;
    visuals.widgets.open.weak_bg_fill = ELEVATED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, HONEY);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(RADIUS as u8);

    let mut style = egui::Style {
        visuals,
        ..egui::Style::default()
    };
    style.spacing.item_spacing = egui::vec2(SPACE_2, SPACE_2);
    style.spacing.button_padding = egui::vec2(SPACE_3, SPACE_2);
    style.spacing.interact_size = egui::vec2(40.0, CONTROL_HEIGHT);
    style.spacing.indent = SPACE_4;
    style.spacing.scroll.bar_width = SPACE_2;
    style.spacing.scroll.handle_min_length = SPACE_8;
    style.spacing.menu_margin = Margin::same(SPACE_2 as i8);
    style.spacing.window_margin = Margin::same(SPACE_4 as i8);
    style
        .text_styles
        .insert(egui::TextStyle::Small, FontId::proportional(CAPTION_SIZE));
    style
        .text_styles
        .insert(egui::TextStyle::Body, FontId::proportional(BODY_SIZE));
    style
        .text_styles
        .insert(egui::TextStyle::Button, FontId::proportional(BODY_SIZE));
    style.text_styles.insert(
        egui::TextStyle::Heading,
        FontId::proportional(PAGE_TITLE_SIZE),
    );
    style
        .text_styles
        .insert(egui::TextStyle::Monospace, FontId::monospace(13.0));
    style
}

pub fn graphite_tokens() -> ThemeTokens {
    ThemeTokens {
        mode: ThemeMode::Dark,
        background: rgba(CANVAS),
        surface: rgba(PANEL),
        surface_raised: rgba(ELEVATED),
        text_primary: rgba(TEXT_PRIMARY),
        text_secondary: rgba(TEXT_SECONDARY),
        accent: rgba(HONEY),
        accent_hover: rgba(HONEY_HOVER),
        border: rgba(BORDER),
        success: rgba(SUCCESS),
        warning: rgba(WARNING),
        error: rgba(ERROR),
        selection: ColorRgba::new(201.0 / 255.0, 138.0 / 255.0, 18.0 / 255.0, 0.44),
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
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(RADIUS as u8))
        .inner_margin(Margin::same(SPACE_4 as i8))
}

pub fn show_card(ui: &mut Ui, contents: impl FnOnce(&mut Ui)) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        contents(ui);
    });
}

pub fn nested_panel_frame() -> Frame {
    Frame::new()
        .fill(PANEL)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .inner_margin(Margin::same(SPACE_3 as i8))
}

pub fn page_header(ui: &mut Ui, title: &str, subtitle: Option<&str>) {
    ui.vertical(|ui| {
        ui.label(TypeRole::PageTitle.text(title));
        if let Some(subtitle) = subtitle {
            ui.label(TypeRole::Caption.rich_text(subtitle).color(TEXT_SECONDARY));
        }
        ui.add_space(SPACE_2);
    });
}

pub fn section_header(ui: &mut Ui, title: &str, subtitle: Option<&str>) {
    ui.vertical(|ui| {
        ui.label(TypeRole::Section.text(title));
        if let Some(subtitle) = subtitle {
            ui.label(TypeRole::Caption.rich_text(subtitle).color(TEXT_SECONDARY));
        }
        ui.add_space(SPACE_1);
    });
}

pub fn primary_button(ui: &mut Ui, text: impl Into<RichText>) -> Response {
    let text = text.into();
    if ui.is_enabled() {
        ui.add(
            Button::new(text.color(CANVAS).strong())
                .fill(HONEY)
                .stroke(Stroke::new(1.0_f32, HONEY_HOVER))
                .min_size(egui::vec2(40.0, CONTROL_HEIGHT)),
        )
    } else {
        ui.add(
            Button::new(text.color(TEXT_DISABLED).strong())
                .fill(ELEVATED)
                .stroke(Stroke::new(1.0_f32, BORDER))
                .min_size(egui::vec2(40.0, CONTROL_HEIGHT)),
        )
    }
}

pub fn secondary_button(ui: &mut Ui, text: impl Into<RichText>) -> Response {
    ui.add(
        Button::new(text.into().color(TEXT_PRIMARY))
            .fill(ELEVATED)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .min_size(egui::vec2(40.0, CONTROL_HEIGHT)),
    )
}

pub fn pill(ui: &mut Ui, text: impl Into<String>) -> Response {
    Frame::new()
        .fill(DEEP_HONEY.gamma_multiply(0.20))
        .stroke(Stroke::new(1.0_f32, DEEP_HONEY))
        .corner_radius(CornerRadius::same(RADIUS as u8))
        .inner_margin(Margin::symmetric(SPACE_2 as i8, SPACE_1 as i8))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text.into())
                    .size(11.0)
                    .strong()
                    .color(HONEY_HOVER),
            )
        })
        .inner
}

pub fn status_dot(ui: &mut Ui, color: Color32, label: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(SPACE_2, SPACE_2), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 3.0, color);
        ui.label(RichText::new(label).size(12.0).color(TEXT_SECONDARY));
    });
}

pub fn secondary(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(TEXT_SECONDARY)
}

pub fn paint_focus_ring(ctx: &Context) {
    let Some(id) = ctx.memory(|memory| memory.focused()) else {
        return;
    };
    let Some(response) = ctx
        .read_response(id)
        .filter(|response| response.has_focus())
    else {
        return;
    };
    ctx.layer_painter(response.layer_id).rect_stroke(
        response.rect.expand(2.0),
        RADIUS + 2.0,
        Stroke::new(2.0, HONEY),
        egui::StrokeKind::Middle,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bundled_font_family_contains_cyrillic_glyphs() {
        let definitions = FontDefinitions::default();
        assert!(family_has_cyrillic(&definitions, &FontFamily::Proportional));
        assert!(family_has_cyrillic(&definitions, &FontFamily::Monospace));
    }

    fn relative_luminance(color: Color32) -> f32 {
        let channel = |value: u8| {
            let c = f32::from(value) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(color.r()) + 0.7152 * channel(color.g()) + 0.0722 * channel(color.b())
    }

    fn contrast_ratio(foreground: Color32, background: Color32) -> f32 {
        let a = relative_luminance(foreground);
        let b = relative_luminance(background);
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn text_colors_meet_wcag_aa_on_dark_surfaces() {
        for surface in [CANVAS, PANEL, ELEVATED] {
            assert!(contrast_ratio(TEXT_PRIMARY, surface) >= 4.5);
            assert!(contrast_ratio(TEXT_SECONDARY, surface) >= 4.5);
            assert!(contrast_ratio(TEXT_DISABLED, surface) >= 4.5);
        }
        for status in [SUCCESS, WARNING, ERROR, HONEY, HONEY_HOVER] {
            assert!(contrast_ratio(status, PANEL) >= 4.5);
            assert!(contrast_ratio(status, ELEVATED) >= 4.5);
        }
        assert!(contrast_ratio(CANVAS, HONEY) >= 4.5);
        assert!(contrast_ratio(CANVAS, DEEP_HONEY) >= 4.5);
    }

    #[test]
    fn disabled_widget_text_has_sufficient_contrast() {
        let style = graphite_style();
        assert_eq!(style.visuals.disabled_alpha, 1.0);
        assert!(style.visuals.widgets.noninteractive.fg_stroke.color.r() >= 0x8E);
        for (text, fill) in [
            (
                style.visuals.widgets.noninteractive.fg_stroke.color,
                style.visuals.widgets.noninteractive.bg_fill,
            ),
            (TEXT_DISABLED, ELEVATED),
        ] {
            assert!(contrast_ratio(text, fill) >= 4.5);
        }
    }

    #[test]
    fn system_fallback_is_used_only_with_real_cyrillic_font_data() {
        if let Some(bytes) = read_cyrillic_system_font() {
            assert!(font_has_cyrillic(&bytes));
        }
        assert!(!font_has_cyrillic(b"not a font"));
    }
}
