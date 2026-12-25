use std::f32::consts::{PI, TAU};

use egui::{
    Color32, FontId, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, Ui, Vec2,
};

use crate::theme::{
    BORDER, CANVAS, CONTROL_HEIGHT, ELEVATED, HONEY, HONEY_HOVER, RADIUS, SPACE_1, SPACE_2,
    SPACE_3, TEXT_PRIMARY,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrbIcon {
    AppLogo,
    Chat,
    Books,
    Images,
    LoraStudio,
    Dubbing,
    Viewer,
    Models,
    PanelRight,
    Settings,
    GpuLock,
    Add,
    Refresh,
    Folder,
    Play,
    Stop,
    Send,
    Save,
    Check,
    Search,
    Scan,
    Collapse,
    Expand,
    Close,
    Voice,
    Train,
    Download,
    Rename,
    Delete,
    Branch,
    Info,
    Error,
}

pub fn paint_icon(painter: &Painter, rect: Rect, icon: OrbIcon, active: bool) {
    let primary = if active { HONEY } else { TEXT_PRIMARY };
    let accent = if active { HONEY_HOVER } else { TEXT_PRIMARY };
    paint_icon_tinted(painter, rect, icon, primary, accent);
}

pub fn paint_icon_tinted(
    painter: &Painter,
    rect: Rect,
    icon: OrbIcon,
    primary: Color32,
    accent: Color32,
) {
    let center = rect.center();
    let radius = rect.width().min(rect.height()) * 0.38;
    let stroke = Stroke::new((rect.width() / 18.0).clamp(1.0, 1.6), primary);
    let accent_stroke = Stroke::new(stroke.width, accent);
    let point = |x: f32, y: f32| center + Vec2::new(radius * x, radius * y);

    match icon {
        OrbIcon::AppLogo => {
            painter.circle_stroke(center, radius * 0.82, stroke);
            painter.circle_stroke(center, radius * 0.48, accent_stroke);
            painter.circle_filled(center, radius * 0.20, accent);
            painter.circle_filled(center, radius * 0.10, primary);
            for index in 0..4 {
                let angle = index as f32 * TAU / 4.0 - PI / 4.0;
                let node = center + Vec2::angled(angle) * radius * 0.82;
                painter.circle_filled(
                    node,
                    radius * 0.12,
                    if index % 2 == 0 { primary } else { accent },
                );
            }
        }
        OrbIcon::Chat => {
            let body = Rect::from_center_size(point(0.0, -0.08), Vec2::splat(radius * 1.65));
            painter.rect_stroke(body, RADIUS / 2.0, stroke, StrokeKind::Middle);
            painter.line(
                vec![point(-0.7, 0.68), point(-0.55, 1.0), point(0.05, 0.68)],
                stroke,
            );
            for offset in [-0.42, 0.0, 0.42] {
                painter.circle_filled(point(offset, -0.08), radius * 0.09, accent);
            }
        }
        OrbIcon::Books => {
            let left = Rect::from_min_max(point(-1.0, -0.8), point(-0.08, 0.72));
            let right = Rect::from_min_max(point(0.08, -0.8), point(1.0, 0.72));
            painter.rect_stroke(left, 2.0, stroke, StrokeKind::Middle);
            painter.rect_stroke(right, 2.0, accent_stroke, StrokeKind::Middle);
            painter.line_segment([point(0.0, -0.7), point(0.0, 0.72)], stroke);
            for side in [-1.0, 1.0] {
                painter.line_segment(
                    [point(side * 0.24, -0.42), point(side * 0.78, -0.42)],
                    stroke,
                );
            }
        }
        OrbIcon::Images => {
            let frame = Rect::from_center_size(center, Vec2::splat(radius * 1.8));
            painter.rect_stroke(frame, RADIUS / 2.0, stroke, StrokeKind::Middle);
            painter.circle_stroke(point(0.35, -0.34), radius * 0.18, accent_stroke);
            painter.line(
                vec![
                    point(-0.75, 0.72),
                    point(-0.25, 0.02),
                    point(0.08, 0.28),
                    point(0.42, -0.02),
                    point(0.78, 0.74),
                ],
                accent_stroke,
            );
        }
        OrbIcon::LoraStudio => {
            painter.line(
                vec![
                    point(-0.8, -0.62),
                    point(0.72, -0.62),
                    point(0.42, -0.18),
                    point(0.82, 0.02),
                    point(-0.82, 0.02),
                    point(-0.8, -0.62),
                ],
                stroke,
            );
            painter.line_segment([point(-0.42, 0.08), point(-0.68, 0.72)], accent_stroke);
            painter.line_segment([point(0.38, 0.08), point(0.68, 0.72)], accent_stroke);
            painter.line_segment([point(-0.78, 0.72), point(0.78, 0.72)], accent_stroke);
            painter.circle_filled(point(0.78, -0.82), radius * 0.12, accent);
        }
        OrbIcon::Dubbing => {
            let capsule =
                Rect::from_center_size(point(0.0, -0.18), Vec2::new(radius * 0.78, radius * 1.25));
            painter.rect_stroke(capsule, radius * 0.38, stroke, StrokeKind::Middle);
            painter.line_segment([point(0.0, 0.45), point(0.0, 0.92)], accent_stroke);
            painter.line_segment([point(-0.4, 0.92), point(0.4, 0.92)], accent_stroke);
            for side in [-1.0, 1.0] {
                painter.line_segment(
                    [point(side * 0.78, -0.42), point(side * 0.78, 0.20)],
                    accent_stroke,
                );
            }
        }
        OrbIcon::Viewer => {
            painter.add(Shape::convex_polygon(
                vec![
                    point(-1.0, 0.0),
                    point(-0.45, -0.62),
                    point(0.45, -0.62),
                    point(1.0, 0.0),
                    point(0.45, 0.62),
                    point(-0.45, 0.62),
                ],
                Color32::TRANSPARENT,
                stroke,
            ));
            painter.circle_stroke(center, radius * 0.36, accent_stroke);
            painter.circle_filled(center, radius * 0.13, accent);
        }
        OrbIcon::Models => {
            for (offset, line_stroke) in [(-0.52, stroke), (0.0, accent_stroke), (0.52, stroke)] {
                let y = offset;
                painter.add(Shape::closed_line(
                    vec![
                        point(0.0, y - 0.34),
                        point(0.88, y),
                        point(0.0, y + 0.34),
                        point(-0.88, y),
                    ],
                    line_stroke,
                ));
            }
            painter.line_segment([point(0.0, -0.86), point(0.0, 0.86)], accent_stroke);
        }
        OrbIcon::PanelRight => {
            let frame = Rect::from_center_size(center, Vec2::new(radius * 1.75, radius * 1.65));
            painter.rect_stroke(frame, RADIUS / 2.0, stroke, StrokeKind::Middle);
            painter.line_segment([point(0.30, -0.80), point(0.30, 0.80)], accent_stroke);
            painter.line_segment([point(0.48, -0.35), point(0.72, -0.35)], accent_stroke);
            painter.line_segment([point(0.48, 0.0), point(0.72, 0.0)], accent_stroke);
            painter.line_segment([point(0.48, 0.35), point(0.72, 0.35)], accent_stroke);
        }
        OrbIcon::Settings => {
            painter.circle_stroke(center, radius * 0.58, stroke);
            painter.circle_stroke(center, radius * 0.22, accent_stroke);
            for index in 0..8 {
                let direction = Vec2::angled(index as f32 * TAU / 8.0);
                painter.line_segment(
                    [
                        center + direction * radius * 0.68,
                        center + direction * radius,
                    ],
                    stroke,
                );
            }
        }
        OrbIcon::GpuLock => {
            painter.circle_stroke(point(0.0, -0.28), radius * 0.51, stroke);
            let body =
                Rect::from_center_size(point(0.0, 0.27), Vec2::new(radius * 1.55, radius * 1.10));
            painter.rect(
                body,
                RADIUS / 2.0,
                HONEY.gamma_multiply(0.12),
                accent_stroke,
                StrokeKind::Middle,
            );
            painter.circle_filled(point(0.0, 0.20), radius * 0.12, accent);
            painter.line_segment([point(0.0, 0.30), point(0.0, 0.53)], accent_stroke);
        }
        OrbIcon::Add => {
            painter.circle_stroke(center, radius, stroke);
            painter.line_segment([point(-0.55, 0.0), point(0.55, 0.0)], accent_stroke);
            painter.line_segment([point(0.0, -0.55), point(0.0, 0.55)], accent_stroke);
        }
        OrbIcon::Refresh => {
            let points = (0..=14)
                .map(|index| {
                    let angle = -PI * 0.35 + index as f32 * PI * 1.65 / 14.0;
                    center + Vec2::angled(angle) * radius * 0.86
                })
                .collect::<Vec<_>>();
            painter.line(points, stroke);
            painter.line(
                vec![point(0.72, -0.88), point(0.92, -0.30), point(0.35, -0.42)],
                accent_stroke,
            );
        }
        OrbIcon::Folder => {
            painter.add(Shape::closed_line(
                vec![
                    point(-0.95, -0.65),
                    point(-0.25, -0.65),
                    point(0.0, -0.35),
                    point(0.95, -0.35),
                    point(0.82, 0.75),
                    point(-0.95, 0.75),
                ],
                stroke,
            ));
            painter.line_segment([point(-0.9, -0.20), point(0.9, -0.20)], accent_stroke);
        }
        OrbIcon::Play => {
            painter.add(Shape::convex_polygon(
                vec![point(-0.55, -0.85), point(0.80, 0.0), point(-0.55, 0.85)],
                HONEY.gamma_multiply(0.12),
                stroke,
            ));
            painter.circle_filled(point(-0.50, 0.0), radius * 0.10, accent);
        }
        OrbIcon::Stop => {
            painter.rect_stroke(
                Rect::from_center_size(center, Vec2::splat(radius * 1.55)),
                RADIUS / 2.0,
                stroke,
                StrokeKind::Middle,
            );
            painter.circle_filled(center, radius * 0.16, accent);
        }
        OrbIcon::Send => {
            painter.add(Shape::closed_line(
                vec![
                    point(-0.95, -0.75),
                    point(0.98, 0.0),
                    point(-0.95, 0.75),
                    point(-0.50, 0.0),
                ],
                stroke,
            ));
            painter.line_segment([point(-0.5, 0.0), point(0.9, 0.0)], accent_stroke);
        }
        OrbIcon::Save => {
            painter.rect_stroke(
                Rect::from_center_size(center, Vec2::splat(radius * 1.8)),
                RADIUS / 2.0,
                stroke,
                StrokeKind::Middle,
            );
            painter.line(
                vec![
                    point(-0.45, -0.82),
                    point(-0.45, 0.05),
                    point(0.45, 0.05),
                    point(0.45, -0.82),
                ],
                accent_stroke,
            );
            painter.line_segment([point(-0.45, 0.48), point(0.45, 0.48)], accent_stroke);
        }
        OrbIcon::Check => {
            painter.circle_stroke(center, radius, stroke);
            painter.line(
                vec![point(-0.52, 0.0), point(-0.12, 0.42), point(0.58, -0.42)],
                accent_stroke,
            );
        }
        OrbIcon::Search => {
            painter.circle_stroke(point(-0.18, -0.18), radius * 0.62, stroke);
            painter.line_segment([point(0.28, 0.28), point(0.88, 0.88)], accent_stroke);
        }
        OrbIcon::Scan => {
            for (x, y, dx, dy) in [
                (-0.85, -0.85, 0.45, 0.0),
                (-0.85, -0.85, 0.0, 0.45),
                (0.85, -0.85, -0.45, 0.0),
                (0.85, -0.85, 0.0, 0.45),
                (-0.85, 0.85, 0.45, 0.0),
                (-0.85, 0.85, 0.0, -0.45),
                (0.85, 0.85, -0.45, 0.0),
                (0.85, 0.85, 0.0, -0.45),
            ] {
                painter.line_segment([point(x, y), point(x + dx, y + dy)], stroke);
            }
            painter.line_segment([point(-0.55, 0.0), point(0.55, 0.0)], accent_stroke);
            painter.circle_filled(center, radius * 0.10, accent);
        }
        OrbIcon::Collapse | OrbIcon::Expand => {
            let direction = if icon == OrbIcon::Collapse { -1.0 } else { 1.0 };
            painter.line_segment(
                [
                    point(-0.85 * direction, -0.9),
                    point(-0.85 * direction, 0.9),
                ],
                stroke,
            );
            painter.line(
                vec![
                    point(0.2 * direction, -0.55),
                    point(0.72 * direction, 0.0),
                    point(0.2 * direction, 0.55),
                ],
                accent_stroke,
            );
        }
        OrbIcon::Close => {
            painter.line_segment([point(-0.65, -0.65), point(0.65, 0.65)], stroke);
            painter.line_segment([point(0.65, -0.65), point(-0.65, 0.65)], accent_stroke);
        }
        OrbIcon::Voice => {
            painter.circle_stroke(center, radius, stroke);
            for (x, height) in [(-0.55, 0.35), (-0.18, 0.70), (0.18, 0.50), (0.55, 0.80)] {
                painter.line_segment([point(x, -height), point(x, height)], accent_stroke);
            }
        }
        OrbIcon::Train => {
            painter.line(
                vec![point(-0.65, 0.55), point(0.0, -0.25), point(0.65, 0.55)],
                stroke,
            );
            painter.line_segment([point(0.0, -0.25), point(0.0, -0.85)], accent_stroke);
            painter.line(
                vec![point(-0.28, -0.58), point(0.0, -0.88), point(0.28, -0.58)],
                accent_stroke,
            );
            for p in [point(-0.65, 0.55), point(0.0, -0.25), point(0.65, 0.55)] {
                painter.circle_filled(p, radius * 0.14, primary);
            }
        }
        OrbIcon::Download => {
            painter.line_segment([point(0.0, -0.85), point(0.0, 0.35)], stroke);
            painter.line(
                vec![point(-0.48, -0.05), point(0.0, 0.45), point(0.48, -0.05)],
                accent_stroke,
            );
            painter.line_segment([point(-0.85, 0.80), point(0.85, 0.80)], stroke);
        }
        OrbIcon::Rename => {
            painter.line(
                vec![
                    point(-0.72, 0.65),
                    point(-0.58, 0.05),
                    point(0.52, -0.82),
                    point(0.85, -0.55),
                    point(-0.25, 0.32),
                    point(-0.72, 0.65),
                ],
                stroke,
            );
            painter.line_segment([point(-0.55, 0.08), point(-0.22, 0.34)], accent_stroke);
        }
        OrbIcon::Delete => {
            painter.rect_stroke(
                Rect::from_min_max(point(-0.60, -0.35), point(0.60, 0.85)),
                RADIUS / 2.0,
                stroke,
                StrokeKind::Middle,
            );
            painter.line_segment([point(-0.85, -0.62), point(0.85, -0.62)], accent_stroke);
            painter.line_segment([point(-0.30, -0.88), point(0.30, -0.88)], accent_stroke);
            painter.line_segment([point(0.0, -0.15), point(0.0, 0.55)], accent_stroke);
        }
        OrbIcon::Branch => {
            painter.line_segment([point(-0.45, -0.65), point(-0.45, 0.65)], stroke);
            painter.line(
                vec![point(-0.45, -0.05), point(0.45, -0.05), point(0.45, 0.65)],
                accent_stroke,
            );
            for p in [point(-0.45, -0.70), point(-0.45, 0.70), point(0.45, 0.70)] {
                painter.circle_stroke(p, radius * 0.20, stroke);
            }
        }
        OrbIcon::Info => {
            painter.circle_stroke(center, radius, stroke);
            painter.circle_filled(point(0.0, -0.42), radius * 0.10, accent);
            painter.line_segment([point(0.0, -0.10), point(0.0, 0.55)], accent_stroke);
        }
        OrbIcon::Error => {
            painter.add(Shape::closed_line(
                vec![point(0.0, -0.95), point(0.95, 0.75), point(-0.95, 0.75)],
                stroke,
            ));
            painter.line_segment([point(0.0, -0.40), point(0.0, 0.20)], accent_stroke);
            painter.circle_filled(point(0.0, 0.48), radius * 0.09, accent);
        }
    }
}

pub fn icon_button(ui: &mut Ui, icon: OrbIcon, tooltip: &str, active: bool) -> Response {
    icon_button_base(ui, icon, tooltip, active).on_hover_text(tooltip)
}

pub fn icon_button_with_shortcut(
    ui: &mut Ui,
    icon: OrbIcon,
    tooltip: &str,
    active: bool,
    shortcut: crate::shortcuts::ShortcutId,
) -> Response {
    crate::shortcuts::shortcut_tooltip(
        icon_button_base(ui, icon, tooltip, active),
        tooltip,
        shortcut,
    )
}

fn icon_button_base(ui: &mut Ui, icon: OrbIcon, tooltip: &str, active: bool) -> Response {
    let enabled = ui.is_enabled();
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(CONTROL_HEIGHT.max(28.0)), sense);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::accesskit::Role::Button, ui.is_enabled(), tooltip)
    });
    if ui.is_rect_visible(rect) {
        let hovered = enabled && response.hovered();
        let pressed = enabled && response.is_pointer_button_down_on();
        if !enabled {
            let mut painter = ui.painter().clone();
            painter.set_opacity(
                (ui.painter().opacity() / ui.visuals().disabled_alpha.max(0.01)).min(1.0),
            );
            painter.rect(
                rect,
                RADIUS,
                ELEVATED,
                Stroke::new(1.0_f32, BORDER),
                StrokeKind::Middle,
            );
            paint_icon_tinted(
                &painter,
                Rect::from_center_size(rect.center(), Vec2::splat(24.0)),
                icon,
                crate::theme::TEXT_SECONDARY,
                crate::theme::TEXT_SECONDARY,
            );
            return response;
        }
        let fill = if pressed {
            crate::theme::DEEP_HONEY
        } else if active || hovered {
            ELEVATED
        } else {
            CANVAS
        };
        let stroke = Stroke::new(
            1.0_f32,
            if active || hovered || pressed {
                HONEY
            } else {
                BORDER
            },
        );
        ui.painter()
            .rect(rect, RADIUS, fill, stroke, StrokeKind::Middle);
        let icon_rect = Rect::from_center_size(rect.center(), Vec2::splat(24.0));
        if pressed {
            paint_icon_tinted(ui.painter(), icon_rect, icon, CANVAS, CANVAS);
        } else {
            paint_icon(ui.painter(), icon_rect, icon, active || hovered);
        }
    }
    response
}

pub fn icon_text_button(ui: &mut Ui, icon: OrbIcon, label: &str) -> Response {
    styled_icon_text_button(ui, icon, label, false)
}

pub fn primary_icon_text_button(ui: &mut Ui, icon: OrbIcon, label: &str) -> Response {
    styled_icon_text_button(ui, icon, label, true)
}

pub fn icon_text_button_with_shortcut(
    ui: &mut Ui,
    icon: OrbIcon,
    label: &str,
    shortcut: crate::shortcuts::ShortcutId,
) -> Response {
    crate::shortcuts::shortcut_tooltip(icon_text_button(ui, icon, label), label, shortcut)
}

pub fn primary_icon_text_button_with_shortcut(
    ui: &mut Ui,
    icon: OrbIcon,
    label: &str,
    shortcut: crate::shortcuts::ShortcutId,
) -> Response {
    crate::shortcuts::shortcut_tooltip(primary_icon_text_button(ui, icon, label), label, shortcut)
}

fn styled_icon_text_button(ui: &mut Ui, icon: OrbIcon, label: &str, primary: bool) -> Response {
    let enabled = ui.is_enabled();
    let font = FontId::proportional(14.0);
    let text_width = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), TEXT_PRIMARY)
        .size()
        .x;
    let width = SPACE_3 * 2.0 + 20.0 + SPACE_2 + text_width + SPACE_1;
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, CONTROL_HEIGHT), sense);
    if ui.is_rect_visible(rect) {
        if !enabled {
            let mut painter = ui.painter().clone();
            painter.set_opacity(
                (ui.painter().opacity() / ui.visuals().disabled_alpha.max(0.01)).min(1.0),
            );
            painter.rect(
                rect,
                RADIUS,
                ELEVATED,
                Stroke::new(1.0_f32, BORDER),
                StrokeKind::Middle,
            );
            let icon_rect = Rect::from_center_size(
                Pos2::new(rect.left() + SPACE_3 + 10.0, rect.center().y),
                Vec2::splat(20.0),
            );
            let muted = crate::theme::TEXT_SECONDARY;
            paint_icon_tinted(&painter, icon_rect, icon, muted, muted);
            let galley = painter.layout_no_wrap(label.to_owned(), font, muted);
            painter.galley(
                Pos2::new(
                    icon_rect.right() + SPACE_2,
                    rect.center().y - galley.size().y / 2.0,
                ),
                galley,
                muted,
            );
            return response;
        }
        let hovered = response.hovered();
        let pressed = response.is_pointer_button_down_on();
        let text_color = if primary || pressed {
            CANVAS
        } else {
            TEXT_PRIMARY
        };
        let galley = ui
            .painter()
            .layout_no_wrap(label.to_owned(), font, text_color);
        let (fill, stroke) = if pressed {
            (crate::theme::DEEP_HONEY, HONEY_HOVER)
        } else if primary {
            (if hovered { HONEY_HOVER } else { HONEY }, HONEY_HOVER)
        } else {
            (
                if hovered {
                    crate::theme::HOVER_FILL
                } else {
                    ELEVATED
                },
                if hovered { HONEY } else { BORDER },
            )
        };
        ui.painter().rect(
            rect,
            RADIUS,
            fill,
            Stroke::new(1.0_f32, stroke),
            StrokeKind::Middle,
        );
        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + SPACE_3 + 10.0, rect.center().y),
            Vec2::splat(20.0),
        );
        let icon_color = if primary || pressed {
            CANVAS
        } else if hovered {
            HONEY_HOVER
        } else {
            TEXT_PRIMARY
        };
        paint_icon_tinted(ui.painter(), icon_rect, icon, icon_color, icon_color);
        ui.painter().galley(
            Pos2::new(
                icon_rect.right() + SPACE_2,
                rect.center().y - galley.size().y / 2.0,
            ),
            galley,
            text_color,
        );
    }
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::accesskit::Role::Button, ui.is_enabled(), label)
    });
    response
}

pub fn load_window_icon() -> Option<egui::IconData> {
    let bytes = include_bytes!("../../../assets/icons/meais-chat-256.png");
    let image = image::load_from_memory(bytes).ok()?.into_rgba8();
    let (width, height) = image.dimensions();
    Some(egui::IconData {
        rgba: image.into_raw(),
        width,
        height,
    })
}
