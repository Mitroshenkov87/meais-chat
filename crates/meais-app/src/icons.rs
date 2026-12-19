use std::f32::consts::{PI, TAU};

use egui::{Color32, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, Vec2};

use crate::theme::{CYAN, GOLD, TEXT_PRIMARY};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrbIcon {
    AppLogo,
    Chat,
    Books,
    Images,
    Dubbing,
    Viewer,
    Models,
    Settings,
    GpuLock,
}

pub fn paint_icon(painter: &Painter, rect: Rect, icon: OrbIcon, active: bool) {
    let center = rect.center();
    let radius = rect.width().min(rect.height()) * 0.38;
    let primary = if active { CYAN } else { TEXT_PRIMARY };
    let accent = if active { GOLD } else { TEXT_PRIMARY };
    let stroke = Stroke::new((rect.width() / 18.0).clamp(1.0, 1.8), primary);
    let gold_stroke = Stroke::new(stroke.width, accent);

    match icon {
        OrbIcon::AppLogo => {
            painter.circle_stroke(center, radius * 0.82, Stroke::new(stroke.width, CYAN));
            painter.circle_stroke(center, radius * 0.48, gold_stroke);
            painter.circle_filled(center, radius * 0.20, GOLD);
            painter.circle_filled(center, radius * 0.11, CYAN);
            for index in 0..4 {
                let angle = index as f32 * TAU / 4.0 - PI / 4.0;
                let node = center + Vec2::angled(angle) * radius * 0.82;
                painter.circle_filled(node, radius * 0.12, if index % 2 == 0 { CYAN } else { GOLD });
            }
        }
        OrbIcon::Chat => {
            let body = Rect::from_center_size(center - Vec2::new(0.0, radius * 0.08), Vec2::splat(radius * 1.65));
            painter.rect_stroke(body, 4.0, stroke);
            painter.line(
                vec![
                    body.left_bottom() + Vec2::new(radius * 0.3, -radius * 0.05),
                    body.left_bottom() + Vec2::new(radius * 0.15, radius * 0.35),
                    body.left_bottom() + Vec2::new(radius * 0.75, -radius * 0.05),
                ],
                stroke,
            );
            for offset in [-0.42, 0.0, 0.42] {
                painter.circle_filled(center + Vec2::new(radius * offset, -radius * 0.08), radius * 0.09, accent);
            }
        }
        OrbIcon::Books => {
            let left = Rect::from_min_max(
                center + Vec2::new(-radius, -radius * 0.8),
                center + Vec2::new(-radius * 0.08, radius * 0.72),
            );
            let right = Rect::from_min_max(
                center + Vec2::new(radius * 0.08, -radius * 0.8),
                center + Vec2::new(radius, radius * 0.72),
            );
            painter.rect_stroke(left, 2.0, stroke);
            painter.rect_stroke(right, 2.0, gold_stroke);
            painter.line_segment([center + Vec2::new(0.0, -radius * 0.7), center + Vec2::new(0.0, radius * 0.72)], stroke);
            for side in [-1.0, 1.0] {
                painter.line_segment(
                    [
                        center + Vec2::new(side * radius * 0.24, -radius * 0.42),
                        center + Vec2::new(side * radius * 0.78, -radius * 0.42),
                    ],
                    stroke,
                );
            }
        }
        OrbIcon::Images => {
            let frame = Rect::from_center_size(center, Vec2::splat(radius * 1.8));
            painter.rect_stroke(frame, 3.0, stroke);
            painter.circle_stroke(center + Vec2::new(radius * 0.35, -radius * 0.34), radius * 0.18, gold_stroke);
            painter.line(
                vec![
                    frame.left_bottom() + Vec2::new(radius * 0.15, -radius * 0.18),
                    center + Vec2::new(-radius * 0.25, radius * 0.02),
                    center + Vec2::new(radius * 0.08, radius * 0.28),
                    center + Vec2::new(radius * 0.42, -radius * 0.02),
                    frame.right_bottom() + Vec2::new(-radius * 0.12, -radius * 0.16),
                ],
                gold_stroke,
            );
        }
        OrbIcon::Dubbing => {
            let capsule = Rect::from_center_size(center + Vec2::new(0.0, -radius * 0.18), Vec2::new(radius * 0.78, radius * 1.25));
            painter.rect_stroke(capsule, radius * 0.38, stroke);
            painter.line_segment([center + Vec2::new(0.0, radius * 0.45), center + Vec2::new(0.0, radius * 0.92)], gold_stroke);
            painter.line_segment([center + Vec2::new(-radius * 0.4, radius * 0.92), center + Vec2::new(radius * 0.4, radius * 0.92)], gold_stroke);
            for side in [-1.0, 1.0] {
                let x = center.x + side * radius * 0.78;
                painter.line_segment([Pos2::new(x, center.y - radius * 0.42), Pos2::new(x, center.y + radius * 0.20)], gold_stroke);
            }
        }
        OrbIcon::Viewer => {
            let eye = Shape::convex_polygon(
                vec![
                    center + Vec2::new(-radius, 0.0),
                    center + Vec2::new(-radius * 0.45, -radius * 0.62),
                    center + Vec2::new(radius * 0.45, -radius * 0.62),
                    center + Vec2::new(radius, 0.0),
                    center + Vec2::new(radius * 0.45, radius * 0.62),
                    center + Vec2::new(-radius * 0.45, radius * 0.62),
                ],
                Color32::TRANSPARENT,
                stroke,
            );
            painter.add(eye);
            painter.circle_stroke(center, radius * 0.36, gold_stroke);
            painter.circle_filled(center, radius * 0.13, accent);
        }
        OrbIcon::Models => {
            for (offset, color) in [(-0.52, stroke), (0.0, gold_stroke), (0.52, stroke)] {
                let y = center.y + radius * offset;
                let points = vec![
                    Pos2::new(center.x, y - radius * 0.34),
                    Pos2::new(center.x + radius * 0.88, y),
                    Pos2::new(center.x, y + radius * 0.34),
                    Pos2::new(center.x - radius * 0.88, y),
                ];
                painter.add(Shape::closed_line(points, color));
            }
            painter.line_segment([center + Vec2::new(0.0, -radius * 0.86), center + Vec2::new(0.0, radius * 0.86)], gold_stroke);
        }
        OrbIcon::Settings => {
            painter.circle_stroke(center, radius * 0.58, stroke);
            painter.circle_stroke(center, radius * 0.22, gold_stroke);
            for index in 0..8 {
                let angle = index as f32 * TAU / 8.0;
                let direction = Vec2::angled(angle);
                painter.line_segment([center + direction * radius * 0.68, center + direction * radius], stroke);
            }
        }
        OrbIcon::GpuLock => {
            let shackle = Rect::from_center_size(center + Vec2::new(0.0, -radius * 0.28), Vec2::new(radius * 1.05, radius * 1.05));
            painter.circle_stroke(shackle.center(), radius * 0.51, stroke);
            let body = Rect::from_center_size(center + Vec2::new(0.0, radius * 0.27), Vec2::new(radius * 1.55, radius * 1.10));
            painter.rect(body, 3.0, CYAN.gamma_multiply(if active { 0.25 } else { 0.08 }), gold_stroke);
            painter.circle_filled(center + Vec2::new(0.0, radius * 0.20), radius * 0.12, accent);
            painter.line_segment([center + Vec2::new(0.0, radius * 0.30), center + Vec2::new(0.0, radius * 0.53)], gold_stroke);
        }
    }
}

pub fn icon_button(ui: &mut Ui, icon: OrbIcon, tooltip: &str, active: bool) -> Response {
    let size = Vec2::splat(32.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact(&response);
        ui.painter().rect(rect, 7.0, visuals.weak_bg_fill, visuals.bg_stroke);
        let icon_rect = Rect::from_center_size(rect.center(), Vec2::splat(23.0));
        paint_icon(ui.painter(), icon_rect, icon, active || response.hovered());
    }
    response.on_hover_text(tooltip)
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
