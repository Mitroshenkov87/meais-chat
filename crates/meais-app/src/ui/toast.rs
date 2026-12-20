use std::time::{Duration, Instant};

use egui::{Align2, Color32, Context, Frame, Id, IdSalt, Label, Order, RichText, Stroke, Vec2};

use crate::i18n::{message, t, Language};
use crate::icons::{icon_button, paint_icon_tinted, OrbIcon};
use crate::theme::{
    BORDER, ELEVATED, ERROR, HONEY_HOVER, RADIUS, SPACE_2, SPACE_3, SUCCESS, TEXT_PRIMARY,
    TEXT_SECONDARY,
};
use crate::ui::motion::{ease_out_cubic, TOAST_FADE};

pub const TOAST_LIFETIME: Duration = Duration::from_secs(6);
pub const MAX_VISIBLE_TOASTS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Error,
}

impl ToastKind {
    pub fn label(self, language: Language) -> &'static str {
        t(
            language,
            match self {
                Self::Info => "Information",
                Self::Success => "Success",
                Self::Error => "Error",
            },
        )
    }

    fn color(self) -> Color32 {
        match self {
            Self::Info => HONEY_HOVER,
            Self::Success => SUCCESS,
            Self::Error => ERROR,
        }
    }

    fn icon(self) -> OrbIcon {
        match self {
            Self::Info => OrbIcon::Info,
            Self::Success => OrbIcon::Check,
            Self::Error => OrbIcon::Error,
        }
    }

    fn expires(self) -> bool {
        match self {
            Self::Info | Self::Success => true,
            Self::Error => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub id: u64,
    pub text: String,
    pub kind: ToastKind,
    pub created_at: Instant,
    dismissed_at: Option<Instant>,
}

impl Toast {
    fn opacity_at(&self, now: Instant, reduced: bool) -> f32 {
        if reduced {
            return 1.0;
        }
        let fade_in = now
            .checked_duration_since(self.created_at)
            .unwrap_or_default()
            .as_secs_f32()
            / TOAST_FADE.as_secs_f32();
        let fade_out = self.dismissed_at.map_or(1.0, |dismissed| {
            1.0 - now
                .checked_duration_since(dismissed)
                .unwrap_or_default()
                .as_secs_f32()
                / TOAST_FADE.as_secs_f32()
        });
        ease_out_cubic(fade_in) * ease_out_cubic(fade_out)
    }

    fn is_animating(&self, now: Instant) -> bool {
        let age = now
            .checked_duration_since(self.created_at)
            .unwrap_or_default();
        age < TOAST_FADE
            || self.dismissed_at.is_some_and(|dismissed| {
                now.checked_duration_since(dismissed).unwrap_or_default() < TOAST_FADE
            })
    }
}

#[derive(Debug, Default)]
pub struct ToastCenter {
    toasts: Vec<Toast>,
    next_id: u64,
}

impl ToastCenter {
    pub fn push(&mut self, kind: ToastKind, text: impl Into<String>) -> u64 {
        self.push_at(kind, text, Instant::now())
    }

    pub fn push_at(&mut self, kind: ToastKind, text: impl Into<String>, now: Instant) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.toasts.push(Toast {
            id,
            text: text.into(),
            kind,
            created_at: now,
            dismissed_at: None,
        });
        id
    }

    pub fn dismiss(&mut self, id: u64) {
        self.dismiss_at(id, Instant::now());
    }

    pub fn dismiss_at(&mut self, id: u64, now: Instant) {
        if let Some(toast) = self.toasts.iter_mut().find(|toast| toast.id == id) {
            toast.dismissed_at.get_or_insert(now);
        }
    }

    pub fn update(&mut self, reduced: bool) {
        self.update_at(Instant::now(), reduced);
    }

    pub fn update_at(&mut self, now: Instant, reduced: bool) {
        for toast in &mut self.toasts {
            let expired = toast.kind.expires()
                && now
                    .checked_duration_since(toast.created_at)
                    .unwrap_or_default()
                    >= TOAST_LIFETIME;
            if expired {
                toast.dismissed_at.get_or_insert(now);
            }
        }
        self.toasts.retain(|toast| {
            let Some(dismissed) = toast.dismissed_at else {
                return true;
            };
            !reduced && now.checked_duration_since(dismissed).unwrap_or_default() < TOAST_FADE
        });
    }

    pub fn snapshot(&self) -> Vec<Toast> {
        self.toasts.clone()
    }

    pub fn clear(&mut self) {
        self.toasts.clear();
    }

    pub fn len(&self) -> usize {
        self.toasts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toasts.is_empty()
    }

    fn stack(&self) -> (usize, &[Toast]) {
        let visible = if self.toasts.len() > MAX_VISIBLE_TOASTS {
            MAX_VISIBLE_TOASTS - 1
        } else {
            self.toasts.len()
        };
        let start = self.toasts.len() - visible;
        (start, &self.toasts[start..])
    }

    pub fn show(&mut self, ctx: &Context, language: Language, reduced: bool) {
        let now = Instant::now();
        self.update_at(now, reduced);
        if self.toasts.is_empty() {
            return;
        }
        if !reduced && self.toasts.iter().any(|toast| toast.is_animating(now)) {
            ctx.request_repaint_after(Duration::from_millis(32));
        }
        let mut dismissed = Vec::new();
        egui::Area::new(Id::unique(IdSalt::new("meais-toast-center")))
            .order(Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, Vec2::new(-24.0, -24.0))
            .show(ctx, |ui| {
                ui.set_max_width(380.0);
                let (overflow, toasts) = self.stack();
                for toast in toasts {
                    let opacity = toast.opacity_at(now, reduced);
                    let mut card = Frame::new()
                        .fill(ELEVATED)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(RADIUS)
                        .inner_margin(SPACE_3)
                        .begin(ui);
                    card.content_ui.set_opacity(opacity);
                    card.content_ui.set_width(340.0);
                    card.content_ui.horizontal_top(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover());
                        paint_icon_tinted(
                            ui.painter(),
                            rect,
                            toast.kind.icon(),
                            toast.kind.color(),
                            toast.kind.color(),
                        );
                        ui.vertical(|ui| {
                            ui.set_width(244.0);
                            ui.label(
                                RichText::new(toast.kind.label(language))
                                    .strong()
                                    .color(toast.kind.color()),
                            );
                            ui.add(
                                Label::new(
                                    RichText::new(message(language, &toast.text))
                                        .color(TEXT_PRIMARY),
                                )
                                .wrap(),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                            let label =
                                format!("{}: {}", t(language, "Close"), toast.kind.label(language));
                            if icon_button(ui, OrbIcon::Close, &label, false).clicked() {
                                dismissed.push(toast.id);
                            }
                        });
                    });
                    card.end(ui);
                    ui.add_space(SPACE_2);
                }
                if overflow > 0 {
                    ui.label(
                        RichText::new(format!("+{overflow} {}", t(language, "more")))
                            .color(TEXT_SECONDARY)
                            .strong(),
                    );
                }
            });
        for id in dismissed {
            self.dismiss_at(id, now);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn informational_toasts_expire_and_errors_persist() {
        let start = Instant::now();
        let mut center = ToastCenter::default();
        center.push_at(ToastKind::Info, "Saved", start);
        center.push_at(ToastKind::Error, "Failed", start);
        center.update_at(start + TOAST_LIFETIME, false);
        assert_eq!(center.len(), 2);
        center.update_at(start + TOAST_LIFETIME + TOAST_FADE, false);
        assert_eq!(center.len(), 1);
        assert_eq!(center.toasts[0].kind, ToastKind::Error);
    }

    #[test]
    fn reduced_motion_removes_expired_toasts_immediately() {
        let start = Instant::now();
        let mut center = ToastCenter::default();
        center.push_at(ToastKind::Success, "Done", start);
        center.update_at(start + TOAST_LIFETIME, true);
        assert!(center.is_empty());
    }

    #[test]
    fn close_button_state_fades_then_removes_any_kind() {
        let start = Instant::now();
        let mut center = ToastCenter::default();
        let id = center.push_at(ToastKind::Error, "Failed", start);
        center.dismiss_at(id, start + Duration::from_secs(1));
        center.update_at(start + Duration::from_secs(1), false);
        assert_eq!(center.len(), 1);
        center.update_at(start + Duration::from_secs(1) + TOAST_FADE, false);
        assert!(center.is_empty());
    }

    #[test]
    fn stack_keeps_two_newest_and_summarizes_older_toasts() {
        let start = Instant::now();
        let mut center = ToastCenter::default();
        for index in 0..5 {
            center.push_at(ToastKind::Info, format!("Toast {index}"), start);
        }
        let (overflow, visible) = center.stack();
        assert_eq!(overflow, 3);
        assert_eq!(visible.len(), 2);
        assert_eq!(visible[0].text, "Toast 3");
        assert_eq!(visible[1].text, "Toast 4");
    }

    #[test]
    fn stack_shows_three_without_summary() {
        let start = Instant::now();
        let mut center = ToastCenter::default();
        for index in 0..3 {
            center.push_at(ToastKind::Info, format!("Toast {index}"), start);
        }
        let (overflow, visible) = center.stack();
        assert_eq!(overflow, 0);
        assert_eq!(visible.len(), 3);
    }
}
