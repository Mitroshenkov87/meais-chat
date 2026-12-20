use std::time::{Duration, Instant};

use egui::{Context, Id};

pub const HOVER: Duration = Duration::from_millis(100);
pub const TAB_CHANGE: Duration = Duration::from_millis(150);
pub const OPEN_COLLAPSE: Duration = Duration::from_millis(200);
pub const OVERLAY_FADE: Duration = Duration::from_millis(180);
pub const TOAST_FADE: Duration = Duration::from_millis(150);

pub fn ease_out_cubic(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    1.0 - (1.0 - value).powi(3)
}

pub fn ease_in_out_cubic(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value < 0.5 {
        4.0 * value.powi(3)
    } else {
        1.0 - (-2.0 * value + 2.0).powi(3) / 2.0
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Motion {
    reduced: bool,
}

impl Motion {
    pub fn new(reduced: bool) -> Self {
        Self { reduced }
    }

    pub fn reduced(self) -> bool {
        self.reduced
    }

    pub fn openness(self, ctx: &Context, id: Id, open: bool) -> f32 {
        if self.reduced {
            return if open { 1.0 } else { 0.0 };
        }
        ctx.animate_bool_with_time_and_easing(
            id,
            open,
            OPEN_COLLAPSE.as_secs_f32(),
            ease_in_out_cubic,
        )
    }

    pub fn width(self, collapsed: f32, expanded: f32, openness: f32) -> f32 {
        collapsed + (expanded - collapsed) * openness
    }
}

#[derive(Debug, Clone)]
pub struct Fade {
    started_at: Instant,
    duration: Duration,
}

impl Fade {
    pub fn new(now: Instant, duration: Duration) -> Self {
        Self {
            started_at: now,
            duration,
        }
    }

    pub fn finished(now: Instant, duration: Duration) -> Self {
        Self {
            started_at: now.checked_sub(duration).unwrap_or(now),
            duration,
        }
    }

    pub fn restart(&mut self, now: Instant) {
        self.started_at = now;
    }

    pub fn progress_at(&self, now: Instant, reduced: bool) -> f32 {
        if reduced || self.duration.is_zero() {
            return 1.0;
        }
        (now.checked_duration_since(self.started_at)
            .unwrap_or_default()
            .as_secs_f32()
            / self.duration.as_secs_f32())
        .clamp(0.0, 1.0)
    }

    pub fn alpha_at(&self, now: Instant, reduced: bool) -> f32 {
        ease_out_cubic(self.progress_at(now, reduced))
    }

    pub fn is_animating(&self, now: Instant, reduced: bool) -> bool {
        !reduced && self.progress_at(now, false) < 1.0
    }
}

#[derive(Debug, Clone)]
pub struct OverlayFade<T> {
    requested: Option<T>,
    visible: Option<T>,
    fade: Fade,
}

impl<T: Copy + PartialEq> OverlayFade<T> {
    pub fn new(now: Instant) -> Self {
        Self {
            requested: None,
            visible: None,
            fade: Fade::finished(now, OVERLAY_FADE),
        }
    }

    pub fn update(
        &mut self,
        requested: Option<T>,
        now: Instant,
        reduced: bool,
    ) -> Option<(T, f32)> {
        if reduced {
            self.requested = requested;
            self.visible = requested;
            return requested.map(|overlay| (overlay, 1.0));
        }
        if requested != self.requested {
            self.requested = requested;
            if let Some(overlay) = requested {
                self.visible = Some(overlay);
            }
            if requested.is_some() || self.visible.is_some() {
                self.fade.restart(now);
            }
        }
        let overlay = self.visible?;
        if requested.is_some() {
            return Some((overlay, self.fade.alpha_at(now, false)));
        }
        let alpha = 1.0 - self.fade.alpha_at(now, false);
        if alpha <= 0.0 {
            self.visible = None;
            None
        } else {
            Some((overlay, alpha))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easing_is_bounded_and_reaches_endpoints() {
        for value in [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0] {
            assert!((0.0..=1.0).contains(&ease_out_cubic(value)));
            assert!((0.0..=1.0).contains(&ease_in_out_cubic(value)));
        }
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert_eq!(ease_in_out_cubic(0.5), 0.5);
    }

    #[test]
    fn fade_tracks_time_and_reduced_motion() {
        let start = Instant::now();
        let mut fade = Fade::new(start, TAB_CHANGE);
        assert_eq!(fade.alpha_at(start, false), 0.0);
        assert!(fade.alpha_at(start + Duration::from_millis(75), false) > 0.0);
        assert_eq!(fade.alpha_at(start + TAB_CHANGE, false), 1.0);
        fade.restart(start + Duration::from_secs(1));
        assert_eq!(fade.alpha_at(start + Duration::from_secs(1), true), 1.0);
    }

    #[test]
    fn overlay_fades_out_before_disappearing() {
        let start = Instant::now();
        let mut fade = OverlayFade::new(start);
        assert_eq!(fade.update(Some(1), start, false), Some((1, 0.0)));
        assert!(fade.update(Some(1), start + OVERLAY_FADE, false).is_some());
        let closing = start + OVERLAY_FADE * 2;
        assert_eq!(fade.update(None, closing, false), Some((1, 1.0)));
        assert!(fade
            .update(None, closing + OVERLAY_FADE / 2, false)
            .is_some());
        assert_eq!(fade.update(None, closing + OVERLAY_FADE, false), None);
    }

    #[test]
    fn reduced_motion_skips_overlay_transition() {
        let start = Instant::now();
        let mut fade = OverlayFade::new(start);
        assert_eq!(fade.update(Some(2), start, true), Some((2, 1.0)));
        assert_eq!(fade.update(None, start, true), None);
    }
}
