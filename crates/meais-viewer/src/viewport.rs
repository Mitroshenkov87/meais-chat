use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::formats::ImageDimensions;
use crate::{Result, ViewerError};

pub const MIN_ZOOM: f32 = 0.01;
pub const MAX_ZOOM: f32 = 64.0;
pub const DEFAULT_ZOOM_STEP: f32 = 1.25;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZoomMode {
    FitToWindow,
    FitWidth,
    FitHeight,
    ActualSize,
    Custom(f32),
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct PanOffset {
    pub x: f32,
    pub y: f32,
}

impl PanOffset {
    pub fn validate(self) -> Result<()> {
        if !self.x.is_finite() || !self.y.is_finite() {
            return Err(ViewerError::invalid_input(
                "pan offset",
                "coordinates must be finite",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rotation {
    #[default]
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Rotation {
    pub fn degrees(self) -> u16 {
        match self {
            Self::Deg0 => 0,
            Self::Deg90 => 90,
            Self::Deg180 => 180,
            Self::Deg270 => 270,
        }
    }

    pub fn clockwise(self) -> Self {
        match self {
            Self::Deg0 => Self::Deg90,
            Self::Deg90 => Self::Deg180,
            Self::Deg180 => Self::Deg270,
            Self::Deg270 => Self::Deg0,
        }
    }

    pub fn counter_clockwise(self) -> Self {
        match self {
            Self::Deg0 => Self::Deg270,
            Self::Deg90 => Self::Deg0,
            Self::Deg180 => Self::Deg90,
            Self::Deg270 => Self::Deg180,
        }
    }

    pub fn swaps_dimensions(self) -> bool {
        matches!(self, Self::Deg90 | Self::Deg270)
    }

    pub fn transform_dimensions(self, dimensions: ImageDimensions) -> ImageDimensions {
        if self.swaps_dimensions() {
            ImageDimensions {
                width: dimensions.height,
                height: dimensions.width,
            }
        } else {
            dimensions
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckerboardBackground {
    pub enabled: bool,
    pub cell_size: u32,
    pub light_rgba: [u8; 4],
    pub dark_rgba: [u8; 4],
}

impl Default for CheckerboardBackground {
    fn default() -> Self {
        Self {
            enabled: true,
            cell_size: 16,
            light_rgba: [204, 204, 204, 255],
            dark_rgba: [153, 153, 153, 255],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareMode {
    #[default]
    Off,
    SplitVertical,
    SplitHorizontal,
    SideBySide,
    Blink,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareState {
    pub mode: CompareMode,
    pub split_position: f32,
    pub secondary_image: Option<PathBuf>,
    pub blink_interval: Duration,
    pub show_secondary: bool,
}

impl Default for CompareState {
    fn default() -> Self {
        Self {
            mode: CompareMode::Off,
            split_position: 0.5,
            secondary_image: None,
            blink_interval: Duration::from_millis(500),
            show_secondary: false,
        }
    }
}

impl CompareState {
    pub fn set_mode(&mut self, mode: CompareMode) {
        self.mode = mode;
        self.show_secondary = false;
    }

    pub fn set_split_position(&mut self, position: f32) -> Result<()> {
        if !position.is_finite() || !(0.0..=1.0).contains(&position) {
            return Err(ViewerError::invalid_input(
                "compare split",
                "position must be between zero and one",
            ));
        }
        self.split_position = position;
        Ok(())
    }

    pub fn advance_blink(&mut self, elapsed: Duration) -> bool {
        if self.mode != CompareMode::Blink
            || self.secondary_image.is_none()
            || self.blink_interval.is_zero()
        {
            return false;
        }
        let toggles = elapsed.as_secs_f64() / self.blink_interval.as_secs_f64();
        if toggles < 1.0 {
            return false;
        }
        if (toggles.floor() as u64) % 2 == 1 {
            self.show_secondary = !self.show_secondary;
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlideshowController {
    pub interval: Duration,
    pub loop_playback: bool,
    pub shuffle: bool,
    pub paused: bool,
    order: Vec<usize>,
    position: usize,
    random_state: u64,
}

impl Default for SlideshowController {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(5),
            loop_playback: true,
            shuffle: false,
            paused: true,
            order: Vec::new(),
            position: 0,
            random_state: 0x4d45_4149_5356_4945,
        }
    }
}

impl SlideshowController {
    pub fn start(&mut self, item_count: usize) -> Option<usize> {
        if item_count == 0 {
            self.order.clear();
            self.paused = true;
            return None;
        }
        if self.interval.is_zero() {
            self.interval = Duration::from_secs(5);
        }
        self.order = (0..item_count).collect();
        if self.shuffle {
            self.shuffle_order();
        }
        self.position = 0;
        self.paused = false;
        self.current()
    }

    pub fn stop(&mut self) {
        self.paused = true;
        self.order.clear();
        self.position = 0;
    }

    pub fn pause(&mut self) {
        self.paused = true;
    }

    pub fn resume(&mut self) {
        if !self.order.is_empty() {
            self.paused = false;
        }
    }

    pub fn toggle_pause(&mut self) {
        if self.paused {
            self.resume();
        } else {
            self.pause();
        }
    }

    pub fn set_interval(&mut self, interval: Duration) -> Result<()> {
        if interval.is_zero() {
            return Err(ViewerError::invalid_input(
                "slideshow interval",
                "the interval must be greater than zero",
            ));
        }
        self.interval = interval;
        Ok(())
    }

    pub fn set_shuffle(&mut self, shuffle: bool, item_count: usize) -> Option<usize> {
        let current = self.current();
        self.shuffle = shuffle;
        self.order = (0..item_count).collect();
        if shuffle {
            self.shuffle_order();
        }
        self.position = current
            .and_then(|item| self.order.iter().position(|candidate| *candidate == item))
            .unwrap_or(0);
        self.current()
    }

    pub fn current(&self) -> Option<usize> {
        self.order.get(self.position).copied()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<usize> {
        if self.order.is_empty() {
            return None;
        }
        if self.position + 1 < self.order.len() {
            self.position += 1;
        } else if self.loop_playback {
            self.position = 0;
        } else {
            self.paused = true;
            return None;
        }
        self.current()
    }

    pub fn previous(&mut self) -> Option<usize> {
        if self.order.is_empty() {
            return None;
        }
        if self.position > 0 {
            self.position -= 1;
        } else if self.loop_playback {
            self.position = self.order.len() - 1;
        } else {
            return None;
        }
        self.current()
    }

    pub fn advance(&mut self, elapsed: Duration) -> Option<usize> {
        if self.paused || self.interval.is_zero() || elapsed < self.interval {
            return None;
        }
        let steps = ((elapsed.as_secs_f64() / self.interval.as_secs_f64()).floor() as usize)
            .min(self.order.len());
        let mut current = self.current();
        for _ in 0..steps.max(1) {
            current = self.next();
            if current.is_none() || self.paused {
                break;
            }
        }
        current
    }

    fn shuffle_order(&mut self) {
        for index in (1..self.order.len()).rev() {
            self.random_state ^= self.random_state << 13;
            self.random_state ^= self.random_state >> 7;
            self.random_state ^= self.random_state << 17;
            let selected = self.random_state as usize % (index + 1);
            self.order.swap(index, selected);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShortcutAction {
    Open,
    NextImage,
    PreviousImage,
    FirstImage,
    LastImage,
    ZoomIn,
    ZoomOut,
    FitToWindow,
    FitWidth,
    FitHeight,
    ActualSize,
    RotateClockwise,
    RotateCounterClockwise,
    FlipHorizontal,
    FlipVertical,
    ToggleCheckerboard,
    ToggleSlideshow,
    CompareOff,
    CompareSplitVertical,
    CompareSplitHorizontal,
    CompareSideBySide,
    CompareBlink,
    SendToChat,
    SendToCanvas,
    SendToDubbing,
    Close,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ShortcutBinding {
    pub key: String,
    pub control: bool,
    pub alt: bool,
    pub shift: bool,
}

impl ShortcutBinding {
    pub fn new(key: impl Into<String>) -> Result<Self> {
        let key = key.into();
        if key.trim().is_empty() {
            return Err(ViewerError::invalid_input(
                "keyboard shortcut",
                "a key is required",
            ));
        }
        Ok(Self {
            key: key.to_ascii_lowercase(),
            control: false,
            alt: false,
            shift: false,
        })
    }

    pub fn with_modifiers(mut self, control: bool, alt: bool, shift: bool) -> Self {
        self.control = control;
        self.alt = alt;
        self.shift = shift;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutMap {
    #[serde(with = "shortcut_bindings")]
    bindings: BTreeMap<ShortcutBinding, ShortcutAction>,
}

mod shortcut_bindings {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::{ShortcutAction, ShortcutBinding};

    pub fn serialize<S>(
        bindings: &std::collections::BTreeMap<ShortcutBinding, ShortcutAction>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        bindings.iter().collect::<Vec<_>>().serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<std::collections::BTreeMap<ShortcutBinding, ShortcutAction>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(
            Vec::<(ShortcutBinding, ShortcutAction)>::deserialize(deserializer)?
                .into_iter()
                .collect(),
        )
    }
}

impl ShortcutMap {
    pub fn bind(&mut self, binding: ShortcutBinding, action: ShortcutAction) {
        self.bindings.insert(binding, action);
    }

    pub fn unbind(&mut self, binding: &ShortcutBinding) -> Option<ShortcutAction> {
        self.bindings.remove(binding)
    }

    pub fn action(&self, binding: &ShortcutBinding) -> Option<ShortcutAction> {
        self.bindings.get(binding).copied()
    }

    pub fn binding_for(&self, action: ShortcutAction) -> Option<&ShortcutBinding> {
        self.bindings
            .iter()
            .find_map(|(binding, candidate)| (*candidate == action).then_some(binding))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&ShortcutBinding, ShortcutAction)> {
        self.bindings
            .iter()
            .map(|(binding, action)| (binding, *action))
    }

    pub fn reset_defaults(&mut self) {
        *self = Self::default();
    }
}

impl Default for ShortcutMap {
    fn default() -> Self {
        let mut map = Self {
            bindings: BTreeMap::new(),
        };
        let defaults = [
            ("o", Some((true, false, false)), ShortcutAction::Open),
            ("right", None, ShortcutAction::NextImage),
            ("left", None, ShortcutAction::PreviousImage),
            ("home", None, ShortcutAction::FirstImage),
            ("end", None, ShortcutAction::LastImage),
            ("+", None, ShortcutAction::ZoomIn),
            ("-", None, ShortcutAction::ZoomOut),
            ("0", Some((true, false, false)), ShortcutAction::FitToWindow),
            ("1", Some((true, false, false)), ShortcutAction::ActualSize),
            ("r", None, ShortcutAction::RotateClockwise),
            (
                "r",
                Some((false, false, true)),
                ShortcutAction::RotateCounterClockwise,
            ),
            ("h", None, ShortcutAction::FlipHorizontal),
            ("v", None, ShortcutAction::FlipVertical),
            ("space", None, ShortcutAction::ToggleSlideshow),
            ("escape", None, ShortcutAction::CompareOff),
        ];
        for (key, modifiers, action) in defaults {
            if let Ok(mut binding) = ShortcutBinding::new(key) {
                if let Some((control, alt, shift)) = modifiers {
                    binding = binding.with_modifiers(control, alt, shift);
                }
                map.bind(binding, action);
            }
        }
        map
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuickActionBar {
    pub actions: Vec<ShortcutAction>,
}

impl Default for QuickActionBar {
    fn default() -> Self {
        Self {
            actions: vec![
                ShortcutAction::PreviousImage,
                ShortcutAction::NextImage,
                ShortcutAction::ZoomOut,
                ShortcutAction::FitToWindow,
                ShortcutAction::ZoomIn,
                ShortcutAction::RotateClockwise,
                ShortcutAction::ToggleSlideshow,
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportState {
    pub zoom: ZoomMode,
    pub pan: PanOffset,
    pub rotation: Rotation,
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
    pub checkerboard: CheckerboardBackground,
    pub compare: CompareState,
    pub slideshow: SlideshowController,
    pub shortcuts: ShortcutMap,
    pub quick_actions: QuickActionBar,
    pub zoom_step: f32,
    pub min_zoom: f32,
    pub max_zoom: f32,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            zoom: ZoomMode::FitToWindow,
            pan: PanOffset::default(),
            rotation: Rotation::Deg0,
            flip_horizontal: false,
            flip_vertical: false,
            checkerboard: CheckerboardBackground::default(),
            compare: CompareState::default(),
            slideshow: SlideshowController::default(),
            shortcuts: ShortcutMap::default(),
            quick_actions: QuickActionBar::default(),
            zoom_step: DEFAULT_ZOOM_STEP,
            min_zoom: MIN_ZOOM,
            max_zoom: MAX_ZOOM,
        }
    }
}

impl ViewportState {
    pub fn validate(&self) -> Result<()> {
        if !self.zoom_step.is_finite()
            || self.zoom_step <= 1.0
            || !self.min_zoom.is_finite()
            || !self.max_zoom.is_finite()
            || self.min_zoom <= 0.0
            || self.min_zoom > self.max_zoom
        {
            return Err(ViewerError::invalid_input(
                "viewport zoom",
                "zoom bounds must be finite and the step must be greater than one",
            ));
        }
        if self.checkerboard.cell_size == 0 {
            return Err(ViewerError::invalid_input(
                "checkerboard",
                "cell size must be greater than zero",
            ));
        }
        self.pan.validate()
    }

    pub fn effective_scale(&self, image: ImageDimensions, window: ImageDimensions) -> f32 {
        if image.width == 0 || image.height == 0 || window.width == 0 || window.height == 0 {
            return 1.0;
        }
        let image = self.rotation.transform_dimensions(image);
        let width_scale = window.width as f32 / image.width as f32;
        let height_scale = window.height as f32 / image.height as f32;
        match self.zoom {
            ZoomMode::FitToWindow => width_scale.min(height_scale),
            ZoomMode::FitWidth => width_scale,
            ZoomMode::FitHeight => height_scale,
            ZoomMode::ActualSize => 1.0,
            ZoomMode::Custom(scale) => scale.clamp(self.min_zoom, self.max_zoom),
        }
    }

    pub fn set_custom_zoom(&mut self, scale: f32) -> Result<f32> {
        self.validate()?;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ViewerError::invalid_input(
                "zoom",
                "scale must be finite and greater than zero",
            ));
        }
        let scale = scale.clamp(self.min_zoom, self.max_zoom);
        self.zoom = ZoomMode::Custom(scale);
        Ok(scale)
    }

    pub fn zoom_by(
        &mut self,
        factor: f32,
        image: ImageDimensions,
        window: ImageDimensions,
    ) -> Result<f32> {
        let current = self.effective_scale(image, window);
        self.set_custom_zoom(current * factor)
    }

    pub fn zoom_in(&mut self, image: ImageDimensions, window: ImageDimensions) -> Result<f32> {
        self.zoom_by(self.zoom_step, image, window)
    }

    pub fn zoom_out(&mut self, image: ImageDimensions, window: ImageDimensions) -> Result<f32> {
        self.zoom_by(1.0 / self.zoom_step, image, window)
    }

    pub fn zoom_wheel(
        &mut self,
        wheel_delta: f32,
        image: ImageDimensions,
        window: ImageDimensions,
    ) -> Result<f32> {
        if !wheel_delta.is_finite() {
            return Err(ViewerError::invalid_input(
                "mouse wheel delta",
                "delta must be finite",
            ));
        }
        let steps = wheel_delta.clamp(-10.0, 10.0);
        self.zoom_by(self.zoom_step.powf(steps), image, window)
    }

    pub fn pan_by(&mut self, x: f32, y: f32) -> Result<PanOffset> {
        let offset = PanOffset {
            x: self.pan.x + x,
            y: self.pan.y + y,
        };
        offset.validate()?;
        self.pan = offset;
        Ok(offset)
    }

    pub fn reset_pan(&mut self) {
        self.pan = PanOffset::default();
    }

    pub fn reset_transform(&mut self) {
        self.zoom = ZoomMode::FitToWindow;
        self.reset_pan();
        self.rotation = Rotation::Deg0;
        self.flip_horizontal = false;
        self.flip_vertical = false;
    }

    pub fn apply_view_action(
        &mut self,
        action: ShortcutAction,
        image: ImageDimensions,
        window: ImageDimensions,
    ) -> Result<bool> {
        match action {
            ShortcutAction::ZoomIn => {
                self.zoom_in(image, window)?;
            }
            ShortcutAction::ZoomOut => {
                self.zoom_out(image, window)?;
            }
            ShortcutAction::FitToWindow => self.zoom = ZoomMode::FitToWindow,
            ShortcutAction::FitWidth => self.zoom = ZoomMode::FitWidth,
            ShortcutAction::FitHeight => self.zoom = ZoomMode::FitHeight,
            ShortcutAction::ActualSize => self.zoom = ZoomMode::ActualSize,
            ShortcutAction::RotateClockwise => self.rotation = self.rotation.clockwise(),
            ShortcutAction::RotateCounterClockwise => {
                self.rotation = self.rotation.counter_clockwise()
            }
            ShortcutAction::FlipHorizontal => self.flip_horizontal = !self.flip_horizontal,
            ShortcutAction::FlipVertical => self.flip_vertical = !self.flip_vertical,
            ShortcutAction::ToggleCheckerboard => {
                self.checkerboard.enabled = !self.checkerboard.enabled
            }
            ShortcutAction::ToggleSlideshow => self.slideshow.toggle_pause(),
            ShortcutAction::CompareOff => self.compare.set_mode(CompareMode::Off),
            ShortcutAction::CompareSplitVertical => {
                self.compare.set_mode(CompareMode::SplitVertical)
            }
            ShortcutAction::CompareSplitHorizontal => {
                self.compare.set_mode(CompareMode::SplitHorizontal)
            }
            ShortcutAction::CompareSideBySide => self.compare.set_mode(CompareMode::SideBySide),
            ShortcutAction::CompareBlink => self.compare.set_mode(CompareMode::Blink),
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{
        CompareMode, CompareState, Rotation, ShortcutAction, ShortcutBinding, ShortcutMap,
        SlideshowController, ViewportState, ZoomMode,
    };
    use crate::formats::ImageDimensions;

    fn dimensions(width: u32, height: u32) -> ImageDimensions {
        ImageDimensions { width, height }
    }

    #[test]
    fn fit_modes_account_for_rotation() {
        let mut viewport = ViewportState::default();
        assert_eq!(
            viewport.effective_scale(dimensions(200, 100), dimensions(100, 100)),
            0.5
        );
        viewport.rotation = Rotation::Deg90;
        assert_eq!(
            viewport.effective_scale(dimensions(200, 100), dimensions(100, 100)),
            0.5
        );
        viewport.zoom = ZoomMode::ActualSize;
        assert_eq!(
            viewport.effective_scale(dimensions(200, 100), dimensions(100, 100)),
            1.0
        );
    }

    #[test]
    fn wheel_zoom_is_clamped_and_pan_is_finite() {
        let mut viewport = ViewportState::default();
        viewport.set_custom_zoom(1.0).expect("initial zoom");
        viewport
            .zoom_wheel(1_000_000.0, dimensions(100, 100), dimensions(100, 100))
            .expect("wheel zoom");
        assert!(
            matches!(viewport.zoom, ZoomMode::Custom(scale) if scale == viewport.zoom_step.powf(10.0) && scale < viewport.max_zoom)
        );
        for _ in 0..10 {
            viewport
                .zoom_wheel(1_000_000.0, dimensions(100, 100), dimensions(100, 100))
                .expect("wheel zoom");
        }
        assert!(matches!(viewport.zoom, ZoomMode::Custom(scale) if scale == viewport.max_zoom));
        for _ in 0..10 {
            viewport
                .zoom_wheel(-1_000_000.0, dimensions(100, 100), dimensions(100, 100))
                .expect("wheel zoom");
        }
        assert!(matches!(viewport.zoom, ZoomMode::Custom(scale) if scale == viewport.min_zoom));
        assert!(viewport.pan_by(f32::NAN, 0.0).is_err());
        assert!(viewport.compare.set_split_position(1.1).is_err());
    }

    #[test]
    fn split_and_blink_compare_states_are_deterministic() {
        let mut compare = CompareState {
            mode: CompareMode::Blink,
            secondary_image: Some("after.png".into()),
            blink_interval: Duration::from_millis(100),
            ..CompareState::default()
        };
        assert!(compare.advance_blink(Duration::from_millis(150)));
        assert!(compare.show_secondary);
        compare.set_split_position(0.25).expect("split");
        assert_eq!(compare.split_position, 0.25);
    }

    #[test]
    fn slideshow_loops_shuffles_and_honors_non_looping_end() {
        let mut slideshow = SlideshowController::default();
        slideshow.set_shuffle(true, 4);
        slideshow.start(4);
        assert_eq!(slideshow.order.len(), 4);
        slideshow.set_shuffle(false, 4);
        slideshow.loop_playback = false;
        slideshow.start(2);
        assert_eq!(slideshow.next(), Some(1));
        assert_eq!(slideshow.next(), None);
        assert!(slideshow.paused);
        slideshow.loop_playback = true;
        slideshow.resume();
        assert_eq!(slideshow.next(), Some(0));
    }

    #[test]
    fn shortcut_bindings_round_trip_as_json_arrays() {
        let mut shortcuts = ShortcutMap::default();
        let binding = ShortcutBinding::new("K")
            .expect("key")
            .with_modifiers(true, false, false);
        shortcuts.bind(binding.clone(), ShortcutAction::ActualSize);
        let json = serde_json::to_string(&shortcuts).expect("JSON shortcuts");
        assert!(json.contains("\"key\":\"k\""));
        let restored: ShortcutMap = serde_json::from_str(&json).expect("restore shortcuts");
        assert_eq!(restored.action(&binding), Some(ShortcutAction::ActualSize));
    }

    #[test]
    fn custom_shortcuts_and_quick_actions_drive_view_state() {
        let mut shortcuts = ShortcutMap::default();
        let binding = ShortcutBinding::new("K")
            .expect("key")
            .with_modifiers(true, false, false);
        shortcuts.bind(binding.clone(), ShortcutAction::ActualSize);
        assert_eq!(shortcuts.action(&binding), Some(ShortcutAction::ActualSize));

        let mut viewport = ViewportState::default();
        assert!(viewport
            .apply_view_action(
                ShortcutAction::RotateClockwise,
                dimensions(10, 10),
                dimensions(10, 10),
            )
            .expect("view action"));
        assert_eq!(viewport.rotation, Rotation::Deg90);
        assert!(!viewport
            .apply_view_action(ShortcutAction::Open, dimensions(10, 10), dimensions(10, 10))
            .expect("non-view action"));
    }
}
