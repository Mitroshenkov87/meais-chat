use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorRgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl ColorRgba {
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub const fn from_rgb_u8(r: u8, g: u8, b: u8) -> Self {
        Self::new(
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            1.0,
        )
    }

    pub const fn with_alpha(mut self, alpha: f32) -> Self {
        self.a = alpha;
        self
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpacingScale {
    pub xxs: f32,
    pub xs: f32,
    pub sm: f32,
    pub md: f32,
    pub lg: f32,
    pub xl: f32,
    pub xxl: f32,
}

impl Default for SpacingScale {
    fn default() -> Self {
        Self {
            xxs: 2.0,
            xs: 4.0,
            sm: 8.0,
            md: 12.0,
            lg: 16.0,
            xl: 24.0,
            xxl: 32.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypographyScale {
    pub font_family: String,
    pub monospace_family: String,
    pub caption: f32,
    pub body: f32,
    pub subtitle: f32,
    pub title: f32,
    pub headline: f32,
    pub line_height: f32,
}

impl Default for TypographyScale {
    fn default() -> Self {
        Self {
            font_family: "system-ui".into(),
            monospace_family: "monospace".into(),
            caption: 11.0,
            body: 14.0,
            subtitle: 16.0,
            title: 20.0,
            headline: 28.0,
            line_height: 1.4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeTokens {
    pub mode: ThemeMode,
    pub background: ColorRgba,
    pub surface: ColorRgba,
    pub surface_raised: ColorRgba,
    pub text_primary: ColorRgba,
    pub text_secondary: ColorRgba,
    pub accent: ColorRgba,
    pub accent_hover: ColorRgba,
    pub border: ColorRgba,
    pub success: ColorRgba,
    pub warning: ColorRgba,
    pub error: ColorRgba,
    pub selection: ColorRgba,
    pub spacing: SpacingScale,
    pub typography: TypographyScale,
}

impl ThemeTokens {
    pub fn dark() -> Self {
        Self {
            mode: ThemeMode::Dark,
            background: ColorRgba::from_rgb_u8(18, 20, 24),
            surface: ColorRgba::from_rgb_u8(27, 30, 36),
            surface_raised: ColorRgba::from_rgb_u8(38, 42, 50),
            text_primary: ColorRgba::from_rgb_u8(236, 238, 242),
            text_secondary: ColorRgba::from_rgb_u8(164, 171, 183),
            accent: ColorRgba::from_rgb_u8(99, 148, 255),
            accent_hover: ColorRgba::from_rgb_u8(130, 170, 255),
            border: ColorRgba::from_rgb_u8(57, 63, 73),
            success: ColorRgba::from_rgb_u8(78, 201, 143),
            warning: ColorRgba::from_rgb_u8(236, 181, 82),
            error: ColorRgba::from_rgb_u8(239, 105, 112),
            selection: ColorRgba::from_rgb_u8(52, 86, 145).with_alpha(0.65),
            spacing: SpacingScale::default(),
            typography: TypographyScale::default(),
        }
    }

    pub fn light() -> Self {
        Self {
            mode: ThemeMode::Light,
            background: ColorRgba::from_rgb_u8(246, 247, 249),
            surface: ColorRgba::from_rgb_u8(255, 255, 255),
            surface_raised: ColorRgba::from_rgb_u8(238, 241, 245),
            text_primary: ColorRgba::from_rgb_u8(30, 34, 41),
            text_secondary: ColorRgba::from_rgb_u8(92, 101, 115),
            accent: ColorRgba::from_rgb_u8(45, 102, 214),
            accent_hover: ColorRgba::from_rgb_u8(34, 82, 181),
            border: ColorRgba::from_rgb_u8(207, 213, 222),
            success: ColorRgba::from_rgb_u8(31, 139, 88),
            warning: ColorRgba::from_rgb_u8(166, 112, 20),
            error: ColorRgba::from_rgb_u8(190, 55, 65),
            selection: ColorRgba::from_rgb_u8(174, 203, 250).with_alpha(0.75),
            spacing: SpacingScale::default(),
            typography: TypographyScale::default(),
        }
    }

    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Light => Self::light(),
            ThemeMode::Dark => Self::dark(),
        }
    }
}
