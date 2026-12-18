//! Document-to-screen viewport geometry shared by the core and UI.

#[derive(Clone, Debug)]
pub struct Viewport {
    pub translation_x: f64,
    pub translation_y: f64,
    pub scale_x: f64,
    pub scale_y: f64,
}

impl Viewport {
    pub fn new() -> Self {
        Self {
            translation_x: 0.0,
            translation_y: 0.0,
            scale_x: 1e3,  // X is time
            scale_y: 1e-3, // Y is frequency
        }
    }

    // X axis is time
    pub fn screen_space_x(&self, time: f64) -> f32 {
        (time * self.scale_x + self.translation_x) as f32
    }
    // Y axis is frequency (negated so high frequencies are at top)
    pub fn screen_space_y(&self, freq: f64) -> f32 {
        (-freq * self.scale_y + self.translation_y) as f32
    }
    pub fn canvas_x(&self, x: f32) -> f64 {
        (x as f64 - self.translation_x) / self.scale_x
    }
    pub fn canvas_y(&self, y: f32) -> f64 {
        -(y as f64 - self.translation_y) / self.scale_y
    }
}
