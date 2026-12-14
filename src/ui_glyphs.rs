//! Glyphs used in user-facing UI text.
//!
//! Every glyph here must be covered by egui's `Proportional` font family. The
//! `monochrome_emoji_fonts` feature in `Cargo.toml` installs the bundled
//! `NotoEmoji-Regular` and `emoji-icon-font` fallbacks that cover them;
//! `glyphs_resolve_in_proportional_font` fails when a glyph is added here that
//! the font stack cannot render.

pub const ADD: &str = "+";
pub const DELETE: &str = "🗑";
pub const PREVIOUS: &str = "⏮";
pub const NEXT: &str = "⏭";
pub const RECORD: &str = "⏺";
pub const STOP: &str = "⏹";
pub const PLAY: &str = "▶";
pub const PAUSE: &str = "⏸";
pub const LOOP: &str = "🔁";
pub const CLOSE: &str = "✖";

/// Every glyph constant that appears in user-facing UI text.
pub const ALL: &[&str] = &[
    ADD, DELETE, PREVIOUS, NEXT, RECORD, STOP, PLAY, PAUSE, LOOP, CLOSE,
];

#[cfg(test)]
mod tests {
    use super::ALL;

    #[test]
    fn glyphs_resolve_in_proportional_font() {
        let ctx = egui::Context::default();
        let font_id = egui::FontId::proportional(14.0);

        for &text in ALL {
            for c in text.chars().filter(|c| !c.is_ascii()) {
                assert!(
                    ctx.fonts_mut(|fonts| fonts.has_glyph(&font_id, c)),
                    "UI glyph {c:?} (U+{:04X}) is missing from the proportional font stack; \
                     install a bundled font that covers it or replace the glyph",
                    c as u32,
                );
            }
        }
    }
}
