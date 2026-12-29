//! Glyphs used in user-facing UI text.
//!
//! Every glyph here must be covered by egui's `Proportional` font family. The
//! `monochrome_emoji_fonts` feature in `Cargo.toml` installs the bundled
//! `NotoEmoji-Regular` and `emoji-icon-font` fallbacks that cover them;
//! `glyphs_resolve_in_proportional_font` fails when a glyph is added here that
//! the font stack cannot render.

/// Declare the glyph constants and build `ALL` from the same list, so a new
/// constant cannot be added without also being checked.
macro_rules! define_glyphs {
    ($($name:ident => $value:literal),* $(,)?) => {
        $(pub const $name: &str = $value;)*

        /// Every glyph constant that appears in user-facing UI text.
        pub const ALL: &[&str] = &[$($name),*];
    };
}

define_glyphs! {
    ADD => "+",
    DELETE => "🗑",
    PREVIOUS => "⏮",
    NEXT => "⏭",
    RECORD => "⏺",
    STOP => "⏹",
    PLAY => "▶",
    PAUSE => "⏸",
    LOOP => "🔁",
    CLOSE => "✖",
    TAU => "τ",
    TAU_UP => "τ⬆",
    TAU_DOWN => "τ⬇",
    DEGREE => "°",
    // Inbox tray: receive streams.
    INBOX => "📥",
    // Outbox tray: transmit streams.
    OUTBOX => "📤",
    PANEL_HARDWARE => "📻",
    PANEL_PROCESSORS => "⚙",
    PANEL_MAP => "🗺",
}

#[cfg(test)]
mod tests {
    use super::ALL;
    use std::path::{Path, PathBuf};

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

    #[test]
    fn inline_ui_glyphs_resolve_in_proportional_font() {
        let ctx = egui::Context::default();
        let font_id = egui::FontId::proportional(14.0);

        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rust_files(&src_dir, &mut files);
        files.sort();
        assert!(
            !files.is_empty(),
            "no Rust sources found under {}",
            src_dir.display()
        );

        for path in files {
            // The glyphs declared in this file are covered by the ALL test.
            if path.file_name().and_then(|name| name.to_str()) == Some("ui_glyphs.rs") {
                continue;
            }
            let source = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
            for c in non_ascii_chars_in_string_literals(&source) {
                assert!(
                    ctx.fonts_mut(|fonts| fonts.has_glyph(&font_id, c)),
                    "non-ASCII glyph {c:?} (U+{:04X}) in a string literal in {} is missing \
                     from the proportional font stack; centralize it in ui_glyphs or install \
                     a bundled font that covers it",
                    c as u32,
                    path.display(),
                );
            }
        }
    }

    fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rust_files(&path, out);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    /// Non-ASCII characters that appear inside string literals, ignoring
    /// comments and char literals.
    fn non_ascii_chars_in_string_literals(source: &str) -> Vec<char> {
        let bytes = source.as_bytes();
        let mut chars = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'/' if bytes.get(i + 1) == Some(&b'/') => {
                    i += 2;
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                }
                b'/' if bytes.get(i + 1) == Some(&b'*') => {
                    i += 2;
                    let mut depth = 1usize;
                    while i < bytes.len() && depth > 0 {
                        if bytes.get(i) == Some(&b'/') && bytes.get(i + 1) == Some(&b'*') {
                            depth += 1;
                            i += 2;
                        } else if bytes.get(i) == Some(&b'*') && bytes.get(i + 1) == Some(&b'/') {
                            depth -= 1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                }
                b'\'' => {
                    if let Some(len) = char_literal_len(&source[i..]) {
                        i += len;
                    } else {
                        i += 1;
                    }
                }
                b'r' => {
                    if let Some((hashes, prefix_len)) = raw_string_prefix(&source[i..]) {
                        i += prefix_len + 1; // skip `r###`
                        while i < bytes.len() {
                            if bytes[i] == b'"' {
                                let end = i + 1 + hashes;
                                if end <= bytes.len()
                                    && bytes[i + 1..end].iter().all(|&b| b == b'#')
                                {
                                    i = end;
                                    break;
                                }
                            }
                            let ch = next_char(source, i);
                            if !ch.is_ascii() {
                                chars.push(ch);
                            }
                            i += ch.len_utf8();
                        }
                    } else {
                        i += 1;
                    }
                }
                b'"' => {
                    i += 1;
                    while i < bytes.len() {
                        match bytes[i] {
                            b'\\' => i += 2,
                            b'"' => {
                                i += 1;
                                break;
                            }
                            _ => {
                                let ch = next_char(source, i);
                                if !ch.is_ascii() {
                                    chars.push(ch);
                                }
                                i += ch.len_utf8();
                            }
                        }
                    }
                }
                _ => i += 1,
            }
        }
        chars
    }

    fn next_char(source: &str, i: usize) -> char {
        source[i..]
            .chars()
            .next()
            .expect("index is always on a UTF-8 boundary")
    }

    /// Return the byte length of a char literal at the start of `s`, or `None`
    /// for a lifetime such as `'a`.
    fn char_literal_len(s: &str) -> Option<usize> {
        let bytes = s.as_bytes();
        if bytes.get(1) == Some(&b'\\') {
            let mut i = 2;
            while i < bytes.len() && bytes[i] != b'\'' {
                i += 1;
            }
            return (i < bytes.len()).then_some(i + 1);
        }
        let ch = s[1..].chars().next()?;
        let end = 1 + ch.len_utf8();
        (bytes.get(end) == Some(&b'\'')).then_some(end + 1)
    }

    /// Return `(hash_count, prefix_len)` for a raw string starting at `s`, or
    /// `None` when `s` does not start with `r"`, `r#"`, and so on.
    fn raw_string_prefix(s: &str) -> Option<(usize, usize)> {
        let bytes = s.as_bytes();
        if bytes.first() != Some(&b'r') {
            return None;
        }
        let mut i = 1;
        while bytes.get(i) == Some(&b'#') {
            i += 1;
        }
        (bytes.get(i) == Some(&b'"')).then(|| (i - 1, i))
    }
}
