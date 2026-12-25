//! Large frequency readout, editable digit by digit:
//! - mouse wheel over a digit: +/- one unit of that digit;
//! - click on the upper / lower half of a digit: +/- one unit;
//! - up / down arrows while hovering: +/- one unit;
//! - typing digits while hovering: overwrites from that digit rightwards;
//! - double click: free text entry ("145,5", "433.92M", "145500 k").

use eframe::egui::{self, Align2, CornerRadius, FontId, Key, Rect, Sense, Ui, Vec2};

use super::fmt::parse_freq;
use super::theme;

const DIGITS: usize = 10; // up to 9.999.999.999 Hz

#[derive(Default)]
pub struct FreqReadout {
    editing: bool,
    text: String,
    /// Digit that the next typed number overwrites (0 = most significant).
    type_cursor: Option<usize>,
    wheel_acc: f32,
    /// Where the readout was drawn in the last frame: while the pointer is
    /// over it, Up / Down change the hovered digit instead of moving
    /// through the lists (see `keys::hook`).
    pub rect: Option<Rect>,
}

fn pow10(i: usize) -> f64 {
    10f64.powi((DIGITS - 1 - i) as i32)
}

impl FreqReadout {
    /// Shows the readout; returns a new frequency if the user changed it.
    /// `flagged`: draw the digits in the warning colour (frequency outside
    /// the board's range).
    pub fn show(&mut self, ui: &mut Ui, hz: f64, flagged: bool) -> Option<f64> {
        if self.editing {
            self.rect = None;
            return self.show_editor(ui);
        }
        let font = FontId::monospace(30.0);
        let small = FontId::proportional(15.0);
        let char_w = ui.ctx().fonts_mut(|f| f.glyph_width(&font, '0'));
        let sep_w = char_w * 0.55;
        let height = 40.0;
        let unit_w = 34.0;
        let width = DIGITS as f32 * char_w + 3.0 * sep_w + unit_w + 8.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
        self.rect = Some(rect);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(6), theme::READOUT_BG);

        let value = hz.round().max(0.0) as u64;
        let digits: Vec<u8> = (0..DIGITS)
            .map(|i| ((value / 10u64.pow((DIGITS - 1 - i) as u32)) % 10) as u8)
            .collect();
        let first_nz = digits.iter().position(|&d| d != 0).unwrap_or(DIGITS - 1);

        let mut x = rect.left() + 6.0;
        let mid_y = rect.center().y;
        let mut result: Option<f64> = None;
        let mut any_hover = false;
        for (i, &d) in digits.iter().enumerate() {
            let r = Rect::from_min_size(egui::pos2(x, rect.top() + 3.0), Vec2::new(char_w, height - 6.0));
            let id = resp.id.with(i);
            let dr = ui.interact(r, id, Sense::click());
            let active = i >= first_nz;
            let hovered = dr.hovered();
            let is_cursor = self.type_cursor == Some(i);
            if hovered || is_cursor {
                any_hover |= hovered;
                let bg = if is_cursor { theme::ACCENT_DIM } else { theme::READOUT_HOVER };
                painter.rect_filled(r, CornerRadius::same(3), bg);
            }
            let color = match (active, flagged) {
                (true, false) => theme::READOUT_FG,
                (true, true) => theme::WARN,
                (false, _) => theme::READOUT_DIM,
            };
            painter.text(egui::pos2(r.center().x, mid_y), Align2::CENTER_CENTER, (b'0' + d) as char, font.clone(), color);

            if hovered {
                let step = pow10(i);
                let mut delta = 0.0;
                // Wheel: one unit per notch.
                let notches = wheel_notches(ui, &mut self.wheel_acc);
                delta += notches as f64 * step;
                if dr.clicked() {
                    if let Some(p) = dr.interact_pointer_pos() {
                        delta += if p.y < r.center().y { step } else { -step };
                    }
                }
                ui.input(|inp| {
                    if inp.key_pressed(Key::ArrowUp) {
                        delta += step;
                    }
                    if inp.key_pressed(Key::ArrowDown) {
                        delta -= step;
                    }
                });
                if delta != 0.0 {
                    result = Some(hz + delta);
                }
                // Typed digits overwrite from the hovered digit rightwards.
                if !ui.ctx().egui_wants_keyboard_input() {
                    let typed: Vec<u8> = ui.input(|inp| {
                        inp.events
                            .iter()
                            .filter_map(|e| match e {
                                egui::Event::Text(t) => Some(t.clone()),
                                _ => None,
                            })
                            .flat_map(|t| t.into_bytes())
                            .filter(u8::is_ascii_digit)
                            .collect()
                    });
                    let mut v = result.unwrap_or(hz).round();
                    for b in typed {
                        let pos = self.type_cursor.unwrap_or(i);
                        let cur = ((v as u64) / 10u64.pow((DIGITS - 1 - pos) as u32)) % 10;
                        v += ((b - b'0') as f64 - cur as f64) * pow10(pos);
                        self.type_cursor = Some((pos + 1).min(DIGITS - 1));
                        result = Some(v);
                    }
                }
                if dr.double_clicked() {
                    self.start_editing(hz);
                    result = None;
                }
            }
            x += char_w;
            if i == 0 || i == 3 || i == 6 {
                let dot_color = if i + 1 > first_nz { theme::READOUT_FG } else { theme::READOUT_DIM };
                painter.text(egui::pos2(x + sep_w * 0.5, mid_y + 6.0), Align2::CENTER_CENTER, ".", font.clone(), dot_color);
                x += sep_w;
            }
        }
        painter.text(egui::pos2(x + 6.0, mid_y + 5.0), Align2::LEFT_CENTER, "Hz", small, theme::READOUT_DIM);
        if !any_hover && !resp.hovered() {
            self.type_cursor = None;
            self.wheel_acc = 0.0;
        }
        if resp.double_clicked() {
            self.start_editing(hz);
        }
        resp.on_hover_text(
            "Wheel or click (upper/lower half) on a digit to change it; type the numbers over a digit; \
             double click to type the frequency.",
        );
        result
    }

    fn start_editing(&mut self, hz: f64) {
        self.editing = true;
        self.text = super::fmt::num(hz / 1e6, 6);
        self.type_cursor = None;
    }

    fn show_editor(&mut self, ui: &mut Ui) -> Option<f64> {
        let mut out = None;
        ui.horizontal(|ui| {
            let te = egui::TextEdit::singleline(&mut self.text)
                .font(FontId::monospace(24.0))
                .desired_width(230.0)
                .hint_text("es. 145,5 o 433.92M");
            let r = ui.add(te);
            if !r.has_focus() && !r.lost_focus() {
                r.request_focus();
            }
            ui.label("MHz");
            let enter = ui.input(|i| i.key_pressed(Key::Enter));
            let esc = ui.input(|i| i.key_pressed(Key::Escape));
            if esc {
                self.editing = false;
            } else if enter || ui.button("Set").clicked() {
                if let Some(v) = parse_freq(&self.text) {
                    out = Some(v);
                    self.editing = false;
                }
            } else if r.lost_focus() {
                self.editing = false;
            }
            if parse_freq(&self.text).is_none() && !self.text.is_empty() {
                ui.colored_label(theme::WARN, "invalid frequency");
            }
        });
        out
    }
}

/// Whole wheel notches over the hovered widget this frame (line or pixel
/// deltas from touchpads accumulated).
pub fn wheel_notches(ui: &Ui, acc: &mut f32) -> i32 {
    ui.input(|inp| {
        for e in &inp.events {
            if let egui::Event::MouseWheel { unit, delta, .. } = e {
                *acc += match unit {
                    egui::MouseWheelUnit::Line => delta.y,
                    egui::MouseWheelUnit::Page => delta.y * 3.0,
                    egui::MouseWheelUnit::Point => delta.y / 40.0,
                };
            }
        }
    });
    let n = acc.trunc();
    *acc -= n;
    n as i32
}
