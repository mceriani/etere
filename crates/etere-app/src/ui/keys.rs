//! Keyboard: Left/Right arrows move the VFO one tuning step, Shift ten;
//! Up/Down, PageUp/PageDown (10 rows) and Home/End move through the list of
//! the right-hand panel (favourites or scan results).
//!
//! The key events are taken out of egui's raw input before the frame runs
//! (unless a text field has the focus), so sliders, combo boxes or scroll
//! areas that happen to have the focus do not react to them too. Key
//! auto-repeat from the OS arrives as further `pressed` events, so holding a
//! key keeps tuning / moving.

use eframe::egui::{Context, Event, Key, Modifiers, RawInput, Rect};

/// A move through a list, at most one per frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowMove {
    /// Rows forward (positive) or back.
    By(i64),
    First,
    Last,
}

/// What the keys of one frame asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyInput {
    /// Tuning steps (Left / Right).
    pub steps: i64,
    /// List move (the last list key of the frame).
    pub row: Option<RowMove>,
}

/// Called from `App::raw_input_hook`: unless a text field has the keyboard
/// focus, takes the tuning and list keys out of `raw`. `readout`: the
/// frequency readout's rect in the last frame; while the pointer is over it
/// Up / Down stay with egui (they change the hovered digit there).
pub fn hook(ctx: &Context, raw: &mut RawInput, readout: Option<Rect>) -> KeyInput {
    if ctx.text_edit_focused() {
        return KeyInput::default();
    }
    let pointer = raw
        .events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::PointerMoved(p) => Some(*p),
            _ => None,
        })
        .or_else(|| ctx.input(|i| i.pointer.hover_pos()));
    let over_readout = matches!((readout, pointer), (Some(r), Some(p)) if r.contains(p));
    let steps = take_tuning_keys(&mut raw.events);
    let row = take_list_keys(&mut raw.events, over_readout);
    KeyInput { steps, row }
}

fn plain(m: &Modifiers) -> bool {
    !(m.ctrl || m.alt || m.command || m.mac_cmd)
}

/// Removes Left/Right arrow presses (including auto-repeats) and their
/// releases from `events` and returns the net number of tuning steps.
/// Arrows with Ctrl / Alt / Cmd are left alone.
pub fn take_tuning_keys(events: &mut Vec<Event>) -> i64 {
    let mut steps = 0i64;
    events.retain(|e| {
        let Event::Key { key, pressed, modifiers, .. } = e else { return true };
        let dir = match key {
            Key::ArrowLeft => -1,
            Key::ArrowRight => 1,
            _ => return true,
        };
        if !plain(modifiers) {
            return true;
        }
        if *pressed {
            steps += dir * if modifiers.shift { 10 } else { 1 };
        }
        false
    });
    steps
}

/// Removes the list keys (Up / Down, PageUp / PageDown, Home / End; presses,
/// repeats and releases) from `events` and returns the last move pressed:
/// one move per frame at most. With Ctrl / Alt / Cmd they are left alone;
/// `keep_vertical` leaves Up / Down alone (pointer over the readout).
pub fn take_list_keys(events: &mut Vec<Event>, keep_vertical: bool) -> Option<RowMove> {
    let mut mv = None;
    events.retain(|e| {
        let Event::Key { key, pressed, modifiers, .. } = e else { return true };
        let m = match key {
            Key::ArrowUp if !keep_vertical => RowMove::By(-1),
            Key::ArrowDown if !keep_vertical => RowMove::By(1),
            Key::PageUp => RowMove::By(-10),
            Key::PageDown => RowMove::By(10),
            Key::Home => RowMove::First,
            Key::End => RowMove::Last,
            _ => return true,
        };
        if !plain(modifiers) {
            return true;
        }
        if *pressed {
            mv = Some(m);
        }
        false
    });
    mv
}

/// The index a list move lands on in a list of `len` rows, from the row at
/// `at` (none: no row chosen yet, forward goes to the first row, back to the
/// last). Clamped at the ends (no wrap). None for an empty list.
pub fn move_index(at: Option<usize>, len: usize, mv: RowMove) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let last = len as i64 - 1;
    Some(match (mv, at) {
        (RowMove::First, _) => 0,
        (RowMove::Last, _) => last as usize,
        (RowMove::By(d), Some(i)) => (i.min(last as usize) as i64 + d).clamp(0, last) as usize,
        (RowMove::By(d), None) => {
            if d < 0 {
                last as usize
            } else {
                0
            }
        }
    })
}

/// `--keys` names: "up", "down", "pageup", "pagedown", "home", "end", "left",
/// "right" (also "su", "giu", ...).
pub fn parse_key(s: &str) -> Option<Key> {
    Some(match s.trim().to_ascii_lowercase().as_str() {
        "up" | "su" => Key::ArrowUp,
        "down" | "giu" | "giù" => Key::ArrowDown,
        "pageup" | "pgup" => Key::PageUp,
        "pagedown" | "pgdn" | "pgdown" => Key::PageDown,
        "home" | "inizio" => Key::Home,
        "end" | "fine" => Key::End,
        "left" | "sinistra" => Key::ArrowLeft,
        "right" | "destra" => Key::ArrowRight,
        "tab" => Key::Tab,
        "enter" | "invio" => Key::Enter,
        "escape" | "esc" => Key::Escape,
        "backspace" => Key::Backspace,
        _ => return None,
    })
}

/// A press and its release, as the window would receive them.
pub fn press(key: Key) -> [Event; 2] {
    let ev = |pressed| Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE };
    [ev(true), ev(false)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::Pos2;

    fn moved(x: f32, y: f32) -> Event {
        Event::PointerMoved(Pos2::new(x, y))
    }

    fn key(key: Key, pressed: bool, repeat: bool, modifiers: Modifiers) -> Event {
        Event::Key { key, physical_key: None, pressed, repeat, modifiers }
    }

    #[test]
    fn held_key_repeats_and_shift_is_ten() {
        let none = Modifiers::NONE;
        // Right held: first press plus 5 OS repeats, then release.
        let mut ev = vec![key(Key::ArrowRight, true, false, none)];
        for _ in 0..5 {
            ev.push(key(Key::ArrowRight, true, true, none));
        }
        ev.push(key(Key::ArrowRight, false, false, none));
        ev.push(key(Key::ArrowUp, true, false, none));
        ev.push(Event::Text("x".into()));
        assert_eq!(take_tuning_keys(&mut ev), 6);
        // Only the up arrow and the text are left for egui.
        assert_eq!(ev.len(), 2);

        let mut ev = vec![
            key(Key::ArrowLeft, true, false, Modifiers::SHIFT),
            key(Key::ArrowLeft, true, true, Modifiers::SHIFT),
            key(Key::ArrowRight, true, false, none),
        ];
        assert_eq!(take_tuning_keys(&mut ev), -19);
        assert!(ev.is_empty());

        let mut ev = vec![key(Key::ArrowRight, true, false, Modifiers::CTRL)];
        assert_eq!(take_tuning_keys(&mut ev), 0);
        assert_eq!(ev.len(), 1);
    }

    #[test]
    fn list_keys_one_move_per_frame() {
        let none = Modifiers::NONE;
        // Down held with three repeats in one frame: one row only.
        let mut ev = vec![
            key(Key::ArrowDown, true, false, none),
            key(Key::ArrowDown, true, true, none),
            key(Key::ArrowDown, true, true, none),
            key(Key::ArrowDown, false, false, none),
            Event::Text("x".into()),
        ];
        assert_eq!(take_list_keys(&mut ev, false), Some(RowMove::By(1)));
        assert_eq!(ev.len(), 1);
        // The last key of the frame wins.
        let mut ev = vec![key(Key::PageDown, true, false, none), key(Key::Home, true, false, none)];
        assert_eq!(take_list_keys(&mut ev, false), Some(RowMove::First));
        let mut ev = vec![key(Key::End, true, false, none), key(Key::PageUp, true, false, none)];
        assert_eq!(take_list_keys(&mut ev, false), Some(RowMove::By(-10)));
        // Ctrl / Alt: left to egui.
        let mut ev = vec![key(Key::ArrowUp, true, false, Modifiers::CTRL), key(Key::End, true, false, Modifiers::ALT)];
        assert_eq!(take_list_keys(&mut ev, false), None);
        assert_eq!(ev.len(), 2);
        // Over the readout Up / Down stay with egui, Home still moves.
        let mut ev = vec![key(Key::ArrowUp, true, false, none), key(Key::Home, true, false, none)];
        assert_eq!(take_list_keys(&mut ev, true), Some(RowMove::First));
        assert_eq!(ev.len(), 1);
        // Release only: taken, no move.
        let mut ev = vec![key(Key::ArrowDown, false, false, none)];
        assert_eq!(take_list_keys(&mut ev, false), None);
        assert!(ev.is_empty());
    }

    #[test]
    fn move_index_ends_and_no_selection() {
        use RowMove::*;
        assert_eq!(move_index(None, 0, By(1)), None);
        assert_eq!(move_index(None, 5, By(1)), Some(0));
        assert_eq!(move_index(None, 5, By(10)), Some(0));
        assert_eq!(move_index(None, 5, By(-1)), Some(4));
        assert_eq!(move_index(Some(2), 5, By(1)), Some(3));
        assert_eq!(move_index(Some(4), 5, By(1)), Some(4));
        assert_eq!(move_index(Some(0), 5, By(-1)), Some(0));
        assert_eq!(move_index(Some(1), 25, By(10)), Some(11));
        assert_eq!(move_index(Some(20), 25, By(10)), Some(24));
        assert_eq!(move_index(Some(3), 25, By(-10)), Some(0));
        assert_eq!(move_index(Some(3), 5, First), Some(0));
        assert_eq!(move_index(Some(1), 5, Last), Some(4));
        // A cursor past the end (rows removed) is clamped first.
        assert_eq!(move_index(Some(9), 5, By(-1)), Some(3));
        assert_eq!(parse_key("PageDown"), Some(Key::PageDown));
        assert_eq!(parse_key("giù"), Some(Key::ArrowDown));
        assert_eq!(parse_key("x"), None);
    }

    /// Drives a real egui context: with a focused text field the arrows stay
    /// with egui (they move the text cursor), without one they tune / move.
    #[test]
    fn text_field_focus_blocks_tuning() {
        use eframe::egui::{self, TextEdit};
        let ctx = egui::Context::default();
        let mut text = String::from("145,5");
        let mut focus = true;
        let frame = |ctx: &egui::Context, focus: bool, text: &mut String| {
            let mut out = ctx.run_ui(RawInput::default(), |ui| {
                let r = ui.add(TextEdit::singleline(text));
                if focus {
                    r.request_focus();
                } else {
                    r.surrender_focus();
                }
            });
            out.textures_delta.clear();
        };
        frame(&ctx, focus, &mut text);
        frame(&ctx, focus, &mut text);
        let ev = vec![key(Key::ArrowRight, true, false, Modifiers::NONE), key(Key::ArrowDown, true, false, Modifiers::NONE)];
        let mut raw = RawInput { events: ev.clone(), ..Default::default() };
        assert_eq!(hook(&ctx, &mut raw, None), KeyInput::default());
        assert_eq!(raw.events.len(), 2);

        focus = false;
        frame(&ctx, focus, &mut text);
        frame(&ctx, focus, &mut text);
        let mut raw = RawInput { events: vec![key(Key::ArrowRight, true, false, Modifiers::SHIFT), key(Key::ArrowDown, true, false, Modifiers::NONE)], ..Default::default() };
        assert_eq!(hook(&ctx, &mut raw, None), KeyInput { steps: 10, row: Some(RowMove::By(1)) });
        assert!(raw.events.is_empty());

        // Pointer over the readout: Down stays with egui (the digit).
        let r = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(100.0, 40.0));
        let mut raw = RawInput { events: vec![moved(50.0, 20.0), key(Key::ArrowDown, true, false, Modifiers::NONE)], ..Default::default() };
        assert_eq!(hook(&ctx, &mut raw, Some(r)), KeyInput::default());
        assert_eq!(raw.events.len(), 2);
    }
}
