//! `--keys` script of automated runs: key presses and pointer actions,
//! injected as egui events in the raw-input hook (see
//! `EtereApp::inject_script`), one action every few frames, as the window
//! would receive them from the keyboard and the mouse. Coordinates are in
//! logical points of the window.
//!
//! Steps, separated by commas: a key name (`up`, `down`, `pageup`,
//! `pagedown`, `home`, `end`, `left`, `right`, `tab`, `enter`, `escape`,
//! `backspace`), `click@x,y`, `dclick@x,y` (double click), `move@x,y`,
//! `drag@x1,y1>x2,y2`, `wheel@x,y,n` (n notches, positive = away from the
//! user), `text:...` (typed into the focused field; it may contain commas)
//! and `wait:ms`.

use std::collections::VecDeque;

use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2};

use super::keys;

#[derive(Clone, Debug, PartialEq)]
pub enum ScriptStep {
    Key(Key),
    Click(Pos2),
    DoubleClick(Pos2),
    Move(Pos2),
    Drag(Pos2, Pos2),
    Wheel(Pos2, i32),
    Text(String),
    Wait(u32),
}

/// What one frame of the script does.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Events(Vec<Event>),
    /// Milliseconds with nothing injected.
    Wait(u32),
    /// Marks the end of a step (counted for the summary).
    StepDone,
}

/// After a pointer move, before a button or the wheel: the window has
/// drawn a few frames with the pointer there (hover state settled).
const SETTLE_MS: u32 = 200;

const NAMES: [&str; 7] = ["click@", "dclick@", "move@", "drag@", "wheel@", "text:", "wait:"];

fn starts_step(t: &str) -> bool {
    let l = t.trim().to_ascii_lowercase();
    keys::parse_key(&l).is_some() || NAMES.iter().any(|n| l.starts_with(n))
}

const HELP: &str = "keys (up, down, pageup, pagedown, home, end, left, right, tab, enter, escape, backspace), \
click@x,y, dclick@x,y, move@x,y, drag@x1,y1>x2,y2, wheel@x,y,n, text:..., wait:ms";

fn point(s: &str) -> Option<Pos2> {
    let mut it = s.split(',').map(|v| v.trim().parse::<f32>().ok());
    match (it.next().flatten(), it.next().flatten(), it.next()) {
        (Some(x), Some(y), None) => Some(Pos2::new(x, y)),
        _ => None,
    }
}

fn step(t: &str) -> Option<ScriptStep> {
    let l = t.trim();
    let low = l.to_ascii_lowercase();
    if let Some(k) = keys::parse_key(&low) {
        return Some(ScriptStep::Key(k));
    }
    let (name, rest) = l.split_once(['@', ':'])?;
    Some(match name.to_ascii_lowercase().as_str() {
        "click" => ScriptStep::Click(point(rest)?),
        "dclick" => ScriptStep::DoubleClick(point(rest)?),
        "move" => ScriptStep::Move(point(rest)?),
        "drag" => {
            let (a, b) = rest.split_once('>')?;
            ScriptStep::Drag(point(a)?, point(b)?)
        }
        "wheel" => {
            let (p, n) = rest.rsplit_once(',')?;
            ScriptStep::Wheel(point(p)?, n.trim().parse().ok().filter(|n: &i32| *n != 0 && n.abs() <= 50)?)
        }
        "text" => {
            // The text as written after "text:" (spaces kept).
            let at = t.find(':')?;
            ScriptStep::Text(t[at + 1..].to_string())
        }
        "wait" => ScriptStep::Wait(rest.trim().parse().ok().filter(|ms: &u32| *ms <= 60_000)?),
        _ => return None,
    })
}

/// `--keys`: the steps of the script. A piece between commas that does not
/// start a step belongs to the previous one (the numbers of `click@x,y`,
/// commas inside `text:`).
pub fn parse_script(s: &str) -> Result<Vec<ScriptStep>, String> {
    let mut parts: Vec<String> = Vec::new();
    for p in s.split(',') {
        match parts.last_mut() {
            Some(last) if !starts_step(p) => {
                last.push(',');
                last.push_str(p);
            }
            _ => parts.push(p.to_string()),
        }
    }
    parts
        .iter()
        .filter(|p| !p.trim().is_empty())
        .map(|p| step(p).ok_or_else(|| format!("--keys: invalid step: {} ({HELP})", p.trim())))
        .collect()
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE }
}

/// The frames of one step.
pub fn actions(s: &ScriptStep, out: &mut VecDeque<Action>) {
    let ev = |e: Vec<Event>| Action::Events(e);
    match s {
        ScriptStep::Key(k) => out.push_back(ev(keys::press(*k).to_vec())),
        ScriptStep::Move(p) => out.push_back(ev(vec![Event::PointerMoved(*p)])),
        ScriptStep::Click(p) => {
            out.push_back(ev(vec![Event::PointerMoved(*p)]));
            out.push_back(Action::Wait(SETTLE_MS));
            out.push_back(ev(vec![button(*p, true)]));
            out.push_back(ev(vec![button(*p, false)]));
        }
        ScriptStep::DoubleClick(p) => {
            out.push_back(ev(vec![Event::PointerMoved(*p)]));
            out.push_back(Action::Wait(SETTLE_MS));
            out.push_back(ev(vec![button(*p, true), button(*p, false)]));
            out.push_back(ev(vec![button(*p, true), button(*p, false)]));
        }
        ScriptStep::Drag(a, b) => {
            out.push_back(ev(vec![Event::PointerMoved(*a)]));
            out.push_back(Action::Wait(SETTLE_MS));
            out.push_back(ev(vec![button(*a, true)]));
            const N: usize = 8;
            for i in 1..=N {
                out.push_back(ev(vec![Event::PointerMoved(a.lerp(*b, i as f32 / N as f32))]));
            }
            out.push_back(ev(vec![button(*b, false)]));
        }
        ScriptStep::Wheel(p, n) => {
            out.push_back(ev(vec![Event::PointerMoved(*p)]));
            out.push_back(Action::Wait(SETTLE_MS));
            for _ in 0..n.unsigned_abs() {
                out.push_back(ev(vec![Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Line,
                    delta: egui::vec2(0.0, n.signum() as f32),
                    phase: egui::TouchPhase::Move,
                    source: egui::MouseWheelSource::Wheel,
                    modifiers: Modifiers::NONE,
                }]));
            }
        }
        ScriptStep::Text(t) => out.push_back(ev(vec![Event::Text(t.clone())])),
        ScriptStep::Wait(ms) => out.push_back(Action::Wait(*ms)),
    }
    out.push_back(Action::StepDone);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_parses_points_text_and_keys() {
        let s = parse_script("down,click@10,20.5,text:45,4642,wheel@5,6,-2,drag@1,2>3,4,wait:500,tab,dclick@7,8").unwrap();
        assert_eq!(
            s,
            vec![
                ScriptStep::Key(Key::ArrowDown),
                ScriptStep::Click(Pos2::new(10.0, 20.5)),
                ScriptStep::Text("45,4642".into()),
                ScriptStep::Wheel(Pos2::new(5.0, 6.0), -2),
                ScriptStep::Drag(Pos2::new(1.0, 2.0), Pos2::new(3.0, 4.0)),
                ScriptStep::Wait(500),
                ScriptStep::Key(Key::Tab),
                ScriptStep::DoubleClick(Pos2::new(7.0, 8.0)),
            ]
        );
        assert!(parse_script("click@1").is_err());
        assert!(parse_script("jump").is_err());
        let mut a = VecDeque::new();
        actions(&s[1], &mut a);
        // Move, settle, press, release, end of step.
        assert_eq!(a.len(), 5);
    }
}
