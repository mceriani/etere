//! DAB+ digital radio in the "Digital" panel: shown instead of the decoded
//! items while the engine reads a band III block (see `engine::dab`). The
//! header keeps its place and size; the body, opened only by the user's
//! button, is the table of the multiplex's stations (Station | Programme |
//! Bit rate | Sound | Status) and, under it, the title and artist on air of
//! the chosen station, its text and a technical line; at the right the
//! picture it sends, where there is room. A click on a DAB+ row plays that
//! station; a click on the playing row stops it.

use std::sync::{Arc, OnceLock};

use eframe::egui::{self, text::LayoutJob, Align, Color32, ColorImage, FontId, Layout, RichText, Sense, TextFormat, TextureHandle, TextureOptions, Ui};

use super::digipanel::Head;
use super::rdspanel::{sentence_case, TITLE_YELLOW};
use super::{theme, EtereApp};
use crate::engine::dab::{Choice, DabPicture, DabSnapshot, DabState, Playing, RowView};
use crate::engine::RunState;
use etere_dsp::dab::fig::{pty_name, Kind};
use etere_dsp::dab::{Block, MuxState};

/// Column widths: Station, Programme, Bit rate, Sound, Status.
const COLS: [f32; 5] = [230.0, 150.0, 90.0, 70.0, 130.0];
const ROW_H: f32 = 20.0;
/// The chip's colour (amber, as in the drawing).
const CHIP: Color32 = Color32::from_rgb(112, 74, 18);
/// The table is never narrower than this beside a picture, and the picture
/// never smaller than this: then there is none.
const TABLE_MIN_W: f32 = 440.0;
const PICTURE_MIN_W: f32 = 110.0;
/// The two lines under the picture.
const CAPTION_H: f32 = 36.0;

/// The window's side.
#[derive(Default)]
pub struct DabUi {
    snap: DabSnapshot,
    engine_id: usize,
    /// `--dab-pick`: row n of the table is chosen once, as a click would.
    pub(super) pick: Option<usize>,
    /// The picture shown and its texture, made once for each picture.
    texture: Option<(Arc<DabPicture>, TextureHandle)>,
    /// Test runs: textures made, size of the picture as drawn in the last
    /// frame, what was saved.
    textures_made: u32,
    drawn: Option<egui::Vec2>,
    save_log: Vec<String>,
}

/// Text of the rows that are listed but not played.
const GREY_ROW: Color32 = Color32::from_rgb(112, 118, 126);

/// The rows in the table's order: alphabetical by label without regard to
/// case, unlabelled rows last (by service id).
pub fn sorted_rows(s: &DabSnapshot) -> Vec<RowView> {
    let mut rows = s.rows.clone();
    rows.sort_by(|a, b| match (&a.label, &b.label) {
        (Some(x), Some(y)) => x.to_lowercase().cmp(&y.to_lowercase()).then(a.sid.cmp(&b.sid)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.sid.cmp(&b.sid),
    });
    rows
}

/// Whether a row can be played.
pub fn playable(r: &RowView) -> bool {
    r.kind == Kind::DabPlus && r.subch.is_some()
}

/// The five cells of a row as shown.
pub fn row_cells(r: &RowView, s: &DabSnapshot) -> [String; 5] {
    let programme = if r.kind == Kind::Data { "data service".to_string() } else { sentence_case(pty_name(r.pty)) };
    let rate = r.kbps.map_or("—".to_string(), |k| format!("{k} kbit/s"));
    let sound = r.sound.map_or("—", |p| p.sound()).to_string();
    let status = if !playable(r) {
        "not decoded".to_string()
    } else if r.subch.is_some() && r.subch == s.chosen {
        match s.playing {
            Playing::Starting => "starting…".into(),
            Playing::Audible => "▶ playing".into(),
            Playing::NoAudio => "no audio packets".into(),
        }
    } else {
        "—".into()
    };
    [r.name(), programme, rate, sound, status]
}

fn block_text(b: Option<Block>) -> String {
    b.map(|b| format!("block {}", b.name)).unwrap_or_default()
}

/// The header's parts (long form), the short form's parts, and the
/// right-aligned text.
pub fn head_parts(s: &DabSnapshot) -> (Vec<String>, Vec<String>, String) {
    let mhz = s.block.map(|b| format!("{} MHz", b.mhz())).unwrap_or_default();
    let label = s.label.clone();
    let (long, short) = match (s.state, label) {
        (MuxState::Searching, _) | (MuxState::LostSearching, None) => {
            let what = if s.state == MuxState::Searching { "searching for a multiplex" } else { "signal lost, searching" };
            (vec![block_text(s.block), mhz.clone(), what.to_string()], vec![mhz, what.to_string()])
        }
        (MuxState::Locked, l) => {
            let mut p = vec!["multiplex".to_string()];
            p.extend(l);
            ([p.clone(), vec![block_text(s.block)]].concat(), p)
        }
        (MuxState::LostSearching, Some(l)) => (
            vec!["multiplex".into(), l.clone(), block_text(s.block), "signal lost, searching".into()],
            vec!["multiplex".into(), l, "signal lost, searching".into()],
        ),
    };
    let n = s.rows.len();
    let right = if n == 0 {
        String::new()
    } else {
        let st = format!("{n} station{}", if n == 1 { "" } else { "s" });
        match s.fib_pct {
            Some(p) => format!("{st} · signal {} % valid", p.round() as u64),
            None => st,
        }
    };
    (long.into_iter().filter(|p| !p.is_empty()).collect(), short.into_iter().filter(|p| !p.is_empty()).collect(), right)
}

/// "picture from the station · 15:02".
fn picture_caption(p: &DabPicture) -> String {
    format!("picture from the station · {:02}:{:02}", p.received.0, p.received.1)
}

/// "−1.5 kHz" (a true minus sign).
pub fn khz_text(hz: f64) -> String {
    let v = format!("{:.1}", hz / 1e3);
    let v = if v == "-0.0" { "0.0".to_string() } else { v };
    format!("{} kHz", v.replace('-', "\u{2212}"))
}

/// The detail lines of the chosen station.
pub struct Detail {
    pub name: String,
    pub title: String,
    pub artist: String,
    /// The other tags, "Album: Example Album".
    pub tags: Vec<String>,
    pub text: Option<String>,
    pub tech: String,
    /// More of the same kind, on hover.
    pub more: String,
}

/// What a piece of a detail line is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece {
    Name,
    Bright,
    Plain,
}

impl Detail {
    /// The lines, in pieces.
    pub fn lines(&self) -> Vec<Vec<(String, Piece)>> {
        use Piece::*;
        let mut l1 = vec![(self.name.clone(), Name)];
        let mut l2 = Vec::new();
        let on_air = !self.title.is_empty() || !self.artist.is_empty() || !self.tags.is_empty();
        if !self.title.is_empty() || !self.artist.is_empty() {
            l1.push((" · now playing: ".into(), Plain));
            l1.push((self.title.clone(), Bright));
            let sep = if self.title.is_empty() { "" } else { " · " };
            if !self.artist.is_empty() {
                l1.push((format!("{sep}{}", self.artist), Plain));
            }
        }
        for t in &self.tags {
            l1.push((format!(" · {t}"), Plain));
        }
        match (&self.text, on_air) {
            (Some(t), true) => l2.push((format!("text: “{t}”"), Plain)),
            (Some(t), false) => l1.extend([(" · text from the station: ".into(), Plain), (format!("“{t}”"), Bright)]),
            (None, true) => {}
            (None, false) => l1.push((" · no text from the station yet".into(), Plain)),
        }
        [l1, l2, vec![(self.tech.clone(), Plain)]].into_iter().filter(|l| !l.is_empty()).collect()
    }

    pub fn plain(&self) -> Vec<String> {
        self.lines().iter().map(|l| l.iter().map(|p| p.0.as_str()).collect()).collect()
    }
}

/// The other tags worth a place: those with a name, and that do not repeat
/// the text, the title or the artist.
fn other_tags(s: &DabSnapshot) -> Vec<String> {
    let a = &s.on_air;
    let known = [Some(a.title.as_str()), Some(a.artist.as_str()), s.text.as_deref().map(str::trim)];
    a.tags.iter().filter(|t| !known.contains(&Some(t.1.as_str()))).filter_map(|(c, t)| Some(format!("{}: {t}", etere_dsp::plus::tag_name(*c)?))).collect()
}

pub fn detail(s: &DabSnapshot) -> Option<Detail> {
    let r = s.chosen.and_then(|c| s.row_of(c))?;
    let mut tech = Vec::new();
    if let Some(k) = r.kbps {
        tech.push(format!("{k} kbit/s"));
    }
    if let Some(p) = r.sound {
        tech.push(p.coding().to_string());
        tech.push(format!("{} kHz", p.rate() / 1000));
    }
    if let Some(a) = s.au_pct {
        tech.push(format!("audio packets {} % valid", a.round() as u64));
    }
    let more = r.protection.iter().map(|p| format!("protection {p}")).chain([format!("receiver error {}", khz_text(s.freq_hz))]).collect::<Vec<_>>();
    Some(Detail {
        name: r.name(),
        title: s.on_air.title.clone(),
        artist: s.on_air.artist.clone(),
        tags: other_tags(s),
        text: s.text.clone(),
        tech: tech.join(" · "),
        more: more.join(" · "),
    })
}

/// The size a picture is drawn at beside the table, keeping its proportions:
/// at most twice its own; `None` if there is no room for it.
pub fn picture_size(room: egui::Vec2, w: usize, h: usize) -> Option<egui::Vec2> {
    let (w, h) = (w as f32, h as f32);
    let most_w = (room.x * 0.36).min(room.x - TABLE_MIN_W - 32.0);
    let k = (most_w / w).min((room.y - CAPTION_H) / h).min(2.0);
    // A picture smaller than the least is drawn at its own size or more.
    (k > 0.0 && (k * w >= PICTURE_MIN_W || k >= 1.0)).then(|| (egui::vec2(w, h) * k).floor())
}

/// The CSV of the rows (`;`, UTF-8 with BOM).
pub fn export_csv(s: &DabSnapshot, when: &str) -> String {
    let f = super::digipanel::csv_field;
    let mut out = format!(
        "\u{feff}# DAB+ multiplex {}{}, exported {when}\r\nstation;service_id;kind;programme;bit_rate_kbit_s;sound;coding;protection;sub_channel;text\r\n",
        s.label.as_deref().unwrap_or("(no label)"),
        s.block.map(|b| format!(", block {} ({} MHz)", b.name, b.mhz())).unwrap_or_default()
    );
    for r in sorted_rows(s) {
        let c = row_cells(&r, s);
        let text = if r.subch.is_some() && r.subch == s.chosen { s.text.clone().unwrap_or_default() } else { String::new() };
        out.push_str(&format!(
            "{};{};{};{};{};{};{};{};{};{}\r\n",
            f(&c[0]),
            r.sid_hex,
            r.kind.word(),
            f(if c[1] == "—" { "" } else { &c[1] }),
            r.kbps.map(|k| k.to_string()).unwrap_or_default(),
            r.sound.map_or("", |p| p.sound()),
            r.sound.map_or("", |p| p.coding()),
            f(r.protection.as_deref().unwrap_or("")),
            r.subch.map(|v| v.to_string()).unwrap_or_default(),
            f(&text)
        ));
    }
    out
}

/// The text of the out-of-band header for each block (static: the header
/// takes `&'static str`).
fn out_of_band(block: Option<Block>) -> Option<&'static str> {
    static TEXTS: OnceLock<Vec<String>> = OnceLock::new();
    let texts = TEXTS.get_or_init(|| {
        etere_dsp::dab::BLOCKS.iter().map(|&(name, hz)| DabState::OutOfBand.reason(Some(Block { name, hz })).map(|r| r.0).unwrap_or_default()).collect()
    });
    let b = block?;
    let i = etere_dsp::dab::BLOCKS.iter().position(|x| x.0 == b.name)?;
    texts.get(i).map(|s| s.as_str())
}

impl EtereApp {
    /// Every frame: the snapshot when it changed; `--dab-pick` once.
    pub(super) fn poll_dab(&mut self) {
        let Some(e) = &self.engine else { return };
        let sh = e.shared.dab.clone();
        let id = std::sync::Arc::as_ptr(&sh) as usize;
        let d = &mut self.dab;
        if id != d.engine_id {
            d.engine_id = id;
            d.snap = DabSnapshot::default();
        }
        {
            let s = sh.lock();
            if s.seq != d.snap.seq {
                d.snap.clone_from(&s);
            }
        }
        if let Some(n) = d.pick {
            let rows = sorted_rows(&d.snap);
            if let Some(r) = rows.get(n - 1) {
                d.pick = None;
                let r = r.clone();
                self.dab_click(&r);
            }
        }
    }

    pub(super) fn dab_state(&self) -> DabState {
        match &self.engine {
            Some(e) if e.shared.state() == RunState::Running => e.shared.dab.state(),
            _ => DabState::NotTuned,
        }
    }

    pub(super) fn dab_active(&self) -> bool {
        self.dab_state() == DabState::Active
    }

    fn dab_block(&self) -> Option<Block> {
        self.engine.as_ref().and_then(|e| e.shared.dab.block())
    }

    /// The header's left part while tuned in a band III block, or None.
    pub(super) fn dab_head(&self, ui: &Ui) -> Option<Head> {
        let st = self.dab_state();
        match st {
            DabState::OutOfBand => {
                let long = out_of_band(self.dab_block()).unwrap_or("DAB+: the block is not wholly inside the received band");
                return Some(Head::Weak(long, "DAB+: out of band"));
            }
            DabState::Scanning => return Some(Head::Weak("DAB+: paused during the scan", "DAB+: paused")),
            DabState::NotTuned => return None,
            DabState::Active => {}
        }
        let (long, mut short, _) = head_parts(&self.dab.snap);
        // "Save image" takes some of the room: the label alone says it.
        if self.settings.digital_panel_open && self.dab_picture_drawn() && short.len() == 2 {
            short.remove(0);
        }
        let fmt = TextFormat { font_id: FontId::proportional(14.0), color: ui.visuals().text_color(), ..Default::default() };
        let mut job = LayoutJob::default();
        job.append(&long.join(" · "), 0.0, fmt.clone());
        let short = (short != long).then(|| {
            let mut j = LayoutJob::default();
            j.append(&short.join(" · "), 0.0, fmt);
            j
        });
        Some(Head::Badge { name: "DAB+", fill: CHIP, job, plain: long, short })
    }

    /// The right-aligned text: stations and signal while open; "DAB+ <label>"
    /// on the closed panel once the label is known.
    pub(super) fn dab_count_text(&self) -> String {
        let s = &self.dab.snap;
        if self.settings.digital_panel_open {
            head_parts(s).2
        } else {
            s.label.as_ref().map(|l| format!("DAB+ {l}")).unwrap_or_default()
        }
    }

    /// The picture is on the screen (then it can be saved).
    pub(super) fn dab_picture_drawn(&self) -> bool {
        self.dab.snap.picture.is_some() && self.dab.drawn.is_some()
    }

    /// "Save image": the file as the station sent it.
    pub(super) fn dab_save(&mut self) {
        let Some(p) = self.dab.snap.picture.clone() else { return };
        let (y, mo, d, h, mi, _) = crate::recorder::local_time();
        let note = self.write_export(&format!("dab_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}"), p.kind, &p.file, "Picture");
        self.dab.save_log.push(note);
    }

    /// The picture's texture: made when the picture is another one.
    fn dab_texture(&mut self, ctx: &egui::Context, p: &Arc<DabPicture>) -> TextureHandle {
        if let Some((_, t)) = self.dab.texture.as_ref().filter(|(q, _)| Arc::ptr_eq(p, q)) {
            return t.clone();
        }
        let img = ColorImage::from_rgb([p.image.width, p.image.height], &p.image.rgb);
        let t = ctx.load_texture("dab_picture", img, TextureOptions::LINEAR);
        self.dab.textures_made += 1;
        self.dab.texture = Some((p.clone(), t.clone()));
        t
    }

    pub(super) fn dab_has_rows(&self) -> bool {
        !self.dab.snap.rows.is_empty()
    }

    /// A click on a row: plays it, or stops it if it is the one playing.
    fn dab_click(&mut self, r: &RowView) {
        if !playable(r) {
            return;
        }
        let Some(e) = &self.engine else { return };
        let s = &self.dab.snap;
        let Some(block) = s.block else { return };
        let sh = &e.shared.dab;
        if sh.choice().is_some_and(|c| Some(c.subch) == r.subch) {
            sh.choose(None);
        } else if let Some(subch) = r.subch {
            sh.choose(Some(Choice { block_hz: block.hz, eid: s.eid, subch, sid: Some(r.sid) }));
        }
    }

    /// The body: the table and the detail lines, and at the right the
    /// picture of the chosen station, if it fits.
    pub(super) fn dab_body(&mut self, ui: &mut Ui) {
        // A little air between the header and the picture.
        const TOP: f32 = 4.0;
        let room = ui.available_size() - egui::vec2(0.0, TOP);
        let picture = self.dab.snap.picture.clone();
        if picture.is_none() {
            self.dab.texture = None;
        }
        let size = picture.as_ref().and_then(|p| picture_size(room, p.image.width, p.image.height));
        self.dab.drawn = size;
        let (Some(p), Some(size)) = (picture, size) else {
            self.dab_table(ui);
            return;
        };
        let tex = self.dab_texture(ui.ctx(), &p);
        let next = self.dab.snap.picture_pct;
        // The captions need some width even under a small picture.
        let col = size.x.max(190.0).min(room.x - TABLE_MIN_W - 32.0).max(size.x);
        let left = room.x - col - 32.0;
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(left, room.y + TOP), Layout::top_down(Align::Min), |ui| {
                ui.set_min_size(egui::vec2(left, room.y + TOP));
                ui.set_max_width(left);
                self.dab_table(ui);
            });
            let at = ui.cursor().left_top();
            ui.painter().vline(at.x + 2.0, egui::Rangef::new(at.y, at.y + room.y + TOP), egui::Stroke::new(1.0, theme::GRID));
            ui.add_space(8.0);
            ui.allocate_ui_with_layout(egui::vec2(col, room.y + TOP), Layout::top_down(Align::Min), |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.add_space(TOP);
                let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
                ui.painter().image(tex.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                let line = |ui: &mut Ui, t: String| ui.add(egui::Label::new(RichText::new(t).size(11.5).color(theme::AXIS_TEXT)).truncate());
                line(ui, picture_caption(&p));
                if let Some(n) = next {
                    line(ui, format!("next one: {n} % received"));
                }
            });
        });
    }

    /// The table and, for the chosen station, the detail lines.
    fn dab_table(&mut self, ui: &mut Ui) {
        let s = self.dab.snap.clone();
        if s.rows.is_empty() {
            ui.label(RichText::new(match s.state {
                MuxState::Searching => "Searching for a DAB multiplex in this block",
                _ => "No station listed so far",
            }).weak());
            return;
        }
        let rows = sorted_rows(&s);
        let width = ui.available_width();
        let gap = ui.spacing().item_spacing.x;
        let nat: f32 = COLS.iter().sum();
        let scale = ((width - 14.0 - 4.0 * gap) / nat).clamp(0.55, 1.6);
        let widths: Vec<f32> = COLS.iter().map(|w| (w * scale).floor()).collect();
        let detail = detail(&s);
        let font = FontId::proportional(12.5);
        let gap_y = ui.spacing().item_spacing.y;
        let lines: Vec<String> = detail.as_ref().map(Detail::plain).unwrap_or_default();
        let need: f32 = lines.iter().map(|d| ui.painter().layout(d.clone(), font.clone(), theme::AXIS_TEXT, width - 4.0).size().y + gap_y).sum();
        let avail_h = ui.available_height();
        let detail_h = if lines.is_empty() { 0.0 } else { (need + 6.0).min((avail_h - 3.0 * ROW_H - 10.0).max(24.0)) };
        // What the table leaves: its column names, and under it the space, the
        // separator (6 points) and the detail lines, each with its spacing.
        let table_head = ROW_H + gap_y;
        let detail_part = if lines.is_empty() { 0.0 } else { 2.0 + 6.0 + 3.0 * gap_y + detail_h };
        let cell = |ui: &mut Ui, w: f32, t: RichText| {
            ui.allocate_ui_with_layout(egui::vec2(w, ROW_H), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_size(egui::vec2(w, ROW_H));
                ui.set_max_width(w);
                ui.add(egui::Label::new(t).truncate().sense(Sense::click()))
            })
            .inner
        };
        ui.horizontal(|ui| {
            for (w, name) in widths.iter().zip(["Station", "Programme", "Bit rate", "Sound", "Status"]) {
                cell(ui, *w, RichText::new(name).size(12.0).color(theme::AXIS_TEXT));
            }
        });
        let mut clicked: Option<RowView> = None;
        egui::ScrollArea::vertical().id_salt("dab_stations").max_height((avail_h - table_head - detail_part).max(ROW_H * 2.0)).auto_shrink([false, false]).show(ui, |ui| {
            for r in &rows {
                let c = row_cells(r, &s);
                let rect = ui.available_rect_before_wrap();
                let bg = egui::Rect::from_min_size(rect.min, egui::vec2(width - 6.0, ROW_H));
                let resp = ui.interact(bg, ui.make_persistent_id(("dab_row", r.sid, r.subch)), Sense::click());
                let can = playable(r);
                let chosen = can && r.subch == s.chosen;
                if chosen {
                    ui.painter().rect_filled(bg, 2.0, theme::ACCENT_DIM);
                } else if can && resp.hovered() {
                    ui.painter().rect_filled(bg, 2.0, ui.visuals().widgets.hovered.weak_bg_fill);
                }
                let grey = !can || r.label.is_none();
                // Listed, not playable: grey; the others in the readout colour.
                let colour = |t: RichText| t.color(if grey { GREY_ROW } else { theme::READOUT_FG });
                let resp_row = ui.horizontal(|ui| {
                    let mut rr = cell(ui, widths[0], colour(RichText::new(&c[0]).size(13.0)));
                    rr |= cell(ui, widths[1], colour(RichText::new(&c[1]).size(13.0)));
                    rr |= cell(ui, widths[2], colour(RichText::new(&c[2]).size(13.0)));
                    rr |= cell(ui, widths[3], colour(RichText::new(&c[3]).size(13.0)));
                    if let Some(rest) = c[4].strip_prefix("▶ ") {
                        // The fonts may lack the triangle: it is drawn.
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(12.0, ROW_H), Sense::hover());
                        let m = rect.center();
                        ui.painter().add(egui::Shape::convex_polygon(
                            vec![egui::pos2(m.x - 4.0, m.y - 5.0), egui::pos2(m.x + 5.0, m.y), egui::pos2(m.x - 4.0, m.y + 5.0)],
                            theme::OK,
                            egui::Stroke::NONE,
                        ));
                        rr |= cell(ui, widths[4] - 12.0 - gap, RichText::new(rest).size(13.0).color(theme::OK));
                    } else {
                        rr |= cell(ui, widths[4], RichText::new(&c[4]).size(13.0).color(if grey { GREY_ROW } else { theme::AXIS_TEXT }));
                    }
                    rr
                });
                let any = resp.union(resp_row.inner);
                if can {
                    let any = any.on_hover_text(if chosen { "Click to stop" } else { "Click to listen" });
                    if any.clicked() {
                        clicked = Some(r.clone());
                    }
                }
            }
        });
        if let Some(d) = &detail {
            ui.add_space(2.0);
            ui.separator();
            egui::ScrollArea::vertical().id_salt("dab_detail").max_height(detail_h).auto_shrink([false, true]).show(ui, |ui| {
                ui.set_max_width(width - 4.0);
                let pieces = d.lines();
                let n = pieces.len();
                for (i, l) in pieces.into_iter().enumerate() {
                    let mut job = LayoutJob::default();
                    for (t, p) in l {
                        let color = match p {
                            Piece::Name => ui.visuals().strong_text_color(),
                            Piece::Bright => TITLE_YELLOW,
                            Piece::Plain => theme::AXIS_TEXT,
                        };
                        job.append(&t, 0.0, TextFormat { font_id: font.clone(), color, ..Default::default() });
                    }
                    job.wrap.max_width = width - 4.0;
                    let r = ui.add(egui::Label::new(job).wrap());
                    if i + 1 == n {
                        r.on_hover_text(&d.more);
                    }
                }
            });
        }
        if let Some(r) = clicked {
            self.dab_click(&r);
        }
    }

    /// "Export": the rows as CSV in the folder of the other exports.
    pub(super) fn dab_export(&mut self) {
        let dir = if self.automated {
            match &self.digi.export_dir {
                Some(d) => d.clone(),
                None => {
                    self.digi.note = Some(("automatic test: no file (needs --export-dir)".into(), false));
                    return;
                }
            }
        } else {
            dirs::document_dir().unwrap_or_else(std::env::temp_dir).join("Etere")
        };
        let (y, mo, d, h, mi, _) = crate::recorder::local_time();
        let base = format!("dab_{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}");
        let mut path = dir.join(format!("{base}.csv"));
        let mut k = 2;
        while path.exists() {
            path = dir.join(format!("{base}_{k}.csv"));
            k += 1;
        }
        let csv = export_csv(&self.dab.snap, &format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}"));
        let r = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, csv));
        self.digi.note = Some(match r {
            Ok(()) => (format!("CSV saved in {}", path.display()), true),
            Err(e) => (format!("CSV not saved: {e}"), false),
        });
    }

    /// Test runs: the state, the header, every row, the detail lines.
    pub(super) fn dab_test_report(&self) -> String {
        let st = self.dab_state();
        let s = &self.dab.snap;
        let out = match st {
            DabState::Active => format!("DAB+: active, {}", s.block.map(|b| format!("block {} {} MHz", b.name, b.mhz())).unwrap_or_default()),
            DabState::NotTuned => "DAB+: not active (not in a band III block)".into(),
            DabState::OutOfBand => format!("DAB+: not active ({})", out_of_band(self.dab_block()).unwrap_or("")),
            DabState::Scanning => "DAB+: not active (DAB+: paused during the scan)".into(),
        };
        if st != DabState::Active {
            return out;
        }
        let (long, short, right) = head_parts(s);
        let mut out = format!("{out}; header «DAB+ {}» (short form «DAB+ {}») «{right}»", long.join(" · "), short.join(" · "));
        for r in sorted_rows(s) {
            let c = row_cells(&r, s);
            out.push_str(&format!("\nDAB+ row: {} | {} | {} | {} | {}{}", c[0], c[1], c[2], c[3], c[4], if r.label.is_none() || !playable(&r) { "   (grey)" } else { "" }));
        }
        if let Some(d) = detail(s) {
            for l in d.plain() {
                out.push_str(&format!("\nDAB+ detail: {l}"));
            }
            out.push_str(&format!("\nDAB+ detail on hover: {}", d.more));
        }
        out.push_str(&match (&s.picture, self.dab.drawn) {
            (None, _) => "\nDAB+ picture: none".to_string(),
            (Some(p), at) => format!(
                "\nDAB+ picture: {} × {}, {}, {}; {}; textures made {}",
                p.image.width,
                p.image.height,
                at.map_or("not drawn".to_string(), |v| format!("drawn at {} × {}", v.x, v.y)),
                picture_caption(p),
                s.picture_pct.map_or("no other arriving".to_string(), |n| format!("next one: {n} % received")),
                self.dab.textures_made
            ),
        });
        if !self.dab.save_log.is_empty() {
            out.push_str(&format!("\nDAB+ save image: {}", self.dab.save_log.join("; ")));
        }
        out.push_str(&format!("\nDAB+: units valid {} since the choice, decoder restarts {}, decoder memory {} kB", s.units_valid, s.restarts, s.mem_bytes / 1024));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::dab::superframe::AudioParams;

    fn row(label: Option<&str>, sid: u32, kind: Kind, pty: Option<u8>, kbps: u16, subch: u8, sound: Option<AudioParams>) -> RowView {
        RowView {
            sid,
            sid_hex: if sid > 0xFFFF { format!("{sid:08X}") } else { format!("{sid:04X}") },
            label: label.map(str::to_string),
            kind,
            pty,
            kbps: Some(kbps),
            protection: Some(if kind == Kind::Dab { "UEP 3".into() } else { "3A".into() }),
            subch: Some(subch),
            sound,
        }
    }

    fn snap() -> DabSnapshot {
        let hev2 = AudioParams { dac48: true, sbr: true, stereo: false, ps: true, mpeg_surround: 0 };
        let mono = AudioParams { dac48: true, sbr: true, stereo: false, ps: false, mpeg_surround: 0 };
        DabSnapshot {
            block: etere_dsp::dab::block_named("12C"),
            state: MuxState::Locked,
            eid: Some(0xE0FF),
            label: Some("EXAMPLE DAB".into()),
            rows: vec![
                row(Some("radio bravo News"), 0xE002, Kind::DabPlus, Some(1), 48, 2, Some(hev2)),
                row(Some("Radio Alfa"), 0xE001, Kind::DabPlus, Some(10), 48, 1, None),
                row(None, 0xE00A, Kind::DabPlus, None, 32, 9, None),
                row(Some("Radio Echo Talk"), 0xE005, Kind::DabPlus, Some(9), 32, 5, Some(mono)),
                row(Some("EXAMPLE EPG"), 0xE000_0006, Kind::Data, None, 8, 6, None),
                row(Some("Old Radio Golf"), 0xE008, Kind::Dab, Some(12), 112, 8, None),
            ],
            chosen: Some(2),
            playing: Playing::Audible,
            text: Some("Example Artist - Example Song".into()),
            fib_pct: Some(99.6),
            au_pct: Some(100.0),
            freq_hz: -1530.0,
            ..Default::default()
        }
    }

    #[test]
    fn rows_order_and_cells() {
        let s = snap();
        let rows = sorted_rows(&s);
        let names: Vec<String> = rows.iter().map(|r| r.name()).collect();
        assert_eq!(names, ["EXAMPLE EPG", "Old Radio Golf", "Radio Alfa", "radio bravo News", "Radio Echo Talk", "service E00A"]);
        assert_eq!(row_cells(&rows[3], &s), ["radio bravo News", "News", "48 kbit/s", "stereo", "▶ playing"].map(String::from));
        assert_eq!(row_cells(&rows[0], &s), ["EXAMPLE EPG", "data service", "8 kbit/s", "—", "not decoded"].map(String::from));
        assert_eq!(row_cells(&rows[1], &s), ["Old Radio Golf", "Easy listening", "112 kbit/s", "—", "not decoded"].map(String::from));
        assert_eq!(row_cells(&rows[2], &s)[3..], ["—".to_string(), "—".to_string()]);
        assert_eq!(row_cells(&rows[4], &s)[3], "mono");
        assert_eq!(row_cells(&rows[5], &s)[1], "—");
        let mut s2 = s.clone();
        s2.playing = Playing::Starting;
        assert_eq!(row_cells(&rows[3], &s2)[4], "starting…");
        s2.playing = Playing::NoAudio;
        assert_eq!(row_cells(&rows[3], &s2)[4], "no audio packets");
        assert!(playable(&rows[2]) && !playable(&rows[0]) && !playable(&rows[1]));
    }

    #[test]
    fn header_forms() {
        let mut s = snap();
        let (l, sh, r) = head_parts(&s);
        assert_eq!(l.join(" · "), "multiplex · EXAMPLE DAB · block 12C");
        assert_eq!(sh.join(" · "), "multiplex · EXAMPLE DAB");
        assert_eq!(r, "6 stations · signal 100 % valid");
        s.state = MuxState::LostSearching;
        assert_eq!(head_parts(&s).0.join(" · "), "multiplex · EXAMPLE DAB · block 12C · signal lost, searching");
        let e = DabSnapshot { block: etere_dsp::dab::block_named("12C"), ..Default::default() };
        let (l, sh, r) = head_parts(&e);
        assert_eq!(l.join(" · "), "block 12C · 227.360 MHz · searching for a multiplex");
        assert_eq!(sh.join(" · "), "227.360 MHz · searching for a multiplex");
        assert_eq!(r, "");
        assert_eq!(out_of_band(etere_dsp::dab::block_named("12C")), Some("DAB+: block 12C is not wholly inside the received band (centre the receiver on 227.360 MHz)"));
    }

    #[test]
    fn detail_lines() {
        let mut s = snap();
        let d = detail(&s).unwrap();
        let tech = "48 kbit/s · HE-AAC with SBR and parametric stereo · 48 kHz · audio packets 100 % valid";
        assert_eq!(d.plain(), ["radio bravo News · text from the station: “Example Artist - Example Song”", tech]);
        assert_eq!(d.more, "protection 3A · receiver error \u{2212}1.5 kHz");
        // Title and artist as in the drawing; the other tags after them, but
        // for those that repeat the text.
        s.on_air = etere_dsp::plus::OnAir {
            title: "Example Song".into(),
            artist: "Example Artist".into(),
            tags: vec![(2, "Example Album".into()), (30, "Example Artist - Example Song".into()), (54, "x".into())],
        };
        let first = format!("{} · now playing: Example Song · Example Artist · Album: Example Album", d.name);
        assert_eq!(detail(&s).unwrap().plain(), [&first, "text: “Example Artist - Example Song”", tech]);
        s.on_air = Default::default();
        s.text = None;
        assert_eq!(detail(&s).unwrap().plain()[0], "radio bravo News · no text from the station yet");
        s.chosen = None;
        assert!(detail(&s).is_none());
        assert_eq!(khz_text(20.0), "0.0 kHz");
        assert_eq!(khz_text(-20.0), "0.0 kHz");
        assert_eq!(khz_text(3700.0), "3.7 kHz");
    }

    #[test]
    fn picture_sizes() {
        let at = |x: f32, y: f32| picture_size(egui::vec2(x, y), 320, 240);
        // Proportions kept, the height rules in a low panel.
        assert_eq!(at(1200.0, 216.0), Some(egui::vec2(240.0, 180.0)));
        // Never more than twice its size.
        assert_eq!(at(3000.0, 1200.0), Some(egui::vec2(640.0, 480.0)));
        // A narrow window: none, and the table keeps its width.
        assert_eq!(at(560.0, 216.0), None);
        let w = at(640.0, 216.0).unwrap().x;
        assert!((PICTURE_MIN_W..=640.0 - TABLE_MIN_W).contains(&w), "{w}");
        assert_eq!(picture_size(egui::vec2(1200.0, 216.0), 32, 32), Some(egui::vec2(64.0, 64.0)));
    }

    #[test]
    fn export() {
        let s = snap();
        let csv = export_csv(&s, "2026-12-18 10:00");
        let lines: Vec<&str> = csv.split("\r\n").collect();
        assert_eq!(lines[1], "station;service_id;kind;programme;bit_rate_kbit_s;sound;coding;protection;sub_channel;text");
        assert_eq!(lines[2], "EXAMPLE EPG;E0000006;data;data service;8;;;3A;6;");
        assert_eq!(lines[3], "Old Radio Golf;E008;dab;Easy listening;112;;;UEP 3;8;");
        assert_eq!(lines[5], "radio bravo News;E002;dab+;News;48;stereo;HE-AAC with SBR and parametric stereo;3A;2;Example Artist - Example Song");
        assert_eq!(lines[7], "service E00A;E00A;dab+;;32;;;3A;9;");
    }
}
