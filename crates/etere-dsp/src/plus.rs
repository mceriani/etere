//! Tagged texts of a station: what is on air now (title, artist) and the
//! other tagged pieces, the part common to RadioText Plus (FM) and Dynamic
//! Label Plus (DAB+). The content types are the same list (TS 102 980
//! annex A).

/// Content types of the programme item: they go with it.
const LAST_ITEM: u8 = 11;
pub const TITLE: u8 = 1;
pub const ARTIST: u8 = 4;

/// Words for a content type (`None`: dummy, reserved or private).
pub fn tag_name(code: u8) -> Option<&'static str> {
    const NAMES: [&str; 64] = [
        "", "Title", "Album", "Track", "Artist", "Composition", "Movement", "Conductor", "Composer", "Band", "Comment", "Genre", //
        "News", "Local news", "Stock market", "Sport", "Lottery", "Horoscope", "Daily diversion", "Health", "Event", "Scene", "Cinema", "TV", //
        "Date and time", "Weather", "Traffic", "Alarm", "Advertisement", "Link", "Information", //
        "Station", "Station name", "Programme", "Next programme", "Programme part", "Presenter", "Editorial staff", "Frequency", "Homepage", "Sub-channel", //
        "Hotline", "Studio phone", "Phone", "Studio SMS", "SMS", "Hotline e-mail", "Studio e-mail", "E-mail", "MMS", "Chat", "Chat centre", "Vote question", "Vote centre", //
        "", "", "", "", "", "Place", "Appointment", "Identifier", "Purchase", "More",
    ];
    NAMES.get(code as usize).copied().filter(|s| !s.is_empty())
}

/// What the tags of a station say now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OnAir {
    /// Empty: not said.
    pub title: String,
    pub artist: String,
    /// The other tags, by content type, one text each.
    pub tags: Vec<(u8, String)>,
}

impl OnAir {
    fn get(&self, code: u8) -> &str {
        match code {
            TITLE => &self.title,
            ARTIST => &self.artist,
            _ => self.tags.iter().find(|t| t.0 == code).map_or("", |t| &t.1),
        }
    }

    fn set(&mut self, code: u8, text: String) {
        match code {
            TITLE => self.title = text,
            ARTIST => self.artist = text,
            _ => {
                let i = self.tags.partition_point(|t| t.0 < code);
                let there = self.tags.get(i).is_some_and(|t| t.0 == code);
                match (there, text.is_empty()) {
                    (true, true) => drop(self.tags.remove(i)),
                    (true, false) => self.tags[i].1 = text,
                    (false, true) => {}
                    (false, false) => self.tags.insert(i, (code, text)),
                }
            }
        }
    }
}

/// Follows the programme item (toggle and running flags) and keeps
/// [`OnAir`]. Every method returns true when `now` changed.
#[derive(Default)]
pub struct TagStore {
    toggle: Option<bool>,
    running: bool,
    now: OnAir,
}

impl TagStore {
    pub fn now(&self) -> &OnAir {
        &self.now
    }

    pub fn clear(&mut self) -> bool {
        let had = self.now != OnAir::default();
        *self = TagStore::default();
        had
    }

    fn drop_item(&mut self) -> bool {
        let had = !self.now.title.is_empty() || !self.now.artist.is_empty() || self.now.tags.iter().any(|t| t.0 <= LAST_ITEM);
        self.now.title.clear();
        self.now.artist.clear();
        self.now.tags.retain(|t| t.0 > LAST_ITEM);
        had
    }

    /// The flags received with the tags: another item, or none running, and
    /// what was said of the item goes.
    pub fn flags(&mut self, toggle: bool, running: bool) -> bool {
        let other = self.toggle.is_some_and(|t| t != toggle);
        self.toggle = Some(toggle);
        self.running = running;
        (other || !running) && self.drop_item()
    }

    /// Texts cut out of one message (blank: the text of that type is
    /// deleted). `new_text`: the message is not the one of the last call; if
    /// it names another title or artist, what it does not repeat of the item
    /// before goes, so two songs are never mixed.
    pub fn apply(&mut self, new_text: bool, tags: &[(u8, String)]) -> bool {
        let before = self.now.clone();
        let other = |c: u8| tags.iter().any(|(k, s)| *k == c && !self.now.get(c).is_empty() && s.trim() != self.now.get(c));
        if new_text && (other(TITLE) || other(ARTIST)) {
            self.drop_item();
        }
        for (code, text) in tags {
            if *code == 0 || (*code <= LAST_ITEM && !self.running) {
                continue;
            }
            self.now.set(*code, text.trim().to_string());
        }
        self.now != before
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(c: u8, s: &str) -> (u8, String) {
        (c, s.to_string())
    }

    #[test]
    fn item_follows_the_flags() {
        let mut s = TagStore::default();
        s.flags(false, true);
        assert!(s.apply(true, &[t(TITLE, "One "), t(ARTIST, " Band A"), t(31, "R")]));
        assert_eq!((s.now().title.as_str(), s.now().artist.as_str()), ("One", "Band A"));
        assert!(!s.apply(false, &[t(TITLE, "One")]));
        // Another item: the item's texts go, the station's stay.
        assert!(s.flags(true, true));
        assert_eq!(*s.now(), OnAir { tags: vec![t(31, "R")], ..Default::default() });
        s.apply(true, &[t(TITLE, "Two")]);
        assert!(s.flags(true, false));
        assert!(!s.apply(true, &[t(TITLE, "Three")]), "nothing running");
        assert!(s.apply(true, &[t(31, " ")]));
        assert_eq!(*s.now(), OnAir::default());
    }

    #[test]
    fn two_songs_are_not_mixed_without_the_toggle() {
        let mut s = TagStore::default();
        s.flags(false, true);
        s.apply(true, &[t(TITLE, "One"), t(ARTIST, "Band A"), t(2, "Album")]);
        s.apply(true, &[t(TITLE, "Two")]);
        assert_eq!(*s.now(), OnAir { title: "Two".into(), ..Default::default() });
        // The artist of the same song in a message of its own.
        s.apply(true, &[t(ARTIST, "Band B")]);
        assert_eq!((s.now().title.as_str(), s.now().artist.as_str()), ("Two", "Band B"));
    }

    #[test]
    fn names() {
        assert_eq!(tag_name(1), Some("Title"));
        assert_eq!(tag_name(31), Some("Station"));
        assert_eq!(tag_name(59), Some("Place"));
        assert_eq!(tag_name(63), Some("More"));
        assert!(tag_name(0).is_none() && tag_name(54).is_none() && tag_name(200).is_none());
    }
}
