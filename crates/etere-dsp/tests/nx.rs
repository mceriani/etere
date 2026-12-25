//! NXDN decoder on synthetic transmissions: call tracking, cipher rule,
//! late entry, idle transmissions, noise and chunking.

use etere_dsp::nx::nxdn::{Cipher, EndReason, Event, Message, Nxdn, NxdnEvent, Withheld};
use etere_dsp::nx::synth::{self, CallSpec, ModSpec, Rng};
use etere_dsp::nx::NxFrontEnd;
use etere_dsp::{Complex32, Ddc};

const FS: f64 = 25_000.0;

fn decode(x: &[Complex32], rate: f64) -> Vec<NxdnEvent> {
    let mut fe = NxFrontEnd::new(rate);
    let mut dec = Nxdn::new(fe.rate());
    let (mut fm, mut ev) = (Vec::new(), Vec::new());
    for c in x.chunks(8192) {
        fm.clear();
        fe.process(c, &mut fm, None);
        dec.process(&fm, &mut ev);
    }
    dec.finish(&mut ev);
    ev
}

fn signal(frames: &[Vec<i8>], snr: Option<f64>, offset: f64, seed: u64) -> Vec<Complex32> {
    let mut m = ModSpec::new(FS);
    m.snr_db = snr;
    m.offset_hz = offset;
    m.seed = seed;
    synth::modulate(&synth::levels(frames), &m)
}

/// RAN, frames, IDs of the release.
type IdleSummary = (Option<u8>, u32, Option<(u16, u16)>);

struct Summary {
    starts: Vec<(u16, u16, Cipher, u8)>,
    ends: Vec<(EndReason, u32, u32, u32, u32)>,
    idles: Vec<IdleSummary>,
    voice: usize,
    withheld_undeclared: usize,
    withheld_encrypted: usize,
    first_voice: Option<f64>,
    messages: usize,
}

fn summary(ev: &[NxdnEvent]) -> Summary {
    let mut s = Summary { starts: vec![], ends: vec![], idles: vec![], voice: 0, withheld_undeclared: 0, withheld_encrypted: 0, first_voice: None, messages: 0 };
    for e in ev {
        match &e.event {
            Event::CallStart { info, .. } => s.starts.push((info.call.source, info.call.destination, info.cipher, info.key_id)),
            Event::CallEnd { reason, voice, .. } => s.ends.push((*reason, voice.frames, voice.delivered, voice.undeclared, voice.encrypted)),
            Event::Idle { ran, frames, released_ids, .. } => s.idles.push((*ran, *frames, *released_ids)),
            Event::Voice { .. } => {
                s.voice += 1;
                s.first_voice.get_or_insert(e.time);
            }
            Event::VoiceWithheld { reason: Withheld::Undeclared, .. } => s.withheld_undeclared += 1,
            Event::VoiceWithheld { reason: Withheld::Encrypted, .. } => s.withheld_encrypted += 1,
            Event::Message { .. } => s.messages += 1,
            _ => {}
        }
    }
    s
}

#[test]
fn clear_call_is_tracked_and_voiced() {
    let spec = CallSpec { superframes: 5, ..CallSpec::default() };
    let ev = decode(&signal(&synth::call_frames(&spec), Some(20.0), 1_200.0, 3), FS);
    let s = summary(&ev);
    assert_eq!(s.starts, vec![(spec.source, spec.destination, Cipher::None, 0)]);
    assert_eq!(s.ends.len(), 1);
    let (reason, frames, delivered, und, enc) = s.ends[0];
    assert_eq!(reason, EndReason::Released);
    assert_eq!((frames, delivered, und, enc), (80, 80, 0, 0));
    assert_eq!(s.voice, 80);
    // Every voice frame is the tone test pattern, without errors.
    for e in &ev {
        if let Event::Voice { frame, .. } = &e.event {
            assert_eq!(frame.bits, synth::TONE_49);
            assert_eq!(frame.errors(), 0);
        }
    }
}

#[test]
fn declared_encrypted_call_gives_no_voice() {
    for cipher in 1..=3u8 {
        let spec = CallSpec { superframes: 3, cipher, key_id: 9, ..CallSpec::default() };
        let s = summary(&decode(&signal(&synth::call_frames(&spec), Some(20.0), -800.0, cipher as u64), FS));
        assert_eq!(s.starts, vec![(spec.source, spec.destination, Cipher::from_bits(cipher), 9)], "cipher {cipher}");
        assert_eq!(s.voice, 0, "cipher {cipher}: no frame may be passed on");
        assert_eq!(s.withheld_encrypted, 48);
        assert_eq!(s.ends[0].2, 0);
        assert_eq!(s.ends[0].4, 48);
    }
}

#[test]
fn late_entry_waits_for_the_superframe() {
    let spec = CallSpec { superframes: 6, ..CallSpec::default() };
    let mut x = signal(&synth::call_frames(&spec), Some(20.0), 500.0, 11);
    // Start in the middle of the second superframe (header 2 frames + 5).
    let m = ModSpec::new(FS);
    let cut = ((m.lead_s + 7.0 * 0.08 + 0.01) * FS) as usize;
    x.drain(..cut);
    let s = summary(&decode(&x, FS));
    assert_eq!(s.starts.len(), 1);
    // Entry in voice frame 5 (second superframe, part 2/4): the rest of
    // that superframe (frames 6-7 of the voice, 8 VCH once acquired) is
    // withheld, and so are the first three frames of the next superframe;
    // the VCALL is complete with its fourth frame (voice frame 11), whose
    // voice is the first passed on: 13 frames x 4 VCH.
    assert_eq!(s.voice, 52, "delivered");
    assert!((8..=20).contains(&s.withheld_undeclared), "withheld {}", s.withheld_undeclared);
    assert_eq!(s.withheld_encrypted, 0);
}

#[test]
fn idle_transmission_is_one_event() {
    let mut frames = synth::idle_frames(7, 21);
    let gap = vec![0i8; 2400];
    frames.push(gap);
    frames.extend(synth::idle_frames(7, 21));
    let ev = decode(&signal(&frames, Some(20.0), 0.0, 5), FS);
    let s = summary(&ev);
    assert!(s.starts.is_empty() && s.ends.is_empty() && s.voice == 0);
    assert_eq!(s.idles.len(), 2, "{:?}", s.idles);
    for i in &s.idles {
        assert_eq!(*i, (Some(7), 21, Some((0, 0))));
    }
    assert!(ev.iter().any(|e| matches!(&e.event, Event::Message { msg: Message::Idle, .. })));
}

#[test]
fn white_noise_gives_nothing() {
    let mut rng = Rng(99);
    let x: Vec<Complex32> = (0..(30.0 * FS) as usize)
        .map(|_| {
            let (a, b) = rng.gauss();
            Complex32::new(a as f32, b as f32)
        })
        .collect();
    let s = summary(&decode(&x, FS));
    assert_eq!(s.messages, 0);
    assert!(s.idles.is_empty() && s.ends.is_empty());
}

/// Same stream through the DDC at 2 MS/s in chunks of different sizes.
#[test]
fn chunking_does_not_change_the_messages() {
    let rate = 2_000_000.0;
    let spec = CallSpec { superframes: 1, header_frames: 1, ..CallSpec::default() };
    let mut m = ModSpec::new(rate);
    m.snr_db = Some(15.0);
    m.offset_hz = 1_200.0;
    m.lead_s = 0.05;
    m.tail_s = 0.05;
    let x = synth::modulate(&synth::levels(&synth::call_frames(&spec)), &m);
    let iq = synth::to_i8(&x, 40.0);
    let run = |chunk: usize| {
        let mut ddc = Ddc::new(rate, 25_000.0, 0.0);
        let mut fe = NxFrontEnd::new(ddc.output_rate());
        let mut dec = Nxdn::new(fe.rate());
        let (mut y, mut fm, mut ev) = (Vec::new(), Vec::new(), Vec::new());
        for c in iq.chunks(2 * chunk) {
            y.clear();
            ddc.process(c, &mut y);
            fm.clear();
            fe.process(&y, &mut fm, None);
            dec.process(&fm, &mut ev);
        }
        dec.finish(&mut ev);
        ev.into_iter().filter(|e| !matches!(e.event, Event::Frame(_))).map(|e| format!("{:.4} {:?}", e.time, e.event)).collect::<Vec<_>>()
    };
    let a = run(262_144);
    assert!(a.iter().any(|l| l.contains("CallStart")), "{a:?}");
    assert!(a.iter().any(|l| l.contains("CallEnd")));
    assert_eq!(a, run(100_000));
    assert_eq!(a, run(4_096));
}

