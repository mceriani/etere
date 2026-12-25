//! `--map-test --pos <lat>,<lon> --radius <km> --side <px>`: builds the base
//! map of one view and prints what it took (level, sections read, pieces
//! decoded, points per layer, lake triangles, places, build time, mesh
//! size, memory). No window, no device.

use std::process::ExitCode;
use std::time::Instant;

use eframe::egui;
use etere_map::{Map, ViewSpec, LAYER_NAMES};

use crate::ui::basemap::build_mesh;

struct Opts {
    pos: (f64, f64),
    radius_km: f64,
    side_px: f64,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { pos: (f64::NAN, f64::NAN), radius_km: f64::NAN, side_px: 800.0 };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: &str, name: &str| v.trim().replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid number: {v}"));
        match a.as_str() {
            "--map-test" | "--no-log" => {}
            "--pos" => {
                let v = value("--pos")?;
                let p: Vec<Option<f64>> = v.split(',').map(|x| x.trim().parse().ok()).collect();
                o.pos = match p.as_slice() {
                    [Some(la), Some(lo)] if crate::config::valid_position(*la, *lo) => (*la, *lo),
                    _ => return Err(format!("--pos: invalid position: {v} (e.g. 45.4642,9.19)")),
                };
            }
            "--radius" => o.radius_km = num(&value("--radius")?, "--radius")?,
            "--side" => o.side_px = num(&value("--side")?, "--side")?,
            other => return Err(format!("--map-test: unknown option: {other}")),
        }
    }
    if !o.pos.0.is_finite() {
        return Err("--map-test: --pos <lat>,<lon> is needed".into());
    }
    if !(o.radius_km > 0.0 && o.radius_km <= 40_000.0) {
        return Err("--map-test: --radius <km> is needed (0-40000)".into());
    }
    if !(16.0..=8192.0).contains(&o.side_px) {
        return Err("--map-test: --side goes from 16 to 8192 px".into());
    }
    Ok(o)
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    let spec = ViewSpec { lat: o.pos.0, lon: o.pos.1, radius_km: o.radius_km, side_px: o.side_px };
    let mut map = Map::builtin();
    println!("base map: view {:.4},{:.4} radius {} km side {} px", o.pos.0, o.pos.1, o.radius_km, o.side_px);
    println!("reader memory before the first view: {} bytes", map.bytes_held());
    let t0 = Instant::now();
    let v = match map.view(&spec) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("etere: base map: {e}");
            return ExitCode::from(1);
        }
    };
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
    // Mean of 20 builds with the sections already parsed (what a change of
    // centre or scale costs in the window).
    let t1 = Instant::now();
    for _ in 0..20 {
        if let Err(e) = map.view(&spec) {
            eprintln!("etere: base map: {e}");
            return ExitCode::from(1);
        }
    }
    let warm_ms = t1.elapsed().as_secs_f64() * 1e3 / 20.0;
    let s = &v.stats;
    println!("level: {} (zoom {:.2}, maximum rank {})", v.level, v.zoom, v.max_rank);
    println!("sections read: {}", s.sections_read);
    println!("pieces decoded: {}", s.pieces_decoded);
    let parts: Vec<String> = LAYER_NAMES.iter().zip(s.points).map(|(n, p)| format!("{n} {p}")).collect();
    println!("points per layer: {} (total {})", parts.join(", "), s.points.iter().sum::<usize>());
    println!("lake triangles: {} (polygons {})", s.lake_triangles, s.lake_polygons);
    println!("places kept: {}", s.places);
    println!("build time: {warm_ms:.3} ms (mean of 20, sections already read); first build {cold_ms:.3} ms");
    // The mesh as the window builds it for a square of this side (place
    // dots of the first 40 places in view; the window drops overlapping
    // names, so it may draw fewer).
    let side = o.side_px as f32;
    let clip = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(side, side));
    let c = clip.center();
    let scale = (o.side_px * 0.5 / o.radius_km) as f32;
    let dots: Vec<(egui::Pos2, egui::Color32)> = v.places.iter().take(40).map(|p| (egui::pos2(c.x + p.pos[0] * scale, c.y - p.pos[1] * scale), egui::Color32::GRAY)).collect();
    let t2 = Instant::now();
    let mesh = build_mesh(&v, c, scale, clip, 1.0, &dots);
    let mesh_ms = t2.elapsed().as_secs_f64() * 1e3;
    println!("mesh: vertices {}, indices {} (tessellation {mesh_ms:.3} ms)", mesh.vertices.len(), mesh.indices.len());
    // What egui does with it every frame: the shared mesh is copied into
    // the frame's output after a bounds check (then uploaded to the
    // GPU, not counted here).
    let mut out = egui::epaint::Mesh::default();
    let t3 = Instant::now();
    for _ in 0..20 {
        out.clear();
        std::hint::black_box(mesh.calc_bounds());
        out.append_ref(std::hint::black_box(&mesh));
    }
    let copy_us = t3.elapsed().as_secs_f64() * 1e6 / 20.0;
    println!("copy of the mesh per frame (as egui does, mean of 20): {copy_us:.1} µs");
    let mesh_bytes = mesh.vertices.capacity() * std::mem::size_of::<egui::epaint::Vertex>() + mesh.indices.capacity() * 4;
    println!(
        "memory: reader {} bytes, cache {} bytes (view {} + mesh {}), total {:.2} MB",
        map.bytes_held(),
        v.bytes_held() + mesh_bytes,
        v.bytes_held(),
        mesh_bytes,
        (map.bytes_held() + v.bytes_held() + mesh_bytes) as f64 / 1e6
    );
    let finite = v.points.iter().chain(&v.lake_vertices).chain(v.places.iter().map(|p| &p.pos)).all(|p| p[0].is_finite() && p[1].is_finite());
    println!("finite coordinates: {}", if finite { "yes" } else { "NO" });
    ExitCode::SUCCESS
}
