# cartina.bin — format version 1

Built-in base map for Etere's radar views. Source: Natural Earth 1:10m (public
domain), seven layers. Everything is little-endian. This file is enough to write a
reader; `leggi.py` is a reader written from it.

## 1. Primitive types

| name   | meaning |
|--------|---------|
| `u8`, `u16`, `u32` | unsigned little-endian integers of 1, 2, 4 bytes |
| `uv`   | unsigned LEB128 varint: 7 bits per byte, least significant group first, high bit (0x80) set on every byte except the last. All values in this file are < 2^32. |
| `sv`   | signed varint: zigzag, then `uv`. Encode `z = (n << 1) ^ (n >> 63)`; decode `n = (z >> 1) ^ -(z & 1)` (0, −1, 1, −2, 2 → 0, 1, 2, 3, 4). |
| `str`  | `uv` byte length, then that many bytes of UTF-8 (no terminator). |
| `strtab` | `uv` count, then count × `str`. Referred to by 0-based index. |

**Coordinates** are integers in units of **1e-5 degree** (1.11 m of latitude):
`x = lon × 100000` in −18 000 000 … 18 000 000, `y = lat × 100000` in
−9 000 000 … 9 000 000; they fit in `i32`. Inside a `LINE` section all coordinates
are multiples of the section's `step` (§5) and are *stored divided by step*; the
reader multiplies by `step` to get 1e-5 degree units.

**No segment crosses the antimeridian** (|Δx| ≤ 18 000 000 between consecutive
points; lines were split where they jump from +180 to −180) and no segment runs
along a pole, so consecutive points can be joined by straight segments in any
projection without wrap-around handling.

## 2. File header and table of contents

| offset | type | field |
|--------|------|-------|
| 0  | 8 bytes | magic `ETEREMAP` (ASCII) |
| 8  | `u16` | format version = 1 |
| 10 | `u16` | number of sections `N` (22) |
| 12 | `u32` | total file length in bytes |
| 16 | N × 16 bytes | table of contents |

Each table entry (16 bytes):

| offset | type | field |
|--------|------|-------|
| 0  | 4 bytes | tag, ASCII: `LINE`, `FILL` or `PLAC` |
| 4  | `u8`  | layer id (below) |
| 5  | `u8`  | level of detail 0, 1, 2 (`PLAC`: 255) |
| 6  | `u16` | reserved, 0 |
| 8  | `u32` | section offset from the start of the file |
| 12 | `u32` | section length in bytes |

Find sections by (tag, layer, level), not by position. Every `LINE` and the
`PLAC` section decode alone; a `FILL` section also needs the lake-shore `LINE`
section of the same level (its rings are pieces of that section).

| id | layer | Natural Earth source and selection | tag(s) |
|----|-------|------------------------------------|--------|
| 0 | coastline | `ne_10m_coastline`, `featurecla` = "Coastline" ("Null island" dropped) | `LINE` |
| 1 | lakes | `ne_10m_lakes` + `ne_10m_lakes_europe`, duplicates once (§2.1); shore rings as lines, areas as triangles | `LINE`, `FILL` |
| 2 | rivers | `ne_10m_rivers_lake_centerlines` + `ne_10m_rivers_europe`, overlaps once (§2.1) | `LINE` |
| 3 | national borders on land | `ne_10m_admin_0_boundary_lines_land`, all | `LINE` |
| 4 | first-level internal borders | `ne_10m_admin_1_states_provinces_lines`, all | `LINE` |
| 5 | main roads | `ne_10m_roads`, see §6 | `LINE` |
| 6 | places | `ne_10m_populated_places` (full version), all 7 342 | `PLAC` |

### 2.1 Merging the European supplements (lakes, rivers)

- Lakes: all of `ne_10m_lakes` (1 355 records) except 10 records that lie more than
  50 % inside another lake of the same file (Whitefish Bay, Saginaw Bay, North
  Channel, Georgian Bay, drawn on top of Lakes Superior and Huron, plus 3 identical
  duplicate pairs and 2 small polygons inside other lakes; of a mutual duplicate the one
  with the smaller `min_zoom` stays), plus `ne_10m_lakes_europe` (767 records) except
  lakes more than 50 % inside a lake of the main file (1: Lago di Bolsena, already in
  the main file). Overlap is estimated with random points in the lake's box. 2 111
  lake records in all; the Europe ones add, among others, Lago di Como, Lago di
  Lugano, Lago d'Iseo.
- Rivers: all of `ne_10m_rivers_lake_centerlines` (1 473 records) plus
  `ne_10m_rivers_europe` (1 325 records, 1 701 parts) without the stretches that
  repeat a main-file river: a Europe segment is left out when both its end vertices
  lie within 0.5 km of a main-file river line. 47 of 64 728 Europe segments were
  left out (5 parts entirely, 12 parts cut into pieces); single contact points
  (confluences) stay.
- Ranks of the Europe records come from their own `min_zoom` (6.0, 6.7 or 7.0, so
  rank 60, 67, 70; no record lacks it). Their `featurecla` "Intermittent River" is
  stored as "River (Intermittent)", the main file's spelling.

## 3. Levels of detail

Every line layer exists at three levels, made by Douglas-Peucker simplification of
the source lines (distance measured on the sphere to the great-circle segment),
then rounding to the level's coordinate step:

| level | use when (see below) | step | max. error vs source | lines kept |
|-------|----------------------|------|----------------------|------------|
| 0 | r_eff < 150 km | 10 (≈11 m) | 150 m | rank any, extent ≥ 150 m |
| 1 | 150 km ≤ r_eff < 1500 km | 100 (≈110 m) | 1.5 km | rank ≤ 97, extent ≥ 1.5 km |
| 2 | r_eff ≥ 1500 km | 1000 (≈1.1 km) | 15 km | rank ≤ 64, extent ≥ 15 km |

`r_eff = r × 800 / side_px`, where `r` is the view radius in km (centre to the middle
of an edge) and `side_px` the view side in pixels; for the usual ≤ 800 px views
simply use `r`. This keeps the error at about 2 px or less on screen at the switch points.
"Extent" = largest distance of a vertex of the source line (one shapefile part,
after the antimeridian split) from its first vertex; shorter lines collapse to a
point at that tolerance and are left out.

Vertices where lines meet, branch, start or end are kept at every level, and each
stretch between two such vertices is simplified independently of its direction,
so lines that coincide in the source (in any of the six line layers) also coincide
in the file. Lake rings were checked after simplification: where two segments of the
rings of one lake crossed or touched, omitted source vertices were put back (9 at
level 0, 56 at level 1, 429 at level 2), so every lake polygon is simple.
Levels are not nested (rounding to a coarser step moves points).

## 4. Ranks and the drawing rule

Every feature group (`LINE`), lake polygon (`FILL`) and place (`PLAC`) has a
`rank` byte = Natural Earth `min_zoom` × 10, rounded (0 … 254; 100 where the
source has none). `min_zoom` is the web-map zoom (256 px tiles) at which Natural
Earth suggests the feature first appears: smaller = more important. Draw only if

    rank <= floor(10 × z)        z = log2(40075.017 × side_px / (512 × r_km))

z is the web-map zoom with the same ground resolution as the view (800 px:
r = 5 km → 13.6, 150 km → 8.71, 400 km → 7.29, 1500 km → 5.39, 8000 km → 2.97).
With this rule and the level rule of §3, every test view (see `controlli.txt`, F)
draws at most 18 404 line points (Milano, r = 8000 km); no extra rule was needed.
Ranks in the file: coastline 0–63, lakes 10–70, rivers 20–72, national borders
0–60 (one feature without a value: 100), internal borders 20–110, roads 30–76,
places 17–90.

## 5. `LINE` section

    uv       step                   coordinate step of this level (10, 100, 1000)
    strtab   kinds                  feature classes of this layer (source attribute text, §5.1)
    uv       n_groups
    uv       n_pieces
    uv       n_points               total points of all pieces
    n_groups × group:
        u8   rank                   §4
        uv   kind                   index into kinds
        uv   piece_count            this group owns the next piece_count pieces (in order)
    n_pieces × piece directory entry:
        uv   n                      number of points, 2 … 64
        uv   wx, uv wy              bit widths of the x and y deltas in the point data (0 … 32)
        sv   dx0, sv dy0            first point minus first point of the previous piece (first piece: minus 0,0), in steps
        uv   west, uv south         x0 − min x, y0 − min y      bounding box of the piece's points, in steps
        uv   east, uv north         max x − x0, max y − y0       (exact: every edge is touched by a point)
    index: 2592 cells (§7), for each cell in order 0 … 2591:
        uv   count
        count × uv   piece id deltas (first = id, then id − previous id; ids ascending)
    point data: for each piece in directory order,
        ceil((wx + wy) × (n − 1) / 8) bytes holding (n − 1) pairs (dx, dy):
        dx = zigzag delta x in steps, wx bits; then dy, wy bits; pairs follow each other;
        bits are taken least significant first from consecutive bytes (bit k of the
        piece's bit stream is bit k mod 8 of byte k div 8); the last byte is zero-padded.
        Each delta is a point minus the previous point of the same piece.

A *group* is all lines of one layer and level with the same rank and kind (so
the rank filter is a per-group test). Within a group, lines that meet end to end
with nothing else at the junction were joined into one line; each line was then cut
into pieces of at most 64 points, consecutive pieces sharing their joint point, so
pieces can be drawn independently. Piece ids are 0-based in directory order. The
data of piece *i* starts after the data of pieces 0 … i−1 (sizes from the
directory), so a reader may keep the point data packed and decode only the
pieces it draws.

Decoding a piece: `x0 = (Σ dx0 of pieces 0 … i) × step`; next points add
`unzigzag(dx) × step`. Bounding box: `min x = x0 − west × step`, etc.

### 5.1 Kinds stored

- coastline: "Coastline"
- lake shores: "Lake", "Reservoir", "Alkaline Lake"
- rivers: "River", "River (Intermittent)", "Lake Centerline", "Canal"
  ("Lake Centerline" = a river's course through a lake)
- national borders: `FEATURECLA` + "; " + `TYPE`: "International boundary (verify)",
  "Disputed (please verify)", "Indefinite (please verify)", "Line of control (please verify)",
  "Overlay limit", "Indeterminant frontier", "Lease limit", "Unrecognized", each with "; Land" or
  "; Water Indicator" (a border across a lake or river)
- internal borders: "Admin-1 boundary", "Admin-1 region boundary", "Admin-1 statistical boundary",
  "Admin-1 statistical meta bounds", "Admin-1 boundary indicator", "Unrecognized Admin-1 boundary".
  In countries where Natural Earth's admin-1 units are provinces (Italy, France, Spain…), the region
  borders are the "Admin-1 region boundary" lines and plain "Admin-1 boundary" lines are province borders;
  a reader that wants regions only can draw just that kind there.
- roads: `type`, plus "; expressway" when `expressway` = 1 (§6)

## 6. Roads kept

From `ne_10m_roads`: `featurecla` = "Road" and (`type` ∈ {"Major Highway", "Beltway",
"Bypass"} or `expressway` = 1): 10 098 of 56 600 features. Left out: "Secondary
Highway", "Road", "Track", "Unknown" (unless `expressway` = 1) and all ferries.

## 7. Spatial index

5° × 5° cells, 72 columns × 36 rows, with x, y in 1e-5 degree units:

    col  = min(71, (x + 18 000 000) div 500 000)
    row  = min(35, (y +  9 000 000) div 500 000)
    cell = row × 72 + col

(`div` = floor division; +180° falls in column 71, +90° in row 35). Every piece is
listed in exactly the cells from (col(min x), row(min y)) to (col(max x), row(max y))
inclusive, i.e. every cell its bounding box touches, and in no other.

Selecting pieces for a view centred at (lat0, lon0) with radius r km: let
d = r / 6371.0088 radians, in degrees D.
- Latitude range lat0 − D … lat0 + D. If it reaches ±90°, use longitude −180 … 180.
- Otherwise Δlon = asin(sin d / cos lat0) (full circle if the argument ≥ 1) and the
  longitude range lon0 − Δlon … lon0 + Δlon, split into two boxes where it passes ±180.

Take the cells of the box(es), the union of their piece ids, and keep the pieces whose
bounding box intersects a box and whose group passes the rank rule (§4).
(r here is the distance to the farthest point to draw: half the diagonal for a
square view if the corners matter.)

## 8. `FILL` section (layer 1: lakes as triangles)

    uv   n_polygons
    n_polygons × polygon:
        u8   rank                   §4
        uv   n_rings                ring 0 is the outer shore, the others islands (holes)
        n_rings × ring:
            sv   dpiece             first piece id of the ring in the lake-shore LINE section of the
                                    same level, minus the previous ring's first piece id (first: minus 0)
            uv   piece_count        the ring is pieces first … first + piece_count − 1
        uv   n_triangles
        n_triangles × (sv da, sv db, sv dc)
                                    vertex indices: a = previous triangle's a + da (first: 0 + da),
                                    b = a + db, c = a + dc

Polygon vertices: for each ring in order, concatenate its pieces (taking the joint
point shared by consecutive pieces once), drop the ring's last point (it repeats
the first), and append to the polygon's vertex list; triangle indices are 0-based
into that list. Triangles are counter-clockwise in (x, y), do not overlap, and
exactly cover the outer ring minus the islands (checked: `controlli.txt`, D). They
were computed in the plane (x·cos lat_mean, y): project the vertices before
drawing. Every lake whose shore ring is present at a level has a polygon (2 107 /
2 073 / 532 polygons at levels 0 / 1 / 2; one exception: at level 2 the
19-point ring of "St. Marys River" folds onto itself after rounding to the 1.1 km
step, and has its shore line but no triangles), so a linear scan of polygons
(bounding box from their vertices, computed once at load) is enough; apply the rank rule.

## 9. `PLAC` section (layer 6, level 255)

    strtab  kinds                   Natural Earth featurecla: "Populated place", "Admin-0 capital",
                                    "Admin-1 capital", "Scientific station", …
    uv      n_places
    n_places × place, sorted by rank ascending, then population descending:
        sv   dx, sv dy              position minus previous place (first: minus 0,0), 1e-5 degree units
        u8   rank                   min_zoom × 10 (§4)
        uv   kind                   index into kinds
        uv   population             pop_max (0 if unknown)
        str  name                   name to show
        str  alt                    other name, empty if none

`name` is the Italian name, column `NAME_IT` of the full places file (UTF-8, as its
`.cpg` says; filled for all 7 342 places): "Milano", "Torino", "Monaco di Baviera",
"Ginevra", "Zurigo", "Colonia", "Londra", "Parigi", "San Paolo", "Città del Messico";
where `NAME_IT` is empty `NAME` would be used (never happens in this build). `alt` is
Natural Earth's `NAME` when it differs from `name` ("Milan", "Munich", "Zürich"…),
otherwise empty.

Labelling: walk the list (already in priority order), skip places outside the view
or failing the rank rule, and label while there is room.

## 10. Sizes (this build)

See `controlli.txt`, A, for bytes, groups, pieces and points per layer and level.
Total 5 785 216 bytes (round 2).
