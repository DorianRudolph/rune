//! Host-side KaTeX font rasteriser (`rune-font` + `rune-svg` on native, `rune-font` + browser
//! Canvas 2D on `wasm32`) for validated `RM01` display lists.
//!
//! - Zero work at startup: the deflated 20-font KaTeX pack (embedded on native, lazily fetched
//!   on browser `wasm32` via `web_worker`) inflates once on the first math rasterisation, and
//!   each individual TTF is parsed with `rune_font::FontRef` lazily on first use.
//! - Hard texture and memory bounds: `px_w <= 4096`, `px_h <= 4096` (safe on both `ImageAtlas`
//!   8192 and WebGL2 `max_texture_dimension_2d = 4096`), `px_w * px_h <= 1_048_576` (4 MiB max
//!   RGBA against an 8 MiB LRU cache, preventing self-eviction / whole-cache wipes).
//! - All geometry and dashes are clipped to canvas bounds with a hard dash cap (`MAX_DASHES`).

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rune::{Color, Pixels};
use rune_font::{Cmap, FontRef, GlyphId, GlyphScratch};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use rune_font::OutlineSink;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use rune_svg::path_stroke::{PathBuf, PathBuilder, PathStroker, Segment, Stroke};

use super::wire::{DisplayItem, DisplayList, PathCmd};

/// Maximum bitmap width or height in physical pixels (used by web Canvas 2D rasterisation).
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(super) const MAX_TEXTURE_DIM: u32 = 4096;
/// Maximum total pixels in one math bitmap (used by web Canvas 2D rasterisation).
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(super) const MAX_CANVAS_PIXELS: u64 = 1_048_576;
/// Maximum logical bounds in points before scaling.
const MAX_LOGICAL_WIDTH: f32 = 4096.0;
const MAX_LOGICAL_HEIGHT: f32 = 1024.0;
/// Maximum dashed segments drawn for any single `\hdashline` / proof-tree rule.
pub(super) const MAX_DASHES: usize = 2048;
/// Safety padding around rasterised bitmaps in logical points (used on web Canvas 2D).
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
const RASTER_MARGIN_PT: f32 = 2.0;
/// KaTeX display math uses `1.21em` relative to surrounding body font (`katex.css`).
const KATEX_EM_RATIO: f32 = 1.21;
/// Hard ceiling on inflating `katex-fonts.pack.deflate` (actual pack is 514,049 bytes).
const MAX_FONT_PACK_BYTES: usize = 1024 * 1024;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) static KATEX_FONTS_PACK_DEFLATE: &[u8] = include_bytes!("../../assets/math/katex-fonts.pack.deflate");

const FONT_NAMES: [&str; 20] = [
    "AMS-Regular",
    "Caligraphic-Bold",
    "Caligraphic-Regular",
    "Fraktur-Bold",
    "Fraktur-Regular",
    "Main-Bold",
    "Main-BoldItalic",
    "Main-Italic",
    "Main-Regular",
    "Math-BoldItalic",
    "Math-Italic",
    "SansSerif-Bold",
    "SansSerif-Italic",
    "SansSerif-Regular",
    "Script-Regular",
    "Size1-Regular",
    "Size2-Regular",
    "Size3-Regular",
    "Size4-Regular",
    "Typewriter-Regular",
];

pub(super) const MAIN_REGULAR_IDX: usize = 8;

pub(super) struct FontStore {
    pack: Vec<u8>,
    ranges: [Option<(usize, usize)>; 20],
    _lease: procwatch::Lease,
}

static FONTS: Mutex<Option<Arc<FontStore>>> = Mutex::new(None);

fn font_index(name: &str) -> Option<usize> {
    let stripped = name.strip_prefix("KaTeX_").unwrap_or(name);
    let stripped = stripped.strip_suffix(".ttf").unwrap_or(stripped);
    FONT_NAMES.binary_search(&stripped).ok()
}

/// Inflates a raw RFC 1951 math asset with strict output and block caps (matching the former
/// `rune_core::deflate::inflate_raw_stream` bounds for fetched `wasm32` payloads).
pub(super) fn inflate_raw_asset(src: &[u8], max_out_bytes: usize) -> Option<Vec<u8>> {
    let mut limits = rune_deflate::InflateLimits::new(max_out_bytes);
    limits.max_blocks = Some(4_096usize.saturating_add(max_out_bytes / 256));
    limits.max_consecutive_empty_blocks = Some(64);
    limits.max_total_empty_blocks = Some(64);
    let mut out = Vec::new();
    let mut scratch = rune_deflate::InflateScratch::new();
    rune_deflate::inflate_raw_stream_with_limits(src, 0, &mut out, limits, &mut scratch).ok()?;
    Some(out)
}

pub(super) fn load_font_store_from_deflate(deflated: &[u8]) -> Option<FontStore> {
    let mut pack = inflate_raw_asset(deflated, MAX_FONT_PACK_BYTES)?;
    if pack.len() < 8 || &pack[..4] != b"KF01" {
        return None;
    }
    let count = u32::from_le_bytes([pack[4], pack[5], pack[6], pack[7]]) as usize;
    if count != FONT_NAMES.len() {
        return None;
    }
    let mut pos = 8usize;
    let mut ranges = [None; 20];
    for _ in 0..count {
        let name_len = *pack.get(pos)? as usize;
        pos = pos.checked_add(1)?;
        let name_end = pos.checked_add(name_len)?;
        let name = std::str::from_utf8(pack.get(pos..name_end)?).ok()?;
        pos = name_end;
        let len_end = pos.checked_add(4)?;
        let lb = pack.get(pos..len_end)?;
        let data_len = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
        pos = len_end;
        let data_end = pos.checked_add(data_len)?;
        if data_end > pack.len() {
            return None;
        }
        if let Some(idx) = font_index(name) {
            ranges[idx] = Some((pos, data_end));
        }
        pos = data_end;
    }
    pack.shrink_to_fit();
    let lease = super::cache::MATH_GAUGE.track(pack.capacity());
    Some(FontStore { pack, ranges, _lease: lease })
}

fn load_font_store() -> Option<FontStore> {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        load_font_store_from_deflate(KATEX_FONTS_PACK_DEFLATE)
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        let deflated = super::web_worker::fonts_pack_deflate()?;
        let store = load_font_store_from_deflate(&deflated);
        if store.is_none() {
            super::web_worker::note_fonts_decode_failed();
        }
        store
    }
}

fn font_store() -> Option<Arc<FontStore>> {
    {
        let guard = FONTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(store) = guard.as_ref() {
            return Some(Arc::clone(store));
        }
    }
    let loaded = Arc::new(load_font_store()?);
    let mut guard = FONTS.lock().unwrap_or_else(|e| e.into_inner());
    Some(Arc::clone(guard.get_or_insert_with(|| loaded)))
}

/// Detaches the cached inflated KaTeX font pack under `FONTS`'s lock and returns it so the
/// caller can drop the backing buffer and `MATH_GAUGE` lease outside any mutex.
pub(super) fn take_font_store() -> Option<Arc<FontStore>> {
    FONTS.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// Drops the cached inflated KaTeX font pack, returning its heap bytes and `MATH_GAUGE` lease.
/// Re-inflates lazily on the next math rasterisation.
pub(super) fn clear_font_store() {
    drop(take_font_store());
}

/// Serializes math unit tests that assert on process-wide `FONTS` load/clear state.
#[cfg(all(test, not(all(target_arch = "wasm32", target_os = "unknown"))))]
pub(crate) static FONT_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(all(test, not(all(target_arch = "wasm32", target_os = "unknown"))))]
pub(super) fn font_store_bytes() -> usize {
    FONTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.pack.capacity())
}

struct ParsedFace<'a> {
    font: FontRef<'a>,
    cmap: Cmap<'a>,
    units_per_em: f32,
}

impl ParsedFace<'_> {
    #[inline]
    fn map_glyph(&self, ch: char) -> Option<GlyphId> {
        self.cmap.map(ch).filter(|&g| g != GlyphId::NOTDEF)
    }
}

pub(super) struct FontFaces<'a> {
    store: &'a FontStore,
    parsed: [OnceLock<Option<ParsedFace<'a>>>; 20],
}

impl<'a> FontFaces<'a> {
    fn new(store: &'a FontStore) -> Self {
        Self { store, parsed: [const { OnceLock::new() }; 20] }
    }

    fn at(&self, idx: usize) -> Option<&ParsedFace<'a>> {
        self.parsed[idx]
            .get_or_init(|| {
                let (start, end) = self.store.ranges[idx]?;
                let font = FontRef::from_data(&self.store.pack[start..end]).ok()?;
                let head = font.head().ok()?;
                let cmap = font.cmap().ok()?;
                Some(ParsedFace { font, cmap, units_per_em: f32::from(head.units_per_em).max(1.0) })
            })
            .as_ref()
    }

    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn resolve_with_index(&self, name: &str) -> Option<(usize, &ParsedFace<'a>)> {
        if let Some(idx) = font_index(name)
            && let Some(f) = self.at(idx)
        {
            return Some((idx, f));
        }
        Some((MAIN_REGULAR_IDX, self.at(MAIN_REGULAR_IDX)?))
    }

    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    fn resolve(&self, name: &str) -> Option<&ParsedFace<'a>> {
        if let Some(idx) = font_index(name)
            && let Some(f) = self.at(idx)
        {
            return Some(f);
        }
        self.at(MAIN_REGULAR_IDX)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
struct DiagramPathPen {
    cmds: Vec<rune::PathCommand>,
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl OutlineSink for DiagramPathPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.cmds.push(rune::PathCommand::MoveTo([x, -y]));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.cmds.push(rune::PathCommand::LineTo([x, -y]));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.cmds.push(rune::PathCommand::QuadTo([cx0, -cy0], [x, -y]));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.cmds.push(rune::PathCommand::CubicTo([cx0, -cy0], [cx1, -cy1], [x, -y]));
    }
    fn close(&mut self) {
        self.cmds.push(rune::PathCommand::Close);
    }
}

#[inline]
fn color_rgba8(c: Color) -> [u8; 4] {
    [
        (c.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        (c.a.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

/// Validates and clamps math rasterization inputs to the KaTeX `1.21em` domain shared with the
/// cache key, returning `(em_pt, default_rgba, scale)` or `None` on non-finite or non-positive input.
#[inline]
pub(super) fn resolve_params(body_pt: f32, ink: Color, scale: f32) -> Option<(f32, [u8; 4], f32)> {
    if !body_pt.is_finite()
        || body_pt <= 0.0
        || !scale.is_finite()
        || scale <= 0.0
        || !ink.r.is_finite()
        || !ink.g.is_finite()
        || !ink.b.is_finite()
        || !ink.a.is_finite()
    {
        return None;
    }
    let em_pt = (body_pt * KATEX_EM_RATIO).clamp(8.0, 72.0);
    Some((em_pt, color_rgba8(ink), scale.clamp(0.5, 6.0)))
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
#[inline]
pub(super) fn resolve_color(item_color: [u8; 4], default_rgba: [u8; 4]) -> [u8; 4] {
    // RaTeX leaves unstyled items at opaque black (0, 0, 0, 255); recolour those to theme `ink`
    // while preserving explicit `\color{...}` colours.
    if item_color == [0, 0, 0, 255] { default_rgba } else { item_color }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[inline]
fn resolve_shape_color(item_color: [u8; 4], default_ink: Color) -> Color {
    // RaTeX leaves unstyled items at opaque black (0, 0, 0, 255); recolour those directly to the
    // linear theme `ink` while decoding explicit `\color{...}` sRGB channels into linear `Color`.
    if item_color == [0, 0, 0, 255] {
        default_ink
    } else {
        Color {
            r: rune_core::color::srgb_decode(f32::from(item_color[0]) / 255.0),
            g: rune_core::color::srgb_decode(f32::from(item_color[1]) / 255.0),
            b: rune_core::color::srgb_decode(f32::from(item_color[2]) / 255.0),
            a: f32::from(item_color[3]) / 255.0,
        }
    }
}

/// Prepared equation ready for GPU drawing: resolution-independent vector [`rune::Shape`] on
/// native (drawn through Rune's Windfoil GPU curve pipeline) or Canvas 2D [`Pixels`] on web.
#[derive(Clone)]
pub(super) struct Rasterized {
    pub(super) pixels: Pixels,
    pub(super) shape: Option<Arc<rune::Shape>>,
    pub(super) width_pt: f32,
    pub(super) height_pt: f32,
    /// The baseline below the equation's top edge, and the clear margin around the ink, in points.
    pub(super) baseline_pt: f32,
    pub(super) margin_pt: f32,
    pub(super) byte_len: usize,
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
/// Backend-specific drawing primitives driven by the web [`walk_display_list`] walker.
pub(super) trait RasterBackend {
    fn draw_glyph(
        &mut self,
        font: &FontRef<'_>,
        gid: GlyphId,
        scale: f32,
        scratch: &mut GlyphScratch,
        ox: f32,
        oy: f32,
        rgba: [u8; 4],
    ) -> Option<()>;
    fn fill_rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, rgba: [u8; 4]);
    fn draw_path(
        &mut self,
        ox: f32,
        oy: f32,
        em_px: f32,
        fill: bool,
        rgba: [u8; 4],
        commands: &[PathCmd],
    ) -> Option<()>;
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
/// Web Canvas 2D `RM01` display-list walker.
#[allow(clippy::too_many_arguments)]
pub(super) fn walk_display_list<B: RasterBackend>(
    backend: &mut B,
    dl: &DisplayList<'_>,
    faces: &FontFaces<'_>,
    px_w: u32,
    px_h: u32,
    em_px: f32,
    margin_px: f32,
    default_rgba: [u8; 4],
) -> Option<()> {
    // RaTeX's display list places every item from the box's top edge (`to_display_list` starts at
    // `baseline_y = root.height`), so only the margin offsets it.
    let top = margin_px;
    let canvas_w = px_w as f32;
    let canvas_h = px_h as f32;
    let mut scratch = GlyphScratch::new();

    for item in &dl.items {
        match item {
            DisplayItem::Glyph { x, y, scale: g_scale, char_code, color, font } => {
                let ch = char::from_u32(*char_code)?;
                // Skip whitespace codepoints; fail cleanly on unmapped printable glyphs (e.g. CJK/emoji)
                // so the block falls back to highlighted code instead of leaving blank holes.
                if ch.is_whitespace() {
                    continue;
                }
                let primary = faces.resolve(font)?;
                let (face, gid) = match primary.map_glyph(ch) {
                    Some(g) => (primary, g),
                    None => {
                        let fallback = faces.at(MAIN_REGULAR_IDX)?;
                        let g = fallback.map_glyph(ch)?;
                        (fallback, g)
                    }
                };
                let gx = margin_px + x * em_px;
                let gy = top + y * em_px;
                if gx < -em_px * 4.0 || gx > canvas_w + em_px * 4.0 || gy < -em_px * 4.0 || gy > canvas_h + em_px * 4.0
                {
                    continue;
                }
                let font_px = (g_scale * em_px).clamp(1.0, 512.0);
                backend.draw_glyph(
                    &face.font,
                    gid,
                    font_px / face.units_per_em,
                    &mut scratch,
                    gx,
                    gy,
                    resolve_color(*color, default_rgba),
                )?;
            }
            DisplayItem::Line { x, y, width, thickness, color, dashed } => {
                let lx = margin_px + x * em_px;
                let lw = width * em_px;
                let lh = (thickness * em_px).max(1.0);
                let ly = top + y * em_px - lh * 0.5;
                // Clip strictly to canvas bounds before iterating dashes (prevents off-canvas
                // and f32-ULP infinite loops on huge `\hdashline` / `\rule` widths).
                let x0 = lx.max(0.0);
                let x1 = (lx + lw).min(canvas_w);
                let y0 = ly.max(0.0);
                let y1 = (ly + lh).min(canvas_h);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let rgba = resolve_color(*color, default_rgba);
                if *dashed {
                    let dash = (0.18 * em_px).max(2.0);
                    let gap = (0.12 * em_px).max(1.5);
                    let period = dash + gap;
                    let start_k = ((x0 - lx) / period).floor().max(0.0);
                    let mut cx = lx + start_k * period;
                    for _ in 0..MAX_DASHES {
                        if cx >= x1 {
                            break;
                        }
                        let seg0 = cx.max(x0);
                        let seg1 = (cx + dash).min(x1);
                        if seg1 > seg0 {
                            backend.fill_rect(seg0, y0, seg1, y1, rgba);
                        }
                        cx += period;
                    }
                } else {
                    backend.fill_rect(x0, y0, x1, y1, rgba);
                }
            }
            DisplayItem::Rect { x, y, width, height, color } => {
                let rx = margin_px + x * em_px;
                let ry = top + y * em_px;
                let rw = width * em_px;
                let rh = height * em_px;
                let x0 = rx.max(0.0);
                let y0 = ry.max(0.0);
                let x1 = (rx + rw).min(canvas_w);
                let y1 = (ry + rh).min(canvas_h);
                if x1 > x0 && y1 > y0 {
                    backend.fill_rect(x0, y0, x1, y1, resolve_color(*color, default_rgba));
                }
            }
            DisplayItem::Path { x, y, fill, color, commands } => {
                if commands.is_empty() {
                    continue;
                }
                let ox = margin_px + x * em_px;
                let oy = top + y * em_px;
                backend.draw_path(ox, oy, em_px, *fill, resolve_color(*color, default_rgba), commands)?;
            }
        }
    }
    Some(())
}

/// Windfoil outline budget for KaTeX TrueType math glyphs & paths: Computer Modern glyphs
/// routinely contain touching/self-intersecting non-zero-winding contours (e.g. `\gamma`,
/// `\mathcal{A}`), which Windfoil's analytic shader evaluates natively without ear-clipping.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const MATH_PATH_BUDGET: rune::PathBudget = rune::PathBudget::DEFAULT
    .with_allow_self_intersection(true)
    .with_max_curves_per_band(96)
    .with_max_projected_area_px(1024.0 * 1024.0);

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn build_vector_native(
    dl: &DisplayList<'_>,
    faces: &FontFaces<'_>,
    width_pt: f32,
    height_pt: f32,
    em_pt: f32,
    default_ink: Color,
) -> Option<(Arc<rune::Shape>, usize)> {
    let mut shape = rune::Shape::with_capacity(dl.items.len());
    let mut scratch = GlyphScratch::new();
    let mut glyph_cache: HashMap<(usize, u16, u32), Option<rune::DiagramPathSpec>> = HashMap::new();
    let mut stroker = PathStroker::new();
    let mut stroked = PathBuf::new();
    let mut accounted_bytes: usize = std::mem::size_of::<rune::Shape>();

    for item in &dl.items {
        match item {
            DisplayItem::Glyph { x, y, scale: g_scale, char_code, color, font } => {
                let ch = char::from_u32(*char_code)?;
                // Skip whitespace codepoints; fail cleanly on unmapped printable glyphs (e.g. CJK/emoji)
                // so the block falls back to highlighted code instead of leaving blank holes.
                if ch.is_whitespace() {
                    continue;
                }
                let (primary_idx, primary) = faces.resolve_with_index(font)?;
                let (face_idx, face, gid) = match primary.map_glyph(ch) {
                    Some(g) => (primary_idx, primary, g),
                    None => {
                        let fallback = faces.at(MAIN_REGULAR_IDX)?;
                        let g = fallback.map_glyph(ch)?;
                        (MAIN_REGULAR_IDX, fallback, g)
                    }
                };
                let gx = x * em_pt;
                let gy = y * em_pt;
                if gx < -em_pt * 4.0 || gx > width_pt + em_pt * 4.0 || gy < -em_pt * 4.0 || gy > height_pt + em_pt * 4.0 {
                    continue;
                }
                let font_pt = (g_scale * em_pt).clamp(1.0, 512.0);
                let outline_scale = font_pt / face.units_per_em;
                let cache_key = (face_idx, gid.to_u16(), outline_scale.to_bits());
                let spec_opt = glyph_cache.entry(cache_key).or_insert_with(|| {
                    let mut pen = DiagramPathPen { cmds: Vec::new() };
                    if face.font.outline_glyph_scaled(gid, &[], outline_scale, &mut scratch, &mut pen).is_err()
                        || pen.cmds.is_empty()
                    {
                        return None;
                    }
                    accounted_bytes = accounted_bytes.saturating_add(
                        pen.cmds.len().saturating_mul(std::mem::size_of::<rune::PathCommand>()),
                    );
                    Some(rune::DiagramPathSpec::new(pen.cmds))
                });
                if let Some(spec) = spec_opt.as_ref() {
                    shape = shape.fill_diagram_path_at(
                        spec.clone(),
                        [gx, gy],
                        resolve_shape_color(*color, default_ink),
                        MATH_PATH_BUDGET,
                    );
                }
            }
            DisplayItem::Line { x, y, width, thickness, color, dashed } => {
                let lx = x * em_pt;
                let lw = width * em_pt;
                let lh = (thickness * em_pt).max(0.35);
                let ly = y * em_pt - lh * 0.5;
                // Clip strictly to logical bounds before iterating dashes (prevents off-canvas
                // and f32-ULP infinite loops on huge `\hdashline` / `\rule` widths).
                let x0 = lx.max(0.0);
                let x1 = (lx + lw).min(width_pt);
                let y0 = ly.max(-em_pt);
                let y1 = (ly + lh).min(height_pt + em_pt);
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let col = resolve_shape_color(*color, default_ink);
                if *dashed {
                    let dash = (0.18 * em_pt).max(1.5);
                    let gap = (0.12 * em_pt).max(1.0);
                    let period = dash + gap;
                    let start_k = ((x0 - lx) / period).floor().max(0.0);
                    let mut cx = lx + start_k * period;
                    for _ in 0..MAX_DASHES {
                        if cx >= x1 {
                            break;
                        }
                        let seg0 = cx.max(x0);
                        let seg1 = (cx + dash).min(x1);
                        if seg1 > seg0 {
                            shape = shape.rect([seg0, y0, seg1 - seg0, y1 - y0], col);
                        }
                        cx += period;
                    }
                } else {
                    shape = shape.rect([x0, y0, x1 - x0, y1 - y0], col);
                }
            }
            DisplayItem::Rect { x, y, width, height, color } => {
                let rx = x * em_pt;
                let ry = y * em_pt;
                let rw = width * em_pt;
                let rh = height * em_pt;
                let x0 = rx.max(0.0);
                let y0 = ry.max(-em_pt);
                let x1 = (rx + rw).min(width_pt);
                let y1 = (ry + rh).min(height_pt + em_pt);
                if x1 > x0 && y1 > y0 {
                    shape = shape.rect([x0, y0, x1 - x0, y1 - y0], resolve_shape_color(*color, default_ink));
                }
            }
            DisplayItem::Path { x, y, fill, color, commands } => {
                if commands.is_empty() {
                    continue;
                }
                let ox = x * em_pt;
                let oy = y * em_pt;
                let col = resolve_shape_color(*color, default_ink);
                let cmds: Vec<rune::PathCommand> = if *fill {
                    commands
                        .iter()
                        .map(|&cmd| match cmd {
                            PathCmd::MoveTo(px, py) => rune::PathCommand::MoveTo([px * em_pt, py * em_pt]),
                            PathCmd::LineTo(px, py) => rune::PathCommand::LineTo([px * em_pt, py * em_pt]),
                            PathCmd::QuadTo(x1, y1, px, py) => {
                                rune::PathCommand::QuadTo([x1 * em_pt, y1 * em_pt], [px * em_pt, py * em_pt])
                            }
                            PathCmd::CubicTo(x1, y1, x2, y2, px, py) => rune::PathCommand::CubicTo(
                                [x1 * em_pt, y1 * em_pt],
                                [x2 * em_pt, y2 * em_pt],
                                [px * em_pt, py * em_pt],
                            ),
                            PathCmd::Close => rune::PathCommand::Close,
                        })
                        .collect()
                } else {
                    let mut pb = PathBuilder::new();
                    for &cmd in commands {
                        match cmd {
                            PathCmd::MoveTo(px, py) => pb.move_to(px * em_pt, py * em_pt),
                            PathCmd::LineTo(px, py) => pb.line_to(px * em_pt, py * em_pt),
                            PathCmd::QuadTo(x1, y1, px, py) => pb.quad_to(x1 * em_pt, y1 * em_pt, px * em_pt, py * em_pt),
                            PathCmd::CubicTo(x1, y1, x2, y2, px, py) => {
                                pb.cubic_to(x1 * em_pt, y1 * em_pt, x2 * em_pt, y2 * em_pt, px * em_pt, py * em_pt)
                            }
                            PathCmd::Close => pb.close(),
                        }
                    }
                    let mut out_cmds = Vec::new();
                    let stroke = Stroke { width: (0.04 * em_pt).max(0.35), ..Stroke::default() };
                    if let Some(path) = pb.finish()
                        && stroker.stroke_into(&path, &stroke, 1.0, &mut stroked)
                    {
                        for seg in stroked.segments() {
                            match seg {
                                Segment::MoveTo(p) => out_cmds.push(rune::PathCommand::MoveTo([p.x, p.y])),
                                Segment::LineTo(p) => out_cmds.push(rune::PathCommand::LineTo([p.x, p.y])),
                                Segment::QuadTo(c, p) => out_cmds.push(rune::PathCommand::QuadTo([c.x, c.y], [p.x, p.y])),
                                Segment::CubicTo(c1, c2, p) => {
                                    out_cmds.push(rune::PathCommand::CubicTo([c1.x, c1.y], [c2.x, c2.y], [p.x, p.y]))
                                }
                                Segment::Close => out_cmds.push(rune::PathCommand::Close),
                                Segment::ConicTo(c, p, _) => {
                                    out_cmds.push(rune::PathCommand::QuadTo([c.x, c.y], [p.x, p.y]))
                                }
                            }
                        }
                    }
                    out_cmds
                };
                if !cmds.is_empty() {
                    accounted_bytes = accounted_bytes.saturating_add(
                        cmds.len().saturating_mul(std::mem::size_of::<rune::PathCommand>()),
                    );
                    shape = shape.fill_diagram_path_at(
                        rune::DiagramPathSpec::new(cmds),
                        [ox, oy],
                        col,
                        MATH_PATH_BUDGET,
                    );
                }
            }
        }
    }

    accounted_bytes = accounted_bytes.saturating_add(shape.ops.len().saturating_mul(96));
    Some((Arc::new(shape), accounted_bytes))
}

/// Prepares a validated `DisplayList` for GPU rendering: resolution-independent vector
/// [`rune::Shape`] on native, or straight-alpha RGBA [`Pixels`] on browser `wasm32`.
/// Returns `None` if dimensions exceed host caps or a printable glyph is unsupported.
pub(super) fn rasterize(dl: &DisplayList<'_>, body_pt: f32, ink: Color, scale: f32) -> Option<Rasterized> {
    let (em_pt, _default_rgba, _scale) = resolve_params(body_pt, ink, scale)?;

    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let width_pt = dl.width * em_pt;
        let height_pt = (dl.height + dl.depth) * em_pt;
        if !width_pt.is_finite()
            || !height_pt.is_finite()
            || width_pt <= 0.0
            || height_pt <= 0.0
            || width_pt > MAX_LOGICAL_WIDTH
            || height_pt > MAX_LOGICAL_HEIGHT
        {
            return None;
        }
        let store = font_store()?;
        let faces = FontFaces::new(&store);
        let (shape, byte_len) = build_vector_native(dl, &faces, width_pt, height_pt, em_pt, ink)?;
        Some(Rasterized {
            pixels: Pixels::new(),
            shape: Some(shape),
            width_pt,
            height_pt,
            baseline_pt: dl.height * em_pt,
            margin_pt: 0.0,
            byte_len,
        })
    }

    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        let logical_w = dl.width * em_pt + 2.0 * RASTER_MARGIN_PT;
        let logical_h = (dl.height + dl.depth) * em_pt + 2.0 * RASTER_MARGIN_PT;
        if !logical_w.is_finite()
            || !logical_h.is_finite()
            || logical_w <= 0.0
            || logical_h <= 0.0
            || logical_w > MAX_LOGICAL_WIDTH
            || logical_h > MAX_LOGICAL_HEIGHT
        {
            return None;
        }
        let px_w = (logical_w * _scale).ceil() as u32;
        let px_h = (logical_h * _scale).ceil() as u32;
        if px_w == 0
            || px_h == 0
            || px_w > MAX_TEXTURE_DIM
            || px_h > MAX_TEXTURE_DIM
            || (px_w as u64).saturating_mul(px_h as u64) > MAX_CANVAS_PIXELS
        {
            return None;
        }
        let store = font_store()?;
        let faces = FontFaces::new(&store);
        let em_px = em_pt * _scale;
        let margin_px = RASTER_MARGIN_PT * _scale;
        let out = super::raster_web::rasterize_rgba(dl, &faces, px_w, px_h, em_px, margin_px, _default_rgba)?;
        let byte_len = out.len();
        let pixels = Pixels::new();
        pixels.set(px_w, px_h, out);
        Some(Rasterized {
            pixels,
            shape: None,
            width_pt: px_w as f32 / _scale,
            height_pt: px_h as f32 / _scale,
            baseline_pt: RASTER_MARGIN_PT + dl.height * em_pt,
            margin_pt: RASTER_MARGIN_PT,
            byte_len,
        })
    }
}

#[cfg(all(test, not(all(target_arch = "wasm32", target_os = "unknown"))))]
mod tests {
    use super::*;

    #[test]
    fn all_katex_glyphs_compile_within_math_path_budget() {
        let store = load_font_store_from_deflate(KATEX_FONTS_PACK_DEFLATE).expect("font pack");
        let faces = FontFaces::new(&store);
        let mut scratch = GlyphScratch::new();
        let mut total_glyphs = 0usize;
        let mut failures: Vec<(String, u16, rune::PathFallbackReason)> = Vec::new();

        for (idx, name) in FONT_NAMES.iter().enumerate() {
            let face = faces.at(idx).expect("katex face");
            let num_glyphs = face.font.maxp().map(|m| m.num_glyphs).unwrap_or(0);
            let outline_scale = 16.0 / face.units_per_em;
            for gid_u16 in 1..num_glyphs {
                let gid = GlyphId::new(gid_u16);
                let mut pen = DiagramPathPen { cmds: Vec::new() };
                if face
                    .font
                    .outline_glyph_scaled(gid, &[], outline_scale, &mut scratch, &mut pen)
                    .is_err()
                    || pen.cmds.is_empty()
                {
                    continue;
                }
                total_glyphs += 1;
                let spec = rune::DiagramPathSpec::new(pen.cmds);
                let xform = rune::DiagramPathTransform::Uniform2D { scale: 2.0 };
                if let Err(reason) = rune::text::outline::compile_diagram_path(&spec, xform, &MATH_PATH_BUDGET) {
                    failures.push(((*name).to_owned(), gid_u16, reason));
                }
            }
        }
        assert!(total_glyphs > 2000, "expected full 20-font KaTeX pack, got {total_glyphs}");
        assert!(
            failures.is_empty(),
            "{} KaTeX glyphs exceeded MATH_PATH_BUDGET: {:?}",
            failures.len(),
            &failures[..failures.len().min(10)]
        );
    }
}
