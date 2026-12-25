//! The loops that GeoMaker spends most of its time in, on flat arrays. Each one does the same
//! arithmetic, in the same order and precision, as the NumPy (or Python) code it stands in for, which
//! stays as the fallback. `kernels.py` calls these; `python rust/build.py` rebuilds static/kernels.wasm.
//!
//! All arrays are flat, row by row. Sizes are in cells. No dependencies and no allocation by the caller's
//! side except `scratch`, which the browser uses to copy arrays in.

use std::cell::UnsafeCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::slice::{from_raw_parts as read, from_raw_parts_mut as write};

struct Scratch(UnsafeCell<Vec<u64>>);
unsafe impl Sync for Scratch {} // only used by WebAssembly, which has one thread
static SCRATCH: Scratch = Scratch(UnsafeCell::new(Vec::new()));

/// Room for `bytes` bytes, 8-byte aligned, valid until the next call.
#[no_mangle]
pub unsafe extern "C" fn scratch(bytes: usize) -> *mut u8 {
    let room = &mut *SCRATCH.0.get();
    if room.len() * 8 < bytes {
        *room = vec![0; (bytes + 7) / 8];
    }
    room.as_mut_ptr().cast()
}

// -- random noise on a ball (geomaker.ball_noise) ------------------------------

const PCG_MULT: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// NumPy's PCG64, able to jump to the n-th number of its stream in four steps.
struct Stream {
    start: u128,
    inc: u128,
    jump: Vec<[(u128, u128); 256]>,
}

impl Stream {
    fn new(start: u128, inc: u128) -> Stream {
        let mut jump = vec![[(1u128, 0u128); 256]; 4];
        let (mut mult, mut plus) = (PCG_MULT, inc); // one step
        for table in jump.iter_mut() {
            for d in 1..256 {
                let (m, p) = table[d - 1];
                table[d] = (m.wrapping_mul(mult), p.wrapping_mul(mult).wrapping_add(plus));
            }
            let (m, p) = table[255];
            (mult, plus) = (m.wrapping_mul(mult), p.wrapping_mul(mult).wrapping_add(plus));
        }
        Stream { start, inc, jump }
    }

    /// The state after `n` steps.
    fn at(&self, n: u32) -> u128 {
        let mut s = self.start;
        for (byte, table) in self.jump.iter().enumerate() {
            let (m, p) = table[(n >> (8 * byte)) as usize & 255];
            s = s.wrapping_mul(m).wrapping_add(p);
        }
        s
    }

    /// Steps once and gives that draw as `rng.random().astype(float32) * 2 - 1` does.
    fn draw(&self, s: &mut u128) -> f32 {
        *s = s.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
        let out = ((*s >> 64) as u64 ^ *s as u64).rotate_right((*s >> 122) as u32);
        ((out >> 11) as f64 * (1.0 / 9007199254740992.0)) as f32 * 2.0 - 1.0
    }
}

/// One octave: adds `amp` times smooth noise at the `n` points `pts` (x, y, z each) to `out`. The random
/// grid is that of `rng.random((size, size, size))`, but only the values a point needs are ever made.
/// `pcg`: the generator's state (low, high) and increment (low, high).
#[no_mangle]
pub unsafe extern "C" fn ball_noise(pts: *const f32, out: *mut f32, n: usize, cells: f64, amp: f64, pcg: *const u64) -> i32 {
    let (pts, out, pcg) = (read(pts, 3 * n), write(out, n), read(pcg, 4));
    let word = |a: usize| pcg[a] as u128 | (pcg[a + 1] as u128) << 64;
    let stream = Stream::new(word(0), word(2));
    let size = (2.0 * cells).ceil() as u64 + 3;
    assert!(size * size * size <= u32::MAX as u64);
    let size = size as u32;
    let (scale, amp) = (cells as f32, amp as f32);
    // Neighbouring points mostly share a cell of the grid: its eight corners are kept.
    let (mut last, mut corner) = (u32::MAX, [0f32; 8]);
    for (p, total) in pts.chunks_exact(3).zip(out.iter_mut()) {
        let (mut i, mut f) = ([0u32; 3], [0f32; 3]);
        for a in 0..3 {
            let at = (p[a] + 1.0) * scale + 0.5;
            i[a] = at as u32;
            let t = at as f64 - i[a] as f64;
            f[a] = (t * t * (3.0 - 2.0 * t)) as f32;
        }
        let first = (i[0] * size + i[1]) * size + i[2];
        if first != last {
            last = first;
            for (q, pair) in corner.chunks_exact_mut(2).enumerate() {
                let index = first + (q as u32 >> 1) * size * size + (q as u32 & 1) * size;
                let mut s = stream.at(index);
                pair[0] = stream.draw(&mut s);
                pair[1] = stream.draw(&mut s);
            }
        }
        let mut sum = *total;
        for (q, pair) in corner.chunks_exact(2).enumerate() {
            let line = (pair[1] - pair[0]) * f[2] + pair[0];
            let side = (if q >> 1 == 1 { f[0] } else { 1.0 - f[0] }) * (if q & 1 == 1 { f[1] } else { 1.0 - f[1] });
            sum += side * amp * line;
        }
        *total = sum;
    }
    0
}

/// `field = max(field, top - angle(at, c) / r)`, the blobs that continents are made of. Points whose value
/// would be below -1.2 are skipped: the field is cut off there afterwards.
#[no_mangle]
pub unsafe extern "C" fn blob(at: *const f32, field: *mut f32, n: usize, c: *const f32, r: f64, top: f64) -> i32 {
    let (at, field, c) = (read(at, 3 * n), write(field, n), read(c, 3));
    let reach = (top + 1.2) * r; // radians
    let near = if reach < std::f64::consts::PI { reach.cos() as f32 - 1e-3 } else { -2.0 };
    let (r, top) = (r as f32, top as f32);
    for (p, v) in at.chunks_exact(3).zip(field.iter_mut()) {
        let dot = p[0] * c[0] + p[1] * c[1] + p[2] * c[2];
        if dot > near {
            *v = v.max(top - dot.clamp(-1.0, 1.0).acos() / r);
        }
    }
    0
}

// -- climate (geomaker.World.simulate) -----------------------------------------

/// Sweeps of moisture along the winds until it settles. `cells` and `w` hold `k` upwind cells and weights
/// for every cell, one whole grid after another.
#[no_mangle]
pub unsafe extern "C" fn moist(cells: *const i32, w: *const f32, outside: *const f32, loss: *const f32, gain: *const f32,
                               land: *const u8, m: *mut f32, n: usize, k: usize) -> i32 {
    let (cells, w) = (read(cells, k * n), read(w, k * n));
    let (outside, loss, gain) = (read(outside, n), read(loss, n), read(gain, n));
    let (land, m) = (read(land, n), write(m, n));
    let mut next = vec![0f32; n];
    for it in 0..420 {
        for (q, (c, w)) in cells.chunks_exact(n).zip(w.chunks_exact(n)).enumerate() {
            for i in 0..n {
                let v = m[c[i] as usize] * w[i];
                next[i] = if q == 0 { v } else { next[i] + v };
            }
        }
        let mut change = 0f32;
        for i in 0..n {
            let v = next[i] + outside[i];
            let v = if land[i] != 0 { 0.05 + 0.95 * v * loss[i] } else { v + (1.0 - v) * gain[i] };
            change = change.max((v - m[i]).abs());
            next[i] = v;
        }
        m.copy_from_slice(&next);
        if it % 8 == 7 && change < 0.002 {
            break;
        }
    }
    0
}

/// How high the air is lifted before a range (`front`) and after it (`back`, `behind`), swept `steps` cells.
#[no_mangle]
pub unsafe extern "C" fn lee(down: *const i32, down_w: *const f32, up: *const i32, up_w: *const f32, fade_f: *const f32,
                             fade_b: *const f32, crest: *const f32, front: *mut f32, back: *mut f32, behind: *mut f32,
                             n: usize, steps: usize) -> i32 {
    let (down, down_w, up, up_w) = (read(down, 2 * n), read(down_w, 2 * n), read(up, 2 * n), read(up_w, 2 * n));
    let (fade_f, fade_b, crest) = (read(fade_f, n), read(fade_b, n), read(crest, n));
    let (front, back, behind) = (write(front, n), write(back, n), write(behind, n));
    front.copy_from_slice(crest);
    back.copy_from_slice(crest);
    behind.fill(0.0);
    let take = |a: &[f32], c: &[i32], w: &[f32], i: usize| a[c[i] as usize] * w[i] + a[c[n + i] as usize] * w[n + i];
    let mut old = vec![0f32; n];
    for _ in 0..steps {
        old.copy_from_slice(front);
        for i in 0..n {
            front[i] = crest[i].max(fade_f[i] * take(&old, down, down_w, i));
        }
        for i in 0..n {
            behind[i] = fade_b[i] * take(back, up, up_w, i);
        }
        for i in 0..n {
            back[i] = crest[i].max(behind[i]);
        }
    }
    0
}

// -- grids (drift._smooth, drift._grow, geomaker.label) ------------------------

/// A soft average with the neighbours, `times` times, wrapping east-west and over the poles.
#[no_mangle]
pub unsafe extern "C" fn smooth(a: *mut f32, h: usize, w: usize, times: usize) -> i32 {
    let a = write(a, h * w);
    let half = w / 2;
    let (mut row, mut over) = (vec![0f32; w], vec![0f32; (h + 2) * w]);
    for _ in 0..times {
        for line in a.chunks_exact_mut(w) {
            row.copy_from_slice(line);
            // The inside of the row, then its two ends, which wrap round.
            for (v, three) in line[1..].iter_mut().zip(row.windows(3)) {
                *v = (three[1] * 2.0 + three[0] + three[2]) * 0.25;
            }
            for x in [0, w - 1] {
                line[x] = (row[x] * 2.0 + row[(x + w - 1) % w] + row[(x + 1) % w]) * 0.25;
            }
        }
        over[w..(h + 1) * w].copy_from_slice(a);
        for x in 0..w {
            over[x] = a[(x + w - half) % w];
            over[(h + 1) * w + x] = a[(h - 1) * w + (x + w - half) % w];
        }
        for (((v, &north), &here), &south) in a.iter_mut().zip(&over).zip(&over[w..]).zip(&over[2 * w..]) {
            *v = (here * 2.0 + north + south) * 0.25;
        }
    }
    0
}

/// Spreads a mask by `times` cells in all 8 directions, wrapping east-west.
#[no_mangle]
pub unsafe extern "C" fn grow(mask: *mut u8, h: usize, w: usize, times: usize) -> i32 {
    let mask = write(mask, h * w);
    let mut tall = vec![0u8; h * w];
    for _ in 0..times {
        tall.copy_from_slice(mask);
        for (t, &m) in tall[w..].iter_mut().zip(mask.iter()) {
            *t |= m;
        }
        for (t, &m) in tall.iter_mut().zip(mask[w..].iter()) {
            *t |= m;
        }
        for (line, t) in mask.chunks_exact_mut(w).zip(tall.chunks_exact(w)) {
            for (v, three) in line[1..].iter_mut().zip(t.windows(3)) {
                *v = three[0] | three[1] | three[2];
            }
            for x in [0, w - 1] {
                line[x] = t[x] | t[(x + w - 1) % w] | t[(x + 1) % w];
            }
        }
    }
    0
}

/// Numbers the 8-connected parts of a mask from 1, in reading order, into `lab`. Returns how many.
#[no_mangle]
pub unsafe extern "C" fn label(mask: *const u8, lab: *mut i32, h: usize, w: usize, wrap: i32) -> i32 {
    let (mask, lab) = (read(mask, h * w), write(lab, h * w));
    lab.fill(0);
    let (mut count, mut todo) = (0, Vec::new());
    for start in 0..h * w {
        if mask[start] == 0 || lab[start] != 0 {
            continue;
        }
        count += 1;
        lab[start] = count;
        todo.push(start);
        while let Some(i) = todo.pop() {
            let (y, x) = (i / w, i % w);
            for ny in y.saturating_sub(1)..(y + 2).min(h) {
                for dx in -1..=1 {
                    let nx = x as isize + dx;
                    if wrap == 0 && (nx < 0 || nx >= w as isize) {
                        continue;
                    }
                    let j = ny * w + nx.rem_euclid(w as isize) as usize;
                    if mask[j] != 0 && lab[j] == 0 {
                        lab[j] = count;
                        todo.push(j);
                    }
                }
            }
        }
    }
    count
}

// -- rivers (rivers.flood) -----------------------------------------------------

#[derive(PartialEq)]
struct Spot(f64, i32);
impl Eq for Spot {}
impl PartialOrd for Spot {
    fn partial_cmp(&self, o: &Spot) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Spot {
    fn cmp(&self, o: &Spot) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

/// Raises `level` so that water from every cell reaches one of the `seeds`: lowest cell first, each
/// neighbour (`near`, 8 a cell, -1 for none) at least `rise` above the one it drains to.
#[no_mangle]
pub unsafe extern "C" fn flood(level: *mut f64, done: *mut u8, seeds: *const i32, near: *const i32, rise: *const f64,
                               n: usize, count: usize) -> i32 {
    let (level, done, seeds) = (write(level, n), write(done, n), read(seeds, count));
    let (near, rise) = (read(near, 8 * n), read(rise, n));
    let mut heap: BinaryHeap<Reverse<Spot>> = seeds.iter().map(|&i| Reverse(Spot(level[i as usize], i))).collect();
    for &i in seeds {
        done[i as usize] = 1;
    }
    while let Some(Reverse(Spot(z, i))) = heap.pop() {
        for &j in &near[8 * i as usize..8 * i as usize + 8] {
            if j >= 0 && done[j as usize] == 0 {
                let u = j as usize;
                done[u] = 1;
                if level[u] < z + rise[u] {
                    level[u] = z + rise[u];
                }
                heap.push(Reverse(Spot(level[u], j)));
            }
        }
    }
    0
}
