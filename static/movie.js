/* GeoMovie: draws the history of a world at any moment, between the key moments the program worked out.
 *
 * Every frame is drawn anew. Pass 1 puts the whole globe (1440 x 720) together: each plate is turned about its pole
 * to where it is now, and the ground of the key moments around the time is blended. Pass 2 draws it at the screen's
 * own pixel size and adds the fine detail of coasts and mountains, which is fixed to the crust and travels with it,
 * then relief, snow, sea ice and depth like the satellite picture.
 * The key moments come from /api/timeline/frames (geomaker.py).
 */
(function (global) {
  "use strict";
  const GW = 180, GH = 90, TW = 1440, TH = 720, PLATES = 32, LIFE = 24, FAR = 8, NOISE = 64, TRAVEL = 90, RAD = Math.PI / 180;
  // Gyr either side of today shown where the plates really are; the drawn drift slows over the next FADE.
  const NEAR = .6, FADE = .4, NEAR_SHARE = .7, BINS = 4000;
  const PEAK = 24, WIDTH = .04;   // the movie dwells 1 + PEAK times longer on today than far from it, over WIDTH Gyr

  // ---- reading what the program sent ----
  async function unzip(text) {
    const zipped = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    return new Uint8Array(await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
  }
  async function readHead(j) {
    const today = await unzip(j.today);
    return Object.assign({}, j, { today: new Float32Array(new Int16Array(today.buffer)) });
  }
  // One key moment: height (int16), then plate, climate class, warmest month, mean and sea temperature, rain.
  async function readKey(j) {
    const all = await unzip(j.grid), n = GW * GH, part = (i, T) => new (T || Uint8Array)(all.buffer, n * (2 + i), n);
    return { e: new Int16Array(all.buffer, 0, n), ids: part(0), k: part(1), warm: part(2, Int8Array), mean: part(3, Int8Array),
             sea: part(4, Int8Array), rain: part(5), ranges: j.ranges, sdf: new Map() };
  }

  // ---- between key moments ----
  // The key moment at or before t, and how far t is towards the next one.
  function bracket(times, t) {
    let i = 0;
    while (i < times.length - 2 && times[i + 1] <= t) i++;
    const span = times[i + 1] - times[i];
    return [i, span > 0 ? Math.min(1, Math.max(0, (t - times[i]) / span)) : 0];
  }
  // A curve over the whole history (sea level, temperature) at t; null where there is none.
  function curve(a, end, t) {
    const x = Math.max(0, Math.min(a.length - 1.001, t / end * (a.length - 1))), i = Math.floor(x), f = x - i;
    return a[i] === null || a[i + 1] === null ? a[Math.round(x)] : a[i] * (1 - f) + a[i + 1] * f;
  }
  const smooth = (a, b, v) => { const f = Math.min(1, Math.max(0, (v - a) / (b - a))); return f * f * (3 - 2 * f); };
  // How much of the ground is melted: head.molten is [starts to melt, all melt] in C (geomaker.py ROCK_MELTS).
  const melted = (head, heat) => smooth(head.molten[0], head.molten[1], heat);
  // How brightly rock glows (0 to 1): nothing below the Draper point, 525 C (Wikipedia "Draper point"), full once it is all melt.
  const glow = (head, heat) => Math.min(1, Math.max(0, (heat - 525) / (head.molten[1] - 525)));

  // ---- where the plates are ----
  // Turns are quaternions [w, x, y, z]; a step is a turn as axis times degrees, which can pass 180.
  const still = [1, 0, 0, 0];
  const quat = ([x, y, z]) => {
    const d = Math.hypot(x, y, z), h = d * RAD / 2;
    return d < 1e-9 ? still : [Math.cos(h), Math.sin(h) * x / d, Math.sin(h) * y / d, Math.sin(h) * z / d];
  };
  const mul = (a, b) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                         a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
  const back = (q) => [q[0], -q[1], -q[2], -q[3]];
  // The step that takes turn a to turn b, the short way round.
  function between(a, b) {
    let d = mul(b, back(a));
    if (d[0] < 0) d = d.map((v) => -v);
    const n = Math.hypot(d[1], d[2], d[3]), deg = 2 * Math.atan2(n, d[0]) / RAD;
    return n < 1e-9 ? [0, 0, 0] : [d[1] / n * deg, d[2] / n * deg, d[3] / n * deg];
  }
  const matrix = ([w, x, y, z]) => [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  const about = (pole, deg) => {
    const a = pole[0] * RAD, o = pole[1] * RAD;
    return [Math.cos(a) * Math.cos(o) * deg, Math.cos(a) * Math.sin(o) * deg, Math.sin(a) * deg];
  };

  // For every key moment and plate: the turn its ground was kept with, the real turn, and the drawn one.
  // head.turns gives the real turns and head.kept those of the ground stored for each key moment; without them each plate turns about its one pole by head.motion.
  // Over billions of years a plate goes round the planet many times: shown as it happened, the movie would be a
  // whirl. Far from today the drift is drawn slower (near today it is exact), so that the busiest plate crosses at
  // most TRAVEL degrees out there; the drawn places stay continuous, only their speed changes.
  const paths = new WeakMap();
  function path(head) {
    let out = paths.get(head);
    if (out) return out;
    const times = head.times, n = times.length, ids = head.ids, turns = head.turns;
    const real = times.map((_, i) => ids.map((_, p) => turns ? turns[i][p] : quat(about(head.poles[p], head.motion[i][p]))));
    const crust = turns ? (head.kept || real) : times.map((_, i) => ids.map((_, p) => quat(about(head.poles[p], head.grid[i][p]))));
    const steps = times.slice(1).map((_, i) => ids.map((_, p) =>
      turns ? between(real[i][p], real[i + 1][p]) : about(head.poles[p], head.motion[i + 1][p] - head.motion[i][p])));
    const far = steps.map((_, i) => head.now === undefined ? 1 : smooth(NEAR, NEAR + FADE, Math.abs((times[i] + times[i + 1]) / 2 - head.now)));
    let most = 0;
    ids.forEach((_, p) => { most = Math.max(most, steps.reduce((s, row, i) => s + far[i] * Math.hypot(...row[p]), 0)); });
    const slow = most > TRAVEL ? TRAVEL / most : 1, factor = far.map((w) => 1 - w * (1 - slow));
    const drawn = steps.map((row, i) => row.map((v) => v.map((x) => x * factor[i])));
    const today = head.now === undefined ? n - 1 : times.reduce((best, t, i) => Math.abs(t - head.now) < Math.abs(times[best] - head.now) ? i : best, 0);
    const shown = new Array(n);
    shown[today] = ids.map(() => still);
    for (let i = today - 1; i >= 0; i--) shown[i] = ids.map((_, p) => mul(back(quat(drawn[i][p])), shown[i + 1][p]));
    for (let i = today + 1; i < n; i++) shown[i] = ids.map((_, p) => mul(quat(drawn[i - 1][p]), shown[i - 1][p]));
    out = { real, crust, steps, drawn, shown };
    paths.set(head, out);
    return out;
  }
  // Where each plate is at t: drawn (settle 0), real (settle 1), or on the way between.
  function placed(head, t, settle) {
    const P = path(head), [i, f] = bracket(head.times, t);
    return head.ids.map((_, p) => {
      const at = mul(quat(P.drawn[i][p].map((x) => x * f)), P.shown[i][p]);
      if (!settle) return at;
      const real = mul(quat(P.steps[i][p].map((x) => x * f)), P.real[i][p]);
      return mul(quat(between(at, real).map((x) => x * settle)), at);
    });
  }

  // ---- pacing ----
  // How many times more coast today's map has for its land than Earth's (1 to 2.5): small islands look different
  // after a journey that a continent would hardly show, so the movie takes them more slowly.
  function ragged(head) {
    const h = head.today;
    if (!h) return 1;
    let land = 0, coast = 0;
    for (let y = 0; y < 360; y++) {
      const wide = Math.cos((90 - (y + .5) / 2) * RAD);
      for (let x = 0; x < 720; x++) {
        const i = y * 720 + x, on = h[i] > 0;
        if (on) land += wide;
        if (on !== h[y * 720 + (x + 719) % 720] > 0 || (y && on !== h[i - 720] > 0)) coast += wide;
      }
    }
    return Math.max(1, Math.min(2.5, coast / Math.max(land, 1) / .075));
  }
  // How far through the movie each of BINS equal steps of the history is (0 to 1). NEAR_SHARE of the movie goes to
  // the stretch around today, most of all to today itself, where the map is your own. The dwell fades out smoothly
  // (full to NEAR Gyr from today, gone by NEAR + 2 FADE), so the movie never changes speed with a jerk. The rest of
  // the time goes where the picture changes (plates, cooling, seas, life, craters), and a little to time itself.
  const paces = new WeakMap();
  function pace(head) {
    let u = paces.get(head);
    if (u) return u;
    const end = head.times[head.times.length - 1], change = new Float64Array(BINS), dwell = new Float64Array(BINS);
    const looks = (t) => {
      const heat = curve(head.temp, end, t), level = curve(head.level, end, t);
      return { heat: 3 * melted(head, heat) + 2 * glow(head, heat) + Math.max(-60, Math.min(60, heat)) / 12, level,
               life: head.tLand !== null && t >= head.tLand && t < head.tEnd, turned: placed(head, t, 0) };
    };
    let was = looks(0);
    for (let j = 0; j < BINS; j++) {
      const is = looks((j + 1) * end / BINS);
      let c = Math.abs(is.heat - was.heat) + (is.life === was.life ? 0 : 1);
      c += is.level === null || was.level === null ? (is.level === was.level ? 0 : 1.5) : Math.abs(is.level - was.level) / 400;
      if (is.turned.length) c += is.turned.reduce((s, q, p) => s + Math.hypot(...between(was.turned[p], q)), 0) / is.turned.length / 15;
      change[j] = c;
      was = is;
    }
    // From one key moment to the next the climate, craters, lava fields and ranges change: time to see it, however
    // little of the history lies between them.
    for (let i = 1; i < head.times.length; i++) {
      const a = Math.min(BINS - 1, Math.floor(head.times[i - 1] / end * BINS));
      const b = Math.max(a + 1, Math.min(BINS, Math.ceil(head.times[i] / end * BINS)));
      for (let j = a; j < b; j++) change[j] += .25 / (b - a);
    }
    // A world without moving plates has no journey to follow.
    if (head.now !== undefined && path(head).steps.some((row) => row.some((v) => Math.hypot(...v) > 1e-3))) {
      const coast = ragged(head), peak = PEAK * coast ** 1.5, width = WIDTH / coast;
      for (let j = 0; j < BINS; j++) {
        const away = Math.abs((j + .5) * end / BINS - head.now);
        dwell[j] = 1 - smooth(NEAR, NEAR + 2 * FADE, away) + peak * Math.exp(-away / width);
      }
    }
    const all = change.reduce((a, b) => a + b, 0), held = dwell.reduce((a, b) => a + b, 0), share = held ? NEAR_SHARE : 0;
    u = new Float64Array(BINS + 1);
    for (let j = 0; j < BINS; j++)
      u[j + 1] = u[j] + (1 - share) * (.3 / BINS + .7 * (all ? change[j] / all : 1 / BINS)) + (held ? share * dwell[j] / held : 0);
    u[BINS] = 1;
    paces.set(head, u);
    return u;
  }
  function progress(head, t) {
    const u = pace(head), x = Math.max(0, Math.min(1, t / head.times[head.times.length - 1])) * (u.length - 1);
    const i = Math.min(u.length - 2, Math.floor(x));
    return u[i] + (u[i + 1] - u[i]) * (x - i);
  }
  // The time dtSeconds of play after t, when the whole history takes totalSeconds; never past the end.
  function advance(head, t, dtSeconds, totalSeconds) {
    const u = pace(head), end = head.times[head.times.length - 1], want = progress(head, t) + dtSeconds / totalSeconds;
    if (want >= 1) return end;
    let lo = 0, hi = u.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (u[mid] <= want) lo = mid; else hi = mid; }
    return Math.min(end, (lo + (want - u[lo]) / (u[hi] - u[lo])) / (u.length - 1) * end);
  }
  // Seas and life do not switch on between two frames: how much of each there is at t (0 to 1), and the sea level.
  function state(head, t) {
    const end = head.times[head.times.length - 1], at = progress(head, t), span = .025;
    let wet = 0, sum = 0, levels = 0;
    for (let i = -6; i <= 6; i++) {
      const level = curve(head.level, end, invert(head, at + i / 6 * span));
      if (level !== null) { wet++; sum += level; levels++; }
    }
    wet /= 13;
    const own = curve(head.level, end, t), level = own !== null ? own : levels ? sum / levels : null;
    const near = (when) => when === null ? 0 : smooth(-span, span, at - progress(head, when));
    return { wet, level, life: head.tLand === null ? 0 : near(head.tLand) * (1 - near(head.tEnd)) };
  }
  const invert = (head, u) => advance(head, 0, Math.max(0, u), 1);
  // The turn about a pole as a 3 x 3 matrix in rows (the same turn as fossils.turned).
  function turn(lat, lon, deg) {
    const a = lat * RAD, o = lon * RAD, t = deg * RAD, x = Math.cos(a) * Math.cos(o), y = Math.cos(a) * Math.sin(o), z = Math.sin(a);
    const c = Math.cos(t), s = Math.sin(t), d = 1 - c;
    return [c + x * x * d, x * y * d - z * s, x * z * d + y * s,
            y * x * d + z * s, c + y * y * d, y * z * d - x * s,
            z * x * d - y * s, z * y * d + x * s, c + z * z * d];
  }
  // Signed distance (in cells) to the edge of a range, negative inside; wraps east-west.
  function distances(cells) {
    const inside = new Uint8Array(GW * GH);
    for (const c of cells) inside[c] = 1;
    const reach = (want) => {
      const d = new Float32Array(GW * GH);
      for (let i = 0; i < d.length; i++) d[i] = inside[i] === want ? 0 : FAR + 1;
      for (let pass = 0; pass < 4; pass++) {
        const down = pass % 2 === 0;
        for (let q = 0; q < GH; q++) {
          const y = down ? q : GH - 1 - q, up = y - (down ? 1 : -1);
          for (let p = 0; p < GW; p++) {
            const x = down ? p : GW - 1 - p, i = y * GW + x, back = (x + (down ? GW - 1 : 1)) % GW;
            let v = Math.min(d[i], d[y * GW + back] + 1);
            if (up >= 0 && up < GH)
              v = Math.min(v, d[up * GW + x] + 1, d[up * GW + back] + 1.414, d[up * GW + (x + (down ? 1 : GW - 1)) % GW] + 1.414);
            d[i] = v;
          }
        }
      }
      return d;
    };
    const out = reach(1), deep = reach(0);
    for (let i = 0; i < out.length; i++) out[i] = inside[i] ? .5 - deep[i] : out[i] - .5;
    return out;
  }
  function rangeOf(key, id) {
    if (!(id in key.ranges)) return null;
    if (!key.sdf.has(id)) {
      const bytes = atob(key.ranges[id]), cells = [];
      for (let i = 0; i < GW * GH; i++) if (bytes.charCodeAt(i >> 3) & (128 >> (i & 7))) cells.push(i);
      key.sdf.set(id, distances(cells));
    }
    return key.sdf.get(id);
  }

  // ---- colours of one key moment, for one view ----
  function ramp(v, stops) {
    let i = 1;
    while (i < stops.length - 1 && v > stops[i][0]) i++;
    const [a, ca] = stops[i - 1], [b, cb] = stops[i], f = Math.min(1, Math.max(0, (v - a) / (b - a)));
    return [ca[0] + (cb[0] - ca[0]) * f, ca[1] + (cb[1] - ca[1]) * f, ca[2] + (cb[2] - ca[2]) * f];
  }
  function colours(head, key, mode) {
    const out = new Uint8Array(GW * GH * 4);
    for (let i = 0; i < GW * GH; i++) {
      const k = key.k[i], rain = key.rain[i] * 20;
      const c = mode === "biomes" ? head.biomes[k] : mode === "own" ? head.own[k] : mode === "climate" ? head.climate[k].map((v) => v * .82 + 40)
        : mode === "rain" ? ramp(rain, head.ramps.rain) : mode === "temp" ? ramp(key.mean[i], head.ramps.temp) : head.space[k];
      out.set([c[0], c[1], c[2], Math.min(255, rain / 8)], i * 4);
    }
    return out;
  }

  // ---- today's continents ----
  // One soft colour each, the largest first; geomaker.py LANDMASS_COLOURS names them in the same order.
  const SHADES = [[255, 170, 90], [250, 225, 100], [245, 140, 190], [150, 230, 140], [190, 160, 255], [110, 215, 250], [250, 130, 120], [130, 235, 210]];
  // A picture of today's map (720 x 360, colour times alpha): each landmass faintly filled, its coast clearly.
  function landmasses(today) {
    const W = 720, H = 360, seen = new Uint8Array(W * H), found = [], out = new Uint8Array(W * H * 4);
    if (!today) return out;
    for (let start = 0; start < W * H; start++) {
      if (seen[start] || !(today[start] > 0)) continue;
      const cells = [start];
      let area = 0;
      seen[start] = 1;
      for (let n = 0; n < cells.length; n++) {
        const y = Math.floor(cells[n] / W), x = cells[n] % W;
        area += Math.cos((90 - (y + .5) / 2) * RAD);
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const v = y + dy, i = v * W + (x + dx + W) % W;
          if (v >= 0 && v < H && !seen[i] && today[i] > 0) { seen[i] = 1; cells.push(i); }
        }
      }
      found.push({ cells, area, start });
    }
    found.sort((a, b) => b.area - a.area || a.start - b.start).forEach((mass, rank) => {
      const shade = SHADES[rank % SHADES.length];
      for (const i of mass.cells) {
        const y = Math.floor(i / W), x = i % W;
        const coast = [y * W + (x + 1) % W, y * W + (x + W - 1) % W, i - W, i + W].some((j) => j >= 0 && j < W * H && !(today[j] > 0));
        const a = coast ? .95 : .2;
        out.set([shade[0] * a, shade[1] * a, shade[2] * a, 255 * a], i * 4);
      }
    });
    return out;
  }

  // ---- the shaders ----
  const QUAD = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.0-1.0,0.0,1.0);}`;

  // Value noise read from a small 3-D picture of random numbers, smooth between them.
  const NOISE3 = `
precision highp sampler3D;
uniform sampler3D uNoise;
vec4 noise(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.0-2.0*f);return texture(uNoise,(i+f+0.5)/${NOISE}.0);}
const mat3 TWIST=mat3(0.00,0.80,0.60,-0.80,0.36,-0.48,-0.60,-0.48,0.64);`;

  // The globe at time t. Row 0 of every picture is north.
  const BUILD = `#version 300 es
precision highp float;
uniform sampler2D uGrid0,uGrid1,uCol0,uCol1,uIds0,uIds1,uFine,uLife0,uLife1;
uniform mat3 uR0[${PLATES}],uR1[${PLATES}],uHome[${PLATES}];   // from today's crust to each key moment, and from now to today's crust
uniform float uId[${PLATES}],uF,uLevel,uFine0,uFine1;
uniform int uN,uS;
uniform vec4 uTint[${LIFE}];
uniform int uKind[${LIFE}];       // 1: lives in the sea
layout(location=0) out vec4 o0;layout(location=1) out vec4 o1;layout(location=2) out vec4 o2;layout(location=3) out vec4 o3;layout(location=4) out vec4 o4;
const float PI=3.14159265358979;
${NOISE3}
vec2 at(vec3 v){return vec2(atan(v.y,v.x)/(2.0*PI)+0.5,0.5-asin(clamp(v.z,-1.0,1.0))/PI);}
// Smooth between four cells each way, so that a coarse grid shows no squares or diamonds.
vec4 cubic(sampler2D t,vec2 uv){
  vec2 size=vec2(textureSize(t,0)),x=uv*size-0.5,i=floor(x),f=x-i,f2=f*f,f3=f2*f;
  vec2 w0=(1.0-3.0*f+3.0*f2-f3)/6.0,w1=(4.0-6.0*f2+3.0*f3)/6.0,w3=f3/6.0,w2=1.0-w0-w1-w3;
  vec2 a=w0+w1,b=w2+w3,p=(i-0.5+w1/a)/size,q=(i+1.5+w3/b)/size;
  return (texture(t,p)*a.x+texture(t,vec2(q.x,p.y))*b.x)*a.y+(texture(t,vec2(p.x,q.y))*a.x+texture(t,q)*b.x)*b.y;
}
// How much of the plate is at uv: 1 inside it, 0 outside, in between along its edge.
float owns(sampler2D ids,vec2 uv,float id){
  vec2 x=uv*vec2(${GW}.0,${GH}.0)-0.5,f=fract(x);ivec2 i=ivec2(floor(x));
  float m=0.0;
  for(int k=0;k<4;k++){
    ivec2 d=ivec2(k&1,k>>1),c=i+d;c=ivec2((c.x+${GW})%${GW},clamp(c.y,0,${GH - 1}));
    if(abs(texelFetch(ids,c,0).r*255.0-id)<0.5)m+=(d.x==1?f.x:1.0-f.x)*(d.y==1?f.y:1.0-f.y);
  }
  return m;
}
struct Ground{float e,g;vec3 home;vec2 q;float c;};     // height, height of the climate grid, crust, how much a plate covers
// The ground of a key moment at p now. Where plates overlap the higher one is on top; where none is, sea has opened.
Ground key(vec3 p,vec2 uv,mat3 R[${PLATES}],sampler2D grid,sampler2D ids,float fine){
  float all=0.0,cover=0.0;Ground o=Ground(0.0,0.0,vec3(0.0),uv,1.0);float top=0.0;
  for(int i=0;i<uN;i++){
    vec3 h=uHome[i]*p;
    // Ragged, natural edges, the same at every key moment because they are fixed to the crust.
    vec3 bend=(noise(h*26.0).rgb-0.5)*0.040+(noise(TWIST*h*67.0).rgb-0.5)*0.016;
    vec2 there=at(R[i]*(h+bend*(1.0-fine)));
    float m=owns(ids,there,uId[i]);
    if(m<=0.0)continue;
    float e=fine>0.5?texture(uFine,there).r:cubic(grid,there).r;
    float w=m*exp(clamp(e,-9000.0,9000.0)/350.0);
    all+=w;cover+=m;
    o.e+=w*e;o.g+=w*cubic(grid,there).r;o.home+=w*h;
    if(w>top){top=w;o.q=there;}
  }
  float deep=min(fine>0.5?texture(uFine,uv).r:cubic(grid,uv).r,-2600.0);
  float c=smoothstep(0.0,0.9,cover);
  if(uN>0)o.c=c;
  if(all>0.0){o.e/=all;o.g/=all;o.home/=all;}
  if(c<1.0){
    o.e=mix(deep,o.e,c);o.g=mix(cubic(grid,uv).r,o.g,c);o.home=mix(p,o.home,c);
  }
  return o;
}
void main(){
  vec2 uv=gl_FragCoord.xy/vec2(${TW}.0,${TH}.0);
  float lon=(uv.x-0.5)*2.0*PI,lat=(0.5-uv.y)*PI;
  vec3 p=vec3(cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat));
  Ground a=key(p,uv,uR0,uGrid0,uIds0,uFine0),b=key(p,uv,uR1,uGrid1,uIds1,uFine1);
  float h=mix(a.e,b.e,uF);
  // Climate belongs to the latitude, not to the crust: it is read where the pixel is now.
  vec4 g=mix(cubic(uGrid0,uv),cubic(uGrid1,uv),uF),c=mix(cubic(uCol0,uv),cubic(uCol1,uv),uF);
  o0=vec4(h,g.g+0.006*max(mix(a.g,b.g,uF)-uLevel,0.0),g.b,g.a);       // the warmest month as it would be at sea level
  o1=c;
  // A half length marks ground no plate brought here: today's coasts are not drawn on it.
  o2=vec4(normalize(mix(a.home,b.home,uF))*(mix(a.c,b.c,uF)>0.5?1.0:0.5),mix(1.0-uFine0,1.0-uFine1,uF));
  vec4 sheet[2];sheet[0]=vec4(0.0);sheet[1]=vec4(0.0);
  float turn=smoothstep(0.35,0.65,uF);
  for(int s=0;s<uS;s++){
    float tall=float(${LIFE * GH}),row=float(s*${GH});
    vec2 u=vec2(a.q.x,(row+clamp(a.q.y*${GH}.0,0.5,${GH}.0-0.5))/tall),v=vec2(b.q.x,(row+clamp(b.q.y*${GH}.0,0.5,${GH}.0-0.5))/tall);
    // Each key moment's range as it is; one fades into the other halfway between.
    float c0=smoothstep(1.2,0.4,texture(uLife0,u).r*255.0/16.0-8.0),c1=smoothstep(1.2,0.4,texture(uLife1,v).r*255.0/16.0-8.0);
    float a1=uTint[s].a*mix(c0,c1,turn);
    int w=uKind[s];
    sheet[w]=vec4(uTint[s].rgb*a1,a1)+sheet[w]*(1.0-a1);
  }
  o3=sheet[0];o4=sheet[1];
}`;

  const SHOW = `#version 300 es
precision highp float;
uniform sampler2D uA,uB,uHomes,uLand,uSea,uOut;
uniform float uOutline,uSeaBare;
uniform vec4 uView;            // left, top of the map in screen pixels, and its width and height there
uniform vec2 uScreen;
uniform float uLevel,uWet,uWater,uWrap,uHeight,uMolten,uBare,uFrost,uRain,uOctaves,uHot;
uniform int uMode;             // view: 0 satellite, 1 terrain, 2 biomes, 3 climate, 4 others
uniform vec3 uRock,uGreen,uDeep;
uniform float uGround[32];     // the terrain ramp: height, red, green, blue
out vec4 o;
const float PI=3.14159265358979;
${NOISE3}
float lift(float v,float a,float b){return clamp((v-a)/(b-a),0.0,1.0);}
float pixel;                   // one screen pixel, in radians
// The height with its fine detail: more on mountains and near the shore, none finer than the screen can show.
float height(vec2 uv){
  float base=texture(uA,uv).r;
  vec4 h=texture(uHomes,uv);
  if(h.a<0.01)return base;
  vec3 x=normalize(h.xyz);
  float above=base-mix(uWater,uLevel,uWet),sum=0.0,ridge=0.0,k=31.0,amp=1.0;
  for(int i=0;i<5;i++){
    float keep=clamp(1.0/(k*pixel*1.6)-0.6,0.0,1.0);
    if(keep<=0.0||float(i)>=uOctaves)break;
    float n=noise(x*k+float(i)*7.3).r*2.0-1.0;
    sum+=n*amp*keep;ridge+=(0.55-abs(n))*amp*keep;
    x=TWIST*x;k*=2.13;amp*=0.55;
  }
  float high=smoothstep(500.0,3200.0,above),shore=smoothstep(-2500.0,0.0,above);
  // Calmer while the seas are filling or draining, or flat lowland breaks into a rash of puddles.
  return base+h.a*mix(0.3,1.0,uWet*uWet)*(sum*mix(220.0,560.0,shore)+ridge*high*1500.0);
}
vec3 ramp(float v){
  vec3 c=vec3(uGround[1],uGround[2],uGround[3]);
  for(int i=1;i<8;i++){float a=uGround[i*4-4],b=uGround[i*4];c=mix(c,vec3(uGround[i*4+1],uGround[i*4+2],uGround[i*4+3]),lift(v,a,b));}
  return c/255.0;
}
void main(){
  vec2 px=vec2(gl_FragCoord.x,uScreen.y-gl_FragCoord.y),uv=(px-uView.xy)/uView.zw;
  if(uv.y<0.0||uv.y>1.0||(uWrap<0.5&&(uv.x<0.0||uv.x>1.0))){o=vec4(0.0);return;}
  uv.x=fract(uv.x);
  pixel=2.0*PI/uView.z;
  if(uHeight>2.5&&uHeight<3.5){o=vec4(texture(uB,uv).rgb,1.0);return;}
  float H=height(uv),datum=mix(uWater,uLevel,uWet);
  // Seas fill from the deepest places first and drain to them last.
  float shoreline=uLevel-(1.0-uWet)*(1.0-uWet)*9000.0;
  float r=uWet>0.0?H-shoreline:1.0,edge=max(fwidth(r),1.0),land=clamp(r/edge+0.5,0.0,1.0);
  float e=r>0.0?clamp(H-datum,5.0,9000.0):5.0;
  if(uHeight>3.5){                  // only what is marked on the ground: species and today's coasts
    vec4 m=land>0.5?texture(uLand,uv):texture(uSea,uv),q=texture(uHomes,uv);
    if(uOutline>0.5&&length(q.xyz)>0.75){vec3 x=normalize(q.xyz);vec4 mine=texture(uOut,vec2(atan(x.y,x.x)/(2.0*PI)+0.5,0.5-asin(clamp(x.z,-1.0,1.0))/PI));m=m*(1.0-mine.a)+mine;}
    o=m;return;
  }
  if(uHeight>1.5){                  // the ground for diorama.js: the root of the height, so that low land keeps its detail,
    vec4 q=texture(uHomes,uv);      // and two slow noises that travel with the crust
    vec3 x=normalize(q.xyz);
    float up=r>0.0?max(e,30.0):0.0;
    if(uMolten>0.0){                // slabs of dark crust on the melt
      float la=(0.5-uv.y)*PI,lo=(uv.x-0.5)*2.0*PI;vec3 p=vec3(cos(la)*cos(lo),cos(la)*sin(lo),sin(la));
      float f=0.6*noise(p*4.0).r+0.4*noise(TWIST*p*11.0).g;
      up=mix(up,f<mix(0.62,0.4,uHot)?200.0+2600.0*noise(TWIST*p*7.0).b:0.0,smoothstep(0.2,0.8,uMolten));
    }
    o=vec4(sqrt(up/9000.0),(2.6*noise(x*5.6).r+0.5*noise(TWIST*x*26.0).g)/3.1,noise(x*5.1+11.0).b,1.0);return;
  }
  if(uHeight>0.5){o=vec4(vec3(r>0.0?max(e,35.0)/9000.0*(1.0-uMolten):0.0),1.0);return;}
  float du=max(1.0/1440.0,1.0/uView.z);
  float east=height(uv+vec2(du,0.0)),west=height(uv-vec2(du,0.0)),north=height(uv-vec2(0.0,du*2.0)),south=height(uv+vec2(0.0,du*2.0));
  float floorAt=datum,k=14.0/55600.0*0.5/(du*720.0);
  float nx=-(max(east,floorAt)-max(west,floorAt))*k,ny=-(max(south,floorAt)-max(north,floorAt))*k;
  float sh=clamp(0.25+(nx*-0.6+ny*-0.6+0.75)/sqrt(nx*nx+ny*ny+1.0),0.45,1.3);
  // Soft light on the sea floor: ridges and trenches show faintly through the water.
  float fx=-(east-west)*k*0.45,fy=-(south-north)*k*0.45,under=(fx*-0.6+fy*-0.6+0.75)/sqrt(fx*fx+fy*fy+1.0)-0.75;
  // How much land is near, and the depth over the same ring: the open sea changes slowly from place to place.
  float near=0.0,around=0.0;
  for(int i=0;i<8;i++){float t=float(i)*0.785398,d=i%2==0?3.0:7.0,z=texture(uA,uv+vec2(cos(t)*d/720.0,sin(t)*d/360.0)).r;near+=z>shoreline?0.125:0.0;around+=z*0.125;}
  float depth=max(shoreline-H,0.0),abyss=smoothstep(0.0,6000.0,shoreline-around),shelf=1.0-smoothstep(0.0,900.0,depth);
  vec4 a=texture(uA,uv),b=texture(uB,uv),h=texture(uHomes,uv);
  vec3 crust=normalize(h.xyz);
  float lon=(uv.x-0.5)*2.0*PI,lat=(0.5-uv.y)*PI;
  vec3 p=vec3(cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat));
  float patchy=noise(crust*19.0+31.0).g-0.5,grain=noise(crust*150.0).a-0.5,broad=noise(TWIST*crust*47.0).b-0.5;
  grain*=clamp(1.0/(150.0*pixel*1.6)-0.3,0.0,1.0);
  // Snow and ice edges wander with the weather, not with the crust.
  float ragged=(noise(p*23.0).r-0.5)+0.5*(noise(TWIST*p*61.0).g-0.5);
  float warm=a.g-0.006*max(H-uLevel,0.0)+3.0*ragged,mean=a.b+7.0*ragged,seaT=a.a+4.0*ragged,rain=b.a*2040.0;
  vec3 ground,sea;
  if(uMode==0){
    float dry=1.0-clamp((rain-120.0)/530.0,0.0,1.0),light=0.42+0.58*sh;
    vec3 col=b.rgb*(1.0+(0.16+0.22*dry)*broad+0.22*grain)+dry*broad*46.0/255.0*vec3(1.0,0.35,-0.1);
    ground=mix(col,vec3(118,106,94)/255.0,lift(-warm,5.0,10.5)*lift(e,900.0,1900.0))*light;
    ground=mix(ground,vec3(240,245,250)/255.0*(0.66+0.34*sh),smoothstep(0.0,1.0,lift(-warm,-6.0,2.0)));
    vec3 shallow=mix(vec3(30,84,104),vec3(40,140,150),lift(seaT,17.0,26.0))/255.0;
    sea=vec3(9,27,56)/255.0*mix(1.2,0.9,abyss)*(1.0+0.2*patchy*h.a);
    sea=mix(sea,shallow,max(clamp(near*1.5,0.0,0.7)*(1.0-0.6*abyss),shelf*0.8));
    sea*=1.0+0.35*under;
    float cold=lift(-seaT,4.5,11.0);
    sea=mix(sea,vec3(226,236,244)/255.0*(1.0+0.05*grain),smoothstep(0.3,0.75,cold*1.5+1.2*broad*cold));
  }else{
    sea=vec3(28,52,74)/255.0*mix(1.15,0.9,abyss)*(1.0+0.25*under);
    sea=mix(sea,vec3(52,92,112)/255.0,shelf*0.5);
    ground=uMode==1?ramp(e)*sh:uMode==2?b.rgb*(0.3+0.7*sh):uMode==3?b.rgb*(0.35+0.65*sh):b.rgb;
  }
  if(uBare>0.0){                    // bare rock, or a world that does not look like Earth
    float wet=uRain*clamp(rain/1200.0,0.0,1.0);
    vec3 rock=mix(uRock,uGreen,wet)*(1.0+0.30*patchy+0.14*grain+0.12*broad);
    rock=mix(rock,vec3(dot(rock,vec3(0.34)))*1.08,0.35*smoothstep(1800.0,5000.0,e));   // highlands are greyer
    vec3 bare=rock*(0.12+0.95*sh)+e/9000.0*60.0/255.0;
    vec3 water=uDeep*mix(1.12,0.78,abyss)*(1.0+0.3*under+0.08*patchy);
    water=mix(water,uDeep*1.45+vec3(0.02,0.07,0.06),shelf*0.55);
    float white=smoothstep(0.0,1.0,lift(-4.0-mean,-1.0,6.0))*uFrost;
    bare=mix(bare,vec3(236,240,246)/255.0*(0.66+0.34*sh),white);
    water=mix(water,vec3(226,236,244)/255.0*(1.0+0.05*grain),white);
    ground=mix(ground,bare,uBare);sea=mix(sea,water,uSeaBare);
  }
  vec3 c=mix(sea,ground,land);
  if(uMolten>0.0){    // a young world: plates of dark crust on a melt; the hotter, the less crust and the brighter
    // Read on the sphere itself, so that nothing streaks towards the poles.
    float f=0.55*noise(p*4.0).r+0.3*noise(TWIST*p*11.0).g+0.15*noise(TWIST*TWIST*p*29.0).b;
    float seam=1.0-abs(2.0*noise(TWIST*p*9.0+f*4.0).a-1.0);
    float edge=mix(0.66,0.34,uHot),glow=max(smoothstep(edge-0.08,edge+0.08,f),smoothstep(0.86,0.99,seam));
    vec3 crustRock=mix(vec3(30,20,20),vec3(92,42,28),clamp(noise(p*31.0).g*1.6-0.3+0.5*uHot,0.0,1.0))/255.0;
    vec3 lava=mix(vec3(170,46,12),vec3(255,196,76),clamp(uHot*0.8+(f-edge)*2.0,0.0,1.0))/255.0;
    c=mix(c,mix(crustRock,lava,glow*smoothstep(0.0,0.3,uHot)),uMolten);   // too cool to shine: dark crust
  }
  vec4 life=land>0.5?texture(uLand,uv):texture(uSea,uv);
  c=c*(1.0-life.a)+life.rgb;
  if(uOutline>0.5&&length(h.xyz)>0.75){      // today's continents, on the crust that carries them
    vec4 mine=texture(uOut,vec2(atan(crust.y,crust.x)/(2.0*PI)+0.5,0.5-asin(clamp(crust.z,-1.0,1.0))/PI));
    c=c*(1.0-mine.a)+mine.rgb;
  }
  o=vec4(c,1.0);
}`;

  function renderer(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
    if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;
    const program = (fragment) => {
      const p = gl.createProgram();
      for (const [type, code] of [[gl.VERTEX_SHADER, QUAD], [gl.FRAGMENT_SHADER, fragment]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, code);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error("The movie shader did not compile: " + gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error("The movie shader did not link: " + gl.getProgramInfoLog(p));
      const names = new Map();
      return { p, u: (n) => { if (!names.has(n)) names.set(n, gl.getUniformLocation(p, n)); return names.get(n); } };
    };
    const build = program(BUILD), show = program(SHOW);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const texture = (w, h, inner, format, type, data, filter) => {
      const t = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + 15);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, format, type, data);
      for (const [name, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter],
                               [gl.TEXTURE_WRAP_S, gl.REPEAT], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, v);
      return t;
    };
    // The random numbers the fine detail is made from: the same every time.
    const random = new Uint8Array(NOISE * NOISE * NOISE * 4);
    for (let i = 0, x = 2463534242; i < random.length; i++) {
      x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
      random[i] = x >>> 24;
    }
    const grains = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + 14);
    gl.bindTexture(gl.TEXTURE_3D, grains);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, NOISE, NOISE, NOISE, 0, gl.RGBA, gl.UNSIGNED_BYTE, random);
    for (const [name, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                             [gl.TEXTURE_WRAP_S, gl.REPEAT], [gl.TEXTURE_WRAP_T, gl.REPEAT], [gl.TEXTURE_WRAP_R, gl.REPEAT]]) gl.texParameteri(gl.TEXTURE_3D, name, v);
    // Heights and climate, colours, where the crust lies today, and the two sheets of species ranges.
    const half = [true, false, true, false, false];
    const targets = half.map((deep) => texture(TW, TH, deep ? gl.RGBA16F : gl.RGBA8, gl.RGBA, deep ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null, gl.LINEAR));
    const frame = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    targets.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    gl.drawBuffers(targets.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    const life = [0, 1].map(() => texture(GW, GH * LIFE, gl.R8, gl.RED, gl.UNSIGNED_BYTE, null, gl.LINEAR));
    let headOf = null, fine = null, mine = null, lifeKey = "", built = "";
    // The cheaper path for a slow graphics card: less fine detail, drawn smaller and stretched.
    let small = null, last = 0, slow = 16, cheap = false;
    const kept = new Map();          // textures of the key moments lately used
    const keyTextures = (head, key, mode) => {
      let t = kept.get(key);
      if (!t) {
        const grid = new Float32Array(GW * GH * 4);
        for (let i = 0; i < GW * GH; i++) grid.set([key.e[i], key.warm[i], key.mean[i], key.sea[i]], i * 4);
        t = { grid: texture(GW, GH, gl.RGBA16F, gl.RGBA, gl.FLOAT, grid, gl.LINEAR),
              ids: texture(GW, GH, gl.R8, gl.RED, gl.UNSIGNED_BYTE, key.ids, gl.NEAREST), mode: null, col: null };
      }
      if (t.mode !== mode) {
        if (t.col) gl.deleteTexture(t.col);
        t.col = texture(GW, GH, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, colours(head, key, mode), gl.LINEAR);
        t.mode = mode;
      }
      kept.delete(key);
      kept.set(key, t);
      while (kept.size > 4) {
        const [old, gone] = kept.entries().next().value;
        [gone.grid, gone.ids, gone.col].forEach((x) => gl.deleteTexture(x));
        kept.delete(old);
      }
      return t;
    };
    const bind = (prog, list) => list.forEach(([name, t], i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.uniform1i(prog.u(name), i);
    });

    // Put the whole globe at time t together (pass 1). `species`: [{id, rgb, alpha, sea}], the one on top last.
    function assemble(head, keys, q) {
      const [i, f] = bracket(head.times, q.t), a = keys[i], b = keys[i + 1], n = Math.min(PLATES, head.ids.length);
      const list = q.species.slice(-LIFE), stamp = [q.t, q.settle, q.mode, q.level, list.map((s) => s.id + ":" + s.alpha + s.rgb).join()].join("|");
      if (headOf !== head) {
        headOf = head; built = lifeKey = ""; kept.clear();
        fine = texture(720, 360, gl.R16F, gl.RED, gl.FLOAT, head.today, gl.LINEAR);
        mine = texture(720, 360, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, landmasses(head.today), gl.LINEAR);
      }
      if (built === stamp) return;
      built = stamp;
      const ta = keyTextures(head, a, q.mode), tb = keyTextures(head, b, q.mode);
      const sea = new Int32Array(LIFE);
      const wanted = i + "|" + list.map((s) => s.id).join();
      const data = [0, 1].map(() => new Uint8Array(GW * GH * LIFE).fill(255));
      list.forEach((s, at) => {
        sea[at] = s.sea ? 1 : 0;
        if (wanted !== lifeKey) [a, b].forEach((key, end) => {
          const d = rangeOf(key, s.id);
          if (d) d.forEach((x, c) => { data[end][at * GW * GH + c] = Math.round((Math.max(-8, Math.min(7.9, x)) + 8) * 16); });
        });
      });
      if (wanted !== lifeKey) data.forEach((d, end) => {
        gl.activeTexture(gl.TEXTURE0 + 15);
        gl.bindTexture(gl.TEXTURE_2D, life[end]);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, GW, GH * LIFE, gl.RED, gl.UNSIGNED_BYTE, d);
      });
      lifeKey = wanted;
      const rot = [new Float32Array(PLATES * 9), new Float32Array(PLATES * 9), new Float32Array(PLATES * 9)], ids = new Float32Array(PLATES);
      const crust = path(head).crust, now = placed(head, q.t, q.settle || 0);
      for (let p = 0; p < n; p++) {
        rot[0].set(matrix(crust[i][p]), p * 9);
        rot[1].set(matrix(crust[i + 1][p]), p * 9);
        rot[2].set(matrix(back(now[p])), p * 9);
        ids[p] = head.ids[p];
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.viewport(0, 0, TW, TH);
      gl.useProgram(build.p);
      bind(build, [["uGrid0", ta.grid], ["uGrid1", tb.grid], ["uCol0", ta.col], ["uCol1", tb.col], ["uIds0", ta.ids], ["uIds1", tb.ids],
                   ["uFine", fine], ["uLife0", life[0]], ["uLife1", life[1]]]);
      ["uR0", "uR1", "uHome"].forEach((name, k) => gl.uniformMatrix3fv(build.u(name + "[0]"), true, rot[k]));
      gl.uniform1i(build.u("uNoise"), 14);
      gl.uniform1fv(build.u("uId[0]"), ids);
      gl.uniform1i(build.u("uN"), n);
      gl.uniform1i(build.u("uS"), list.length);
      gl.uniform1f(build.u("uF"), f);
      gl.uniform1f(build.u("uLevel"), q.level === null ? head.water : q.level);
      gl.uniform1f(build.u("uFine0"), Math.abs(head.times[i] - head.now) < 1e-4 ? 1 : 0);
      gl.uniform1f(build.u("uFine1"), Math.abs(head.times[i + 1] - head.now) < 1e-4 ? 1 : 0);
      if (list.length) {
        const tint = new Float32Array(list.length * 4);
        list.forEach((s, at) => tint.set([s.rgb[0] / 255, s.rgb[1] / 255, s.rgb[2] / 255, s.alpha], at * 4));
        gl.uniform4fv(build.u("uTint[0]"), tint);
        gl.uniform1iv(build.u("uKind[0]"), sea);
      }
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    /* q: {t, settle (0: slowed drift, 1: real places), sharp, level (null: no sea), mode, temperature, species, view: [x, y, w, h] in canvas pixels, wrap, height, outline}.
       plain: 2 the ground, 3 the bare colours of mode "own" (head.own: one [r, g, b] a climate class), 4 only the marks.
       Draws nothing and returns false while a key moment around t has not arrived. */
    function render(head, keys, q) {
      const i = bracket(head.times, q.t)[0];
      if (!keys[i] || !keys[i + 1]) return false;
      // Frames that come one after another and take too long switch to the cheaper path.
      // shortcut: it stays on until the movie is made anew (also for a screen held to 30 pictures a second).
      // A picture that is looked at (q.sharp: paused) is never the cheaper one, and says nothing about the speed.
      if (!q.sharp) {
        const now = Date.now(), gap = now - last;
        last = now;
        if (gap > 4 && gap < 200) slow += (gap - slow) * .05;
        if (slow > 24) cheap = true;
      }
      const rough = cheap && !q.sharp;
      // A paused picture shows the moment itself: no seas or life fading in ahead of their time.
      const was = q.sharp ? { wet: q.level === null ? 0 : 1, level: q.level, life: head.tLand !== null && q.t >= head.tLand && q.t < head.tEnd ? 1 : 0 } : state(head, q.t);
      const level = q.level !== null ? q.level : was.level;
      assemble(head, keys, Object.assign({}, q, { level }));
      // head.level already has no sea where the liquid boils; above head.limit nothing lives.
      const molten = melted(head, q.temperature), wet = was.wet, life = q.temperature > head.limit ? 0 : was.life;
      // How much of the picture is bare rock and water: all of it before and after land life, and on alien worlds.
      const bare = q.mode === "sat" ? (head.alien ? 1 : 1 - life) : q.mode === "biomes" ? 1 - life : 0;
      const tone = (v) => v.map((x) => x / 255), look = head.colours;
      const scale = rough && !q.height && !q.plain ? .6 : 1, w = Math.max(1, Math.round(canvas.width * scale)), h = Math.max(1, Math.round(canvas.height * scale));
      if (scale < 1 && (!small || small.w !== w || small.h !== h)) {
        if (small) { gl.deleteTexture(small.t); gl.deleteFramebuffer(small.f); }
        small = { w, h, t: texture(w, h, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null, gl.NEAREST), f: gl.createFramebuffer() };
        gl.bindFramebuffer(gl.FRAMEBUFFER, small.f);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, small.t, 0);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, scale < 1 ? small.f : null);
      gl.viewport(0, 0, w, h);
      gl.useProgram(show.p);
      bind(show, [["uA", targets[0]], ["uB", targets[1]], ["uHomes", targets[2]], ["uLand", targets[3]], ["uSea", targets[4]], ["uOut", mine]]);
      gl.uniform1i(show.u("uNoise"), 14);
      gl.uniform4fv(show.u("uView"), q.view.map((v) => v * scale));
      gl.uniform2f(show.u("uScreen"), w, h);
      const sets = { uLevel: level === null ? head.water : level, uWet: wet, uWater: head.water, uWrap: q.wrap ? 1 : 0,
                     uHeight: q.plain || (q.height ? 1 : 0), uMolten: molten, uBare: bare, uFrost: q.temperature < 100 ? wet * (head.frost ? 1 : 1 - life) : 0,
                     uRain: wet, uOctaves: rough ? 3 : 5,
                     // Plants change how Earth looks from space, not its sea: only an alien world keeps its own water colour.
                     uSeaBare: q.mode === "sat" && !head.alien ? 0 : bare,
                     uOutline: q.outline && (q.mode === "sat" || q.mode === "terrain" || q.plain === 4) ? 1 : 0,
                     uHot: Math.sqrt(glow(head, q.temperature)) };
      made.state = { wet, life, molten, hot: sets.uHot };
      for (const name in sets) gl.uniform1f(show.u(name), sets[name]);
      gl.uniform1i(show.u("uMode"), { sat: 0, terrain: 1, biomes: 2, climate: 3 }[q.mode] ?? 4);
      const green = look.land.map((v, i) => v + (look.vegetation[i] - v) * life);
      gl.uniform3fv(show.u("uRock"), tone(look.land));
      gl.uniform3fv(show.u("uGreen"), tone(green));
      gl.uniform3fv(show.u("uDeep"), tone(look.sea));
      gl.uniform1fv(show.u("uGround[0]"), head.ramps.ground.flat(2));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (scale < 1) {
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, small.f);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
        gl.blitFramebuffer(0, 0, w, h, 0, 0, canvas.width, canvas.height, gl.COLOR_BUFFER_BIT, gl.LINEAR);
      }
      return true;
    }
    const made = { canvas, render, state: null };    // state: how much sea, life and melt the last picture had (0 to 1)
    return made;
  }

  const out = { renderer, readHead, readKey, bracket, advance, turn, distances, placed, matrix, landmasses };
  if (typeof module !== "undefined") module.exports = out;
  else global.GeoMovie = out;
})(typeof window !== "undefined" ? window : globalThis);
