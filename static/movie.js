/* GeoMovie: draws the history of a world at any moment, between the key moments the program worked out.
 *
 * The movie is STEPS + 1 still pictures, equal steps across the whole history, each fading into the next:
 * nothing slides or changes shape. A still is drawn once, when play first reaches it.
 * For a still, every plate is turned about its pole to where it was then. Pass 1 puts the whole globe (1440 x 720) together from the two key moments around the time; pass 2 draws
 * it at the screen's own pixel size, with coast, relief, snow, sea ice and depth like the satellite picture.
 * The key moments come from /api/timeline/frames (geomaker.py).
 */
(function (global) {
  "use strict";
  const GW = 180, GH = 90, TW = 1440, TH = 720, PLATES = 32, LIFE = 24, FAR = 8, STEPS = 150, RAD = Math.PI / 180;

  // ---- reading what the program sent ----
  async function unzip(text) {
    const zipped = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    return new Uint8Array(await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
  }
  async function readHead(j) {
    const today = await unzip(j.today), noise = await unzip(j.noise);
    return Object.assign({}, j, { today: new Float32Array(new Int16Array(today.buffer)), noise: noise });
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
  // The step of the movie that t is in, and how far t is towards the next one.
  function step(end, t) {
    const x = Math.min(STEPS, Math.max(0, t / end * STEPS)), i = Math.min(STEPS - 1, Math.floor(x));
    return [i, x - i];
  }
  // A curve over the whole history (sea level, temperature) at t; null where there is none.
  function curve(a, end, t) {
    const x = Math.max(0, Math.min(a.length - 1.001, t / end * (a.length - 1))), i = Math.floor(x), f = x - i;
    return a[i] === null || a[i + 1] === null ? a[Math.round(x)] : a[i] * (1 - f) + a[i + 1] * f;
  }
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
      const c = mode === "biomes" ? head.biomes[k] : mode === "climate" ? head.climate[k].map((v) => v * .82 + 40)
        : mode === "rain" ? ramp(rain, head.ramps.rain) : mode === "temp" ? ramp(key.mean[i], head.ramps.temp) : head.space[k];
      out.set([c[0], c[1], c[2], Math.min(255, rain / 8)], i * 4);
    }
    return out;
  }

  // ---- the shaders ----
  const QUAD = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.0-1.0,0.0,1.0);}`;

  // The globe at time t. Row 0 of every picture is north.
  const BUILD = `#version 300 es
precision highp float;
uniform sampler2D uGrid0,uGrid1,uCol0,uCol1,uIds0,uIds1,uFine,uNoise,uLife0,uLife1;
uniform mat3 uR0[${PLATES}],uR1[${PLATES}],uHome[${PLATES}];
uniform float uId[${PLATES}],uF,uLevel,uFine0,uFine1,uSpeckle;
uniform int uN,uS;
uniform vec4 uTint[${LIFE}];
uniform int uKind[${LIFE}];       // 1: lives in the sea
layout(location=0) out vec4 o0;layout(location=1) out vec4 o1;layout(location=2) out vec4 o2;layout(location=3) out vec4 o3;
const float PI=3.14159265358979;
vec2 at(vec3 v){return vec2(atan(v.y,v.x)/(2.0*PI)+0.5,0.5-asin(clamp(v.z,-1.0,1.0))/PI);}
// Which plate of a key moment lies at p now; the highest one where two claim it.
float key(vec3 p,vec2 uv,mat3 R[${PLATES}],sampler2D grid,sampler2D ids,float fine,out vec2 q,out int plate){
  float best=-1e9;q=uv;plate=-1;
  for(int i=0;i<uN;i++){
    vec2 there=at(R[i]*p);
    if(abs(texture(ids,there).r*255.0-uId[i])>0.5)continue;
    float e=fine>0.5?texture(uFine,there).r:texture(grid,there).r;
    if(e>best){best=e;q=there;plate=i;}
  }
  if(plate<0){best=min(fine>0.5?texture(uFine,uv).r:texture(grid,uv).r,-2600.0);}   // opened since: sea floor
  return best;
}
void main(){
  vec2 uv=gl_FragCoord.xy/vec2(${TW}.0,${TH}.0);
  float lon=(uv.x-0.5)*2.0*PI,lat=(0.5-uv.y)*PI;
  vec3 p=vec3(cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat));
  vec2 q0,q1;int i0,i1;
  float e0=key(p,uv,uR0,uGrid0,uIds0,uFine0,q0,i0),e1=key(p,uv,uR1,uGrid1,uIds1,uFine1,q1,i1);
  // Coast detail is fixed to the crust of its plate (today's frame), so it travels with it.
  vec4 n0=texture(uNoise,i0<0?uv:at(uHome[i0]*p)),n1=texture(uNoise,i1<0?uv:at(uHome[i1]*p));
  float h=mix(e0+(n0.r-0.5)*700.0*(1.0-uFine0),e1+(n1.r-0.5)*700.0*(1.0-uFine1),uF);
  vec4 n=mix(n0,n1,uF),g0=texture(uGrid0,q0),g1=texture(uGrid1,q1),g=mix(g0,g1,uF);
  vec4 c=mix(texture(uCol0,q0),texture(uCol1,q1),uF);
  float coarse=mix(g0.r,g1.r,uF);
  float warm=g.g-0.006*(max(h-uLevel,0.0)-max(coarse-uLevel,0.0))+5.0*(n.b-0.5);
  o0=vec4(h,warm,g.b,g.a+3.0*(n.b-0.5));
  float rain=c.a*2040.0,dry=1.0-clamp((rain-120.0)/530.0,0.0,1.0),broad=n.g-0.5,grain=n.a-0.5;
  vec3 col=c.rgb;
  if(uSpeckle>0.5)col=col*(1.0+(0.16+0.22*dry)*broad+0.22*grain)+dry*broad*46.0/255.0*vec3(1.0,0.35,-0.1);
  o1=vec4(col,c.a);
  vec4 sheet[2];sheet[0]=vec4(0.0);sheet[1]=vec4(0.0);
  for(int s=0;s<uS;s++){
    float tall=float(${LIFE * GH}),row=float(s*${GH});
    vec2 a=vec2(q0.x,(row+clamp(q0.y*${GH}.0,0.5,${GH}.0-0.5))/tall),b=vec2(q1.x,(row+clamp(q1.y*${GH}.0,0.5,${GH}.0-0.5))/tall);
    float d=(uF<0.5?texture(uLife0,a).r:texture(uLife1,b).r)*255.0/16.0-8.0;     // the nearer key moment's range, as it is
    float a1=uTint[s].a*smoothstep(1.2,0.4,d);
    int w=uKind[s];
    sheet[w]=vec4(uTint[s].rgb*a1,a1)+sheet[w]*(1.0-a1);
  }
  o2=sheet[0];o3=sheet[1];
}`;

  const SHOW = `#version 300 es
precision highp float;
uniform sampler2D uA,uB,uLand,uSea;
uniform vec4 uView;            // left, top of the map in screen pixels, and its width and height there
uniform vec2 uScreen;
uniform float uLevel,uDry,uWater,uWrap,uHeight;
uniform int uMode,uBare;       // view: 0 satellite, 1 terrain, 2 biomes, 3 other colours; bare: 1 bare world, 2 alien, 3 both frosty
uniform vec3 uRock,uGreen,uDeep;
uniform float uGround[32];     // the terrain ramp: height, red, green, blue
out vec4 o;
float lift(float v,float a,float b){return clamp((v-a)/(b-a),0.0,1.0);}
float rel(vec2 uv){float e=texture(uA,uv).r;return uDry>0.5?max(e-uWater,1.0):e-uLevel;}
float high(vec2 uv){float r=rel(uv);return r>0.0?clamp(r,5.0,9000.0):0.0;}
vec3 ramp(float v){
  vec3 c=vec3(uGround[1],uGround[2],uGround[3]);
  for(int i=1;i<8;i++){float a=uGround[i*4-4],b=uGround[i*4];c=mix(c,vec3(uGround[i*4+1],uGround[i*4+2],uGround[i*4+3]),lift(v,a,b));}
  return c/255.0;
}
void main(){
  vec2 px=vec2(gl_FragCoord.x,uScreen.y-gl_FragCoord.y),uv=(px-uView.xy)/uView.zw;
  if(uv.y<0.0||uv.y>1.0||(uWrap<0.5&&(uv.x<0.0||uv.x>1.0))){o=vec4(0.0);return;}
  uv.x=fract(uv.x);
  float r=rel(uv),edge=max(fwidth(r),1.0),land=clamp(r/edge+0.5,0.0,1.0),e=high(uv);
  if(uHeight>0.5){o=vec4(vec3(r>0.0?max(e,35.0)/9000.0:0.0),1.0);return;}
  vec2 du=vec2(1.0/720.0,0.0),dv=vec2(0.0,1.0/360.0);
  float k=14.0/55600.0,nx=-(high(uv+du)-high(uv-du))*0.5*k,ny=-(high(uv+dv)-high(uv-dv))*0.5*k;
  float sh=clamp(0.25+(nx*-0.6+ny*-0.6+0.75)/sqrt(nx*nx+ny*ny+1.0),0.45,1.3);
  vec4 a=texture(uA,uv),b=texture(uB,uv);
  float warm=a.g,mean=a.b,seaT=a.a,rain=b.a*2040.0;
  vec3 ground,sea;
  if(uBare>0){                      // bare rock, lava, or a world that does not look like Earth
    float wet=(uBare==2||uBare==3)?clamp(rain/1200.0,0.0,1.0):0.0;
    ground=mix(uRock,uGreen,wet)*sh+e/9000.0*60.0/255.0;sea=uDeep;
    if(uBare==3){float white=lift(-4.0-mean,0.0,6.0);ground=mix(ground,vec3(236,240,246)/255.0,white);sea=mix(sea,vec3(236,240,246)/255.0,white);}
  }else if(uMode==0){
    float light=0.42+0.58*sh;
    ground=mix(b.rgb,vec3(118,106,94)/255.0,lift(-warm,5.0,10.5)*lift(e,900.0,1900.0))*light;
    ground=mix(ground,vec3(240,245,250)/255.0*(0.66+0.34*sh),lift(-warm,-4.0,0.5));
    float near=0.0;
    for(int i=0;i<8;i++){float t=float(i)*0.785398,d=i%2==0?3.0:7.0;near+=rel(uv+vec2(cos(t)*d/720.0,sin(t)*d/360.0))>0.0?0.125:0.0;}
    vec3 shallow=mix(vec3(30,84,104),vec3(40,140,150),lift(seaT,17.0,26.0))/255.0;
    sea=mix(vec3(9,27,56)/255.0,shallow,clamp(near*1.7,0.0,0.8));
    float cold=lift(-seaT,4.5,11.0);
    sea=mix(sea,vec3(230,239,245)/255.0,lift(cold*1.5,0.42,0.62));
  }else{
    sea=vec3(28,52,74)/255.0;
    ground=uMode==1?ramp(e)*sh:uMode==2?b.rgb*(0.3+0.7*sh):uMode==3?b.rgb*(0.35+0.65*sh):b.rgb;
  }
  vec3 c=mix(sea,ground,land);
  vec4 life=land>0.5?texture(uLand,uv):texture(uSea,uv);
  o=vec4(c*(1.0-life.a)+life.rgb,1.0);
}`;

  const BLEND = `#version 300 es
precision highp float;
uniform sampler2D uA,uB;
uniform float uF;
out vec4 o;
void main(){ivec2 p=ivec2(gl_FragCoord.xy);o=mix(texelFetch(uA,p,0),texelFetch(uB,p,0),uF);}`;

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
    const build = program(BUILD), show = program(SHOW), blend = program(BLEND);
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
    const targets = [0, 1, 2, 3].map((i) => texture(TW, TH, i ? gl.RGBA8 : gl.RGBA16F, gl.RGBA, i ? gl.UNSIGNED_BYTE : gl.HALF_FLOAT, null, gl.LINEAR));
    const frame = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    targets.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    gl.drawBuffers(targets.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    const life = [0, 1].map(() => texture(GW, GH * LIFE, gl.R8, gl.RED, gl.UNSIGNED_BYTE, null, gl.LINEAR));
    const stills = new Map();        // finished pictures: two of the map, or two of the globe's colours and two of its heights
    let stillsOf = null, headOf = null, fine = null, noise = null, lifeKey = "", built = "";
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
      const list = q.species.slice(-LIFE), stamp = [q.t, q.mode, list.map((s) => s.id + ":" + s.alpha + s.rgb).join()].join("|");
      if (headOf !== head) {
        headOf = head; built = lifeKey = ""; kept.clear();
        fine = texture(720, 360, gl.R16F, gl.RED, gl.FLOAT, head.today, gl.LINEAR);
        noise = texture(720, 360, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, head.noise, gl.LINEAR);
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
      for (let p = 0; p < n; p++) {
        const [lat, lon] = head.poles[p], now = head.motion[i][p] * (1 - f) + head.motion[i + 1][p] * f;
        rot[0].set(turn(lat, lon, head.grid[i][p] - now), p * 9);
        rot[1].set(turn(lat, lon, head.grid[i + 1][p] - now), p * 9);
        rot[2].set(turn(lat, lon, -now), p * 9);
        ids[p] = head.ids[p];
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.viewport(0, 0, TW, TH);
      gl.useProgram(build.p);
      bind(build, [["uGrid0", ta.grid], ["uGrid1", tb.grid], ["uCol0", ta.col], ["uCol1", tb.col], ["uIds0", ta.ids], ["uIds1", tb.ids],
                   ["uFine", fine], ["uNoise", noise], ["uLife0", life[0]], ["uLife1", life[1]]]);
      ["uR0", "uR1", "uHome"].forEach((name, k) => gl.uniformMatrix3fv(build.u(name + "[0]"), true, rot[k]));
      gl.uniform1fv(build.u("uId[0]"), ids);
      gl.uniform1i(build.u("uN"), n);
      gl.uniform1i(build.u("uS"), list.length);
      gl.uniform1f(build.u("uF"), f);
      gl.uniform1f(build.u("uLevel"), q.level === null ? head.water : q.level);
      gl.uniform1f(build.u("uFine0"), Math.abs(head.times[i] - head.now) < 1e-4 ? 1 : 0);
      gl.uniform1f(build.u("uFine1"), Math.abs(head.times[i + 1] - head.now) < 1e-4 ? 1 : 0);
      gl.uniform1f(build.u("uSpeckle"), q.mode === "sat" ? 1 : 0);
      if (list.length) {
        const tint = new Float32Array(list.length * 4);
        list.forEach((s, at) => tint.set([s.rgb[0] / 255, s.rgb[1] / 255, s.rgb[2] / 255, s.alpha], at * 4));
        gl.uniform4fv(build.u("uTint[0]"), tint);
        gl.uniform1iv(build.u("uKind[0]"), sea);
      }
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // The whole picture of the moment q.t, into the framebuffer `to`.
    function draw(head, keys, q, to) {
      assemble(head, keys, q);
      const molten = q.temperature > 150, barren = molten || head.tLand === null || !(head.tLand <= q.t && q.t < head.tEnd);
      const bare = molten || (q.mode === "sat" && (barren || head.alien)) || (q.mode === "biomes" && barren);
      const tone = (v) => v.map((x) => x / 255);
      gl.bindFramebuffer(gl.FRAMEBUFFER, to);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(show.p);
      bind(show, [["uA", targets[0]], ["uB", targets[1]], ["uLand", targets[2]], ["uSea", targets[3]]]);
      gl.uniform4fv(show.u("uView"), q.view);
      gl.uniform2f(show.u("uScreen"), canvas.width, canvas.height);
      gl.uniform1f(show.u("uLevel"), q.level === null ? 0 : q.level);
      gl.uniform1f(show.u("uDry"), q.level === null ? 1 : 0);
      gl.uniform1f(show.u("uWater"), head.water);
      gl.uniform1f(show.u("uWrap"), q.wrap ? 1 : 0);
      gl.uniform1f(show.u("uHeight"), q.height ? 1 : 0);
      gl.uniform1i(show.u("uMode"), { sat: 0, terrain: 1, biomes: 2, climate: 3 }[q.mode] ?? 4);
      const icy = q.level !== null && !molten;
      gl.uniform1i(show.u("uBare"), !bare ? 0 : !icy ? 1 : barren || head.frost ? 3 : 2);
      const look = head.colours;
      gl.uniform3fv(show.u("uRock"), tone(molten ? [85, 38, 30] : look.land));
      gl.uniform3fv(show.u("uGreen"), tone(molten ? [85, 38, 30] : barren ? look.land : look.vegetation));
      gl.uniform3fv(show.u("uDeep"), tone(molten ? [235, 110, 25] : look.sea));
      gl.uniform1fv(show.u("uGround[0]"), head.ramps.ground.flat(2));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // The finished picture at time t, drawn now only if it is not kept.
    function still(head, keys, q, t) {
      const level = curve(head.level, head.times[head.times.length - 1], t);
      const temperature = curve(head.temp, head.times[head.times.length - 1], t);
      const name = [t, q.mode, q.view, q.wrap, q.height, canvas.width, canvas.height,
                    q.species.map((s) => s.id + ":" + s.alpha + s.rgb)].join("|");
      let s = stills.get(name);
      if (!s) {
        s = { t: texture(canvas.width, canvas.height, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null, gl.NEAREST), f: gl.createFramebuffer() };
        gl.bindFramebuffer(gl.FRAMEBUFFER, s.f);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, s.t, 0);
        draw(head, keys, Object.assign({}, q, { t, level, temperature }), s.f);
      }
      stills.delete(name);
      stills.set(name, s);
      while (stills.size > 4) {
        const [old, gone] = stills.entries().next().value;
        gl.deleteTexture(gone.t);
        gl.deleteFramebuffer(gone.f);
        stills.delete(old);
      }
      return s;
    }

    /* q: {t, mode, species, view: [x, y, w, h] in canvas pixels, wrap, height}.
       Draws nothing and returns false while a key moment around t has not arrived. */
    function render(head, keys, q) {
      const k = bracket(head.times, q.t)[0];
      if (!keys[k] || !keys[k + 1]) return false;
      if (stillsOf !== head) {
        stills.forEach((s) => { gl.deleteTexture(s.t); gl.deleteFramebuffer(s.f); });
        stills.clear();
        stillsOf = head;
      }
      const end = head.times[head.times.length - 1], [i, f] = step(end, q.t);
      const [a, b] = [i, i + 1].map((n) => {
        let t = n * end / STEPS;
        const j = bracket(head.times, t)[0];
        // While loading, a step beyond the key moments that have arrived is drawn at their edge.
        if (!keys[j] || !keys[j + 1]) t = Math.min(head.times[k + 1] - 1e-9, Math.max(head.times[k], t));      // on times[k + 1] the next moment is needed too
        return still(head, keys, q, t);
      });
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(blend.p);
      bind(blend, [["uA", a.t], ["uB", b.t]]);
      gl.uniform1f(blend.u("uF"), f);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return true;
    }
    return { canvas, render };
  }

  const out = { renderer, readHead, readKey, bracket, step, turn, distances };
  if (typeof module !== "undefined") module.exports = out;
  else global.GeoMovie = out;
})(typeof window !== "undefined" ? window : globalThis);
