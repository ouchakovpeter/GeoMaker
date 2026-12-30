/* GeoMaker 3D Globe Viewer (Google Earth-style)
 * Plain JS, no build step; lazily loads Three.js from CDN on first open().
 *
 * window.GeoViewer3D
 *   open(colorImage, heightImage, third)  pictures of the whole planet, equirectangular (2:1), north up, 180°W at the
 *       left. Height is grey: black = 0, white = heightMetres. `third` is optional: the timeline's play function, or
 *       an object with any of the options below. An object replaces the options; anything else keeps them.
 *   setOptions(obj)   change some options of the open globe (only the keys given)
 *   flyTo(lat, lon, altitude)   degrees; altitude in planet radii, optional
 *   refresh()         the canvases given to open() were drawn on again
 *   close(), isOpen()
 *   loadThree()       Three.js, loaded once for every 3D view of the page (diorama.js uses it too)
 *
 * Options
 *   onPlay        function: shows the "Play / pause history" button
 *   liquid        "water" | "methane" | "ammonia" | "sulfuric acid" | "lava" | "none"   (the planet's surface liquid)
 *   seaMask       picture like the colour one, white where the liquid is. Without it: guessed from height and colour
 *   pressure      air pressure, Earth = 1. 0 = no atmosphere drawn. Default 1
 *   atmosphere    sky colour as "#rrggbb". Default follows the liquid and `air`
 *   air           planet.py's atmosphere name ("thick co2" tints the sky)
 *   tilt          axial tilt in degrees: shows the season slider
 *   heightMetres  metres that white stands for in the height picture. Default 9000
 *   layers        [{id, label, image, key, sea}]  image: picture, canvas or URL drawn over the ground (its alpha counts),
 *                 or a function returning one (or a promise of one), called when first shown.
 *                 key (optional): a function returning the elements of the layer's legend
 *                 sea: false keeps the picture off the sea of the `model`
 *   pins          [{lat, lon, label, ...}]   latitude and longitude in degrees. Names that would overlap are left out,
 *                 the most important first: picked and yours, then pins without `people`, then by `people`. Optional:
 *                 r (dot radius in px from far away, it grows a little up close), color
 *   base          name of the ground picture itself, the first entry of the layer menu. Default "Satellite"
 *   borders       [{points: [[lat, lon], ...], color, width (px of a 2048 wide picture, default 2)}]   or bare [[lat, lon], ...] lists
 *   onPick(place) place = {lat, lon, height (metres, or null), liquid (bool), pin (the clicked pin, or null)}.
 *                 Return (or resolve to) a string, a list of lines, or {title, lines} to show in the place card under the
 *                 coordinates. Those words replace the globe's own "sea" or height.
 *   rings         {inner, outer, depth}: edges in planet radii (drawn true to size) and optical depth. null: none
 *   moons         [{name, radius, distance, tilt}]: planet radii and degrees. Sizes are true (the smallest are drawn
 *                 larger); distances are drawn much nearer than true, and the globe says so
 *   time          {max, value, text(v), set(v)}: a slider for the time. Optional: label, step (else "Year" and 10)
 *   model         {label, on, make(THREE, renderer, look, going)}: another way to draw the ground, with a button of its own.
 *                 make resolves to {group, rise(), frame(camera, focus, altitude, seconds), setHeight(relief),
 *                 radius(lat, lon), dispose()}, or null when going() turned false (see globe() in diorama.js). `look`
 *                 holds the uniforms of the globe: sun, air, layer and borders. on: shown from the start
 */
(function (global) {
  "use strict";

  const STYLE_ID = "geoviewer3d-styles";
  const OVERLAY_ID = "geoviewer3d-overlay";
  const EARTH_RADIUS_KM = 6371;

  const THREE_CDNS = [
    "https://esm.sh/three@0.169.0",
    "https://cdn.jsdelivr.net/npm/three@0.169.0/+esm",
    "https://unpkg.com/three@0.169.0/build/three.module.js",
  ];

  const RELIEF_MIN = 0;
  const RELIEF_SLIDER_MAX = 1.5;
  const RELIEF_MAX = 10;
  const DISPLACE = 0.25;          // share of the relief setting that moves the ground; the rest is shading
  const LEGACY_DECLINATION = 16.5; // where the sun stood before there was a season slider
  const SKIES = {
    water: "#5b9cff",
    methane: "#d79a4e",
    ammonia: "#c5d6a6",
    "sulfuric acid": "#e3c977",
    lava: "#c0603a",
    none: "#c9a887",
  };

  const DEFAULTS = {
    theta: 0.4,
    phi: Math.PI * 0.42,
    altitude: 2.35,
    minAltitude: 0.04,
    maxAltitude: 18.0,
    tilt: 0.0,
    maxTilt: 1.42,
    heading: 0.0,
    relief: 0.09,
    sunAngle: 45,
    autoSpin: false,
    showGrid: false,
  };

  let threePromise = null;
  let openToken = 0;

  let state = null;

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function sanitizeRelief(val) {
    const num = typeof val === "number" ? val : parseFloat(val);
    if (!Number.isFinite(num)) return null;
    return clamp(num, RELIEF_MIN, RELIEF_MAX);
  }

  function wrapAngle(a) {
    return a - Math.PI * 2 * Math.round(a / (Math.PI * 2));
  }

  function reducedMotion() {
    return Boolean(global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  // What the air looks like: none without pressure, thicker and wider with more of it.
  function skyOf(opts) {
    const p = Number.isFinite(opts.pressure) ? Math.max(0, opts.pressure) : 1;
    const colour =
      opts.atmosphere ||
      (opts.air === "thick co2" ? "#d9b38a" : SKIES[opts.liquid] || SKIES.water);
    return {
      color: colour,
      amount: p <= 0.001 ? 0 : clamp(0.75 * Math.pow(p, 0.35), 0.12, 1.25),
      height: 0.011 * clamp(Math.sqrt(p), 0.5, 3),
    };
  }

  // Map position in degrees <-> direction from the planet's centre.
  function toVector(lat, lon) {
    const a = (lat * Math.PI) / 180;
    const o = (lon * Math.PI) / 180;
    return [Math.cos(a) * Math.cos(o), Math.sin(a), -Math.cos(a) * Math.sin(o)];
  }

  function getReliefMetrics(relief, hasHeight) {
    const active =
      hasHeight && Number.isFinite(relief)
        ? clamp(relief, RELIEF_MIN, RELIEF_MAX)
        : 0;
    const bias = -Math.min(active * DISPLACE * 0.35, 0.45);
    const peakRadius = 1.0 + active * DISPLACE + bias;
    return {
      active: active,
      displace: active * DISPLACE,
      bias: bias,
      peakRadius: peakRadius,
    };
  }

  function injectStyles() {
    if (typeof document === "undefined") return;
    if (document.getElementById(STYLE_ID)) return;

    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
#${OVERLAY_ID} {
  position: fixed;
  inset: 0;
  z-index: 99999;
  display: flex;
  flex-direction: column;
  background: radial-gradient(circle at 50% 45%, #0a0e18 0%, #03050a 100%);
  color: #e6e8ee;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  font-size: 13px;
  user-select: none;
  -webkit-user-select: none;
}

#${OVERLAY_ID} * {
  box-sizing: border-box;
}

.gv3d-stage {
  position: relative;
  flex: 1 1 auto;
  min-height: 0;
  overflow: hidden;
  cursor: grab;
  touch-action: none;
}

.gv3d-stage.gv3d-dragging {
  cursor: grabbing;
}

.gv3d-stage canvas {
  display: block;
  width: 100%;
  height: 100%;
  outline: none;
}

.gv3d-topbar {
  position: absolute;
  top: 14px;
  left: 16px;
  right: 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  pointer-events: none;
  z-index: 2;
}

.gv3d-title {
  pointer-events: auto;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  border-radius: 8px;
  background: rgba(12, 15, 22, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(8px);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: #cfd5e2;
}

.gv3d-hint {
  font-weight: 400;
  color: #828b9e;
  margin-left: 6px;
}

.gv3d-top-actions {
  pointer-events: auto;
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.gv3d-compass {
  width: 36px;
  height: 36px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  border: 1px solid rgba(255, 255, 255, 0.12);
  background: rgba(12, 15, 22, 0.84);
  color: #d6dbe6;
  cursor: pointer;
  padding: 0;
  backdrop-filter: blur(8px);
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}

.gv3d-compass:hover {
  background: #e5484d;
  border-color: #e5484d;
  color: #ffffff;
}

.gv3d-compass svg {
  width: 22px;
  height: 22px;
  display: block;
  transition: transform 0.06s linear;
}

.gv3d-compass:hover .gv3d-needle-n {
  fill: #ffffff;
}

.gv3d-close-x {
  width: 36px;
  height: 36px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.1);
  background: rgba(12, 15, 22, 0.84);
  color: #d6dbe6;
  font-size: 18px;
  line-height: 1;
  cursor: pointer;
  backdrop-filter: blur(8px);
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}

.gv3d-close-x:hover {
  background: #e5484d;
  border-color: #e5484d;
  color: #ffffff;
}

.gv3d-corner {
  position: absolute;
  left: 16px;
  bottom: 14px;
  max-width: min(440px, calc(100% - 32px));
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
  pointer-events: none;
  z-index: 2;
}

.gv3d-key {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 12px;
  max-height: 30vh;
  overflow: auto;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(12, 15, 22, 0.86);
  border: 1px solid rgba(255, 255, 255, 0.08);
  font-size: 11.5px;
  color: #cfd5e2;
  pointer-events: auto;
}

.gv3d-key:empty {
  display: none;
}

.gv3d-key i {
  display: inline-block;
  width: 11px;
  height: 11px;
  border-radius: 2px;
  margin: 0 5px -1px 0;
  border: 1px solid rgba(255, 255, 255, 0.2);
}

.gv3d-sky-note {
  font-size: 11.5px;
  color: #9aa3b6;
  pointer-events: none;
}

.gv3d-hud {
  display: inline-flex;
  align-items: center;
  gap: 12px;
  padding: 6px 12px;
  border-radius: 8px;
  background: rgba(12, 15, 22, 0.8);
  border: 1px solid rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(8px);
  font-size: 11.5px;
  font-variant-numeric: tabular-nums;
  color: #cfd5e2;
  pointer-events: none;
}

.gv3d-hud-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  white-space: nowrap;
}

.gv3d-hud-label {
  color: #7d879b;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.gv3d-hud-sep {
  width: 1px;
  height: 12px;
  background: rgba(255, 255, 255, 0.1);
}

.gv3d-toolbar {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 10px 14px;
  padding: 10px 16px;
  background: rgba(11, 13, 19, 0.96);
  border-top: 1px solid rgba(255, 255, 255, 0.08);
  z-index: 2;
}

.gv3d-control {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: #9aa2b4;
  font-size: 12px;
}

.gv3d-control-label {
  white-space: nowrap;
}

.gv3d-control-value {
  min-width: 34px;
  text-align: right;
  font-variant-numeric: tabular-nums;
  color: #dce0ea;
  font-size: 11px;
}

.gv3d-number {
  width: 54px;
  padding: 3px 5px;
  border-radius: 5px;
  border: 1px solid rgba(255, 255, 255, 0.12);
  background: #171b24;
  color: #dce0ea;
  font-family: inherit;
  font-size: 11.5px;
  font-variant-numeric: tabular-nums;
  text-align: right;
  outline: none;
  user-select: text;
  -webkit-user-select: text;
  -moz-appearance: textfield;
  transition: border-color 0.14s ease, background-color 0.14s ease, box-shadow 0.14s ease;
}

.gv3d-number::-webkit-inner-spin-button,
.gv3d-number::-webkit-outer-spin-button {
  -webkit-appearance: none;
  margin: 0;
}

.gv3d-number:hover:not(:disabled),
.gv3d-number:focus:not(:disabled) {
  border-color: #e5484d;
  background: #1d222e;
}

.gv3d-number:focus:not(:disabled) {
  box-shadow: 0 0 0 1px rgba(229, 72, 77, 0.45);
}

.gv3d-number:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.gv3d-slider {
  -webkit-appearance: none;
  appearance: none;
  width: 88px;
  height: 4px;
  border-radius: 999px;
  background: #272d3b;
  outline: none;
  cursor: pointer;
  transition: background-color 0.14s ease;
}

.gv3d-slider:hover:not(:disabled) {
  background: #e5484d;
}

.gv3d-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 13px;
  height: 13px;
  border-radius: 50%;
  background: #dce0ea;
  border: 2px solid #141720;
  cursor: pointer;
  transition: background-color 0.14s ease, transform 0.12s ease;
}

.gv3d-slider:hover:not(:disabled)::-webkit-slider-thumb {
  background: #e5484d;
  transform: scale(1.12);
}

.gv3d-slider::-moz-range-thumb {
  width: 13px;
  height: 13px;
  border-radius: 50%;
  background: #dce0ea;
  border: 2px solid #141720;
  cursor: pointer;
  transition: background-color 0.14s ease, transform 0.12s ease;
}

.gv3d-slider:hover:not(:disabled)::-moz-range-thumb {
  background: #e5484d;
  transform: scale(1.12);
}

.gv3d-slider:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.gv3d-divider {
  width: 1px;
  height: 20px;
  background: rgba(255, 255, 255, 0.08);
}

.gv3d-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 6px 11px;
  border-radius: 6px;
  border: 1px solid rgba(255, 255, 255, 0.1);
  background: #171b24;
  color: #d6dbe6;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
}

.gv3d-btn:hover {
  background: #e5484d;
  border-color: #e5484d;
  color: #ffffff;
}

.gv3d-btn[aria-pressed="true"] {
  background: rgba(229, 72, 77, 0.18);
  border-color: #e5484d;
  color: #ffdfe0;
}

.gv3d-btn[aria-pressed="true"]:hover {
  background: #e5484d;
  border-color: #e5484d;
  color: #ffffff;
}

.gv3d-status {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  padding: 24px;
  text-align: center;
  background: rgba(6, 8, 13, 0.88);
  z-index: 3;
}

.gv3d-status[hidden] {
  display: none;
}

.gv3d-status-msg {
  max-width: 420px;
  line-height: 1.5;
  color: #cfd5e2;
}

.gv3d-status-error {
  color: #f38b8e;
}

.gv3d-stage canvas:focus-visible {
  outline: 2px solid #e5484d;
  outline-offset: -3px;
}

.gv3d-pins {
  position: absolute;
  inset: 0;
  overflow: hidden;
  pointer-events: none;
  z-index: 1;
}

.gv3d-pin {
  position: absolute;
  left: 0;
  top: 0;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 20px;
  margin: -10px 0 0 calc(-4px - var(--d, 10px) / 2);
  padding: 0 4px;
  border: 0;
  background: none;
  color: #eef1f7;
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 600;
  line-height: 1;
  white-space: nowrap;
  text-shadow: 0 1px 3px #000, 0 0 2px #000;
  cursor: pointer;
  pointer-events: auto;
}

.gv3d-pin[hidden] {
  display: none;
}

.gv3d-pin.gv3d-nameless span {
  display: none;
}

.gv3d-pin.gv3d-nameless:hover span,
.gv3d-pin.gv3d-nameless:focus-visible span {
  display: inline;
}

.gv3d-pin:hover,
.gv3d-pin:focus-visible {
  z-index: 999 !important;
}

@media (pointer: coarse) {
  .gv3d-pin {
    height: 32px;
    margin-top: -16px;
    margin-left: calc(-9px - var(--d, 10px) / 2);
    padding: 0 9px;
  }
}

.gv3d-pin i {
  flex: none;
  width: var(--d, 10px);
  height: var(--d, 10px);
  border-radius: 50%;
  background: #eef1f7;
  border: 2px solid #10131b;
}

.gv3d-pin:hover,
.gv3d-pin:focus-visible {
  color: #e5484d;
}

.gv3d-pin:hover i,
.gv3d-pin:focus-visible i {
  background: #e5484d;
}

.gv3d-card {
  position: absolute;
  top: 60px;
  right: 16px;
  width: min(270px, calc(100% - 32px));
  max-height: calc(100% - 120px);
  overflow: auto;
  padding: 10px 12px;
  border-radius: 8px;
  background: rgba(12, 15, 22, 0.88);
  border: 1px solid rgba(255, 255, 255, 0.1);
  backdrop-filter: blur(8px);
  line-height: 1.5;
  color: #cfd5e2;
  user-select: text;
  -webkit-user-select: text;
  z-index: 2;
}

.gv3d-card[hidden] {
  display: none;
}

.gv3d-card h3 {
  margin: 0 28px 4px 0;
  font-size: 12.5px;
  color: #eef1f7;
}

.gv3d-card p {
  margin: 2px 0;
}

.gv3d-card button {
  position: absolute;
  top: 6px;
  right: 6px;
  width: 26px;
  height: 26px;
  border: 0;
  border-radius: 6px;
  background: none;
  color: #9aa2b4;
  font-size: 16px;
  cursor: pointer;
}

.gv3d-card button:hover {
  background: #e5484d;
  color: #ffffff;
}

.gv3d-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 8px 12px;
}

.gv3d-menu summary {
  list-style: none;
}

.gv3d-menu summary::-webkit-details-marker {
  display: none;
}

.gv3d-menu summary::after {
  content: "\\25B4";
}

.gv3d-layers {
  position: absolute;
  bottom: calc(100% + 4px); /* over the whole toolbar, so a narrow screen never cuts it off */
  left: 50%;
  transform: translateX(-50%);
  display: grid;
  grid-template-columns: repeat(2, max-content);
  gap: 4px;
  max-height: 60vh;
  overflow: auto;
  padding: 8px;
  border-radius: 8px;
  background: rgba(12, 15, 22, 0.97);
  border: 1px solid rgba(255, 255, 255, 0.1);
}

.gv3d-layers .gv3d-btn[aria-pressed="true"] {
  background: #b9373c;
  border-color: #e5484d;
  color: #ffffff;
}

.gv3d-layers .gv3d-btn[aria-pressed="true"]::before {
  content: "\\2713";
}

.gv3d-btn:focus-visible {
  outline: 2px solid #e5484d;
  outline-offset: 2px;
}

.gv3d-btn[aria-busy="true"] {
  opacity: 0.6;
  cursor: progress;
}

.gv3d-control[hidden],
.gv3d-btn[hidden],
.gv3d-menu[hidden] {
  display: none;
}

@media (max-width: 720px) {
  .gv3d-hint {
    display: none;
  }
  .gv3d-divider {
    display: none;
  }
  .gv3d-slider {
    width: 82px;
  }
  .gv3d-corner {
    left: 10px;
    bottom: 10px;
  }
  .gv3d-hud {
    gap: 8px;
    padding: 5px 9px;
    font-size: 11px;
  }
}
`;
    document.head.appendChild(style);
  }

  function loadThree() {
    if (global.THREE && global.THREE.WebGLRenderer) {
      return Promise.resolve(global.THREE);
    }
    if (threePromise) return threePromise;

    threePromise = (async function () {
      let lastError = null;
      for (let i = 0; i < THREE_CDNS.length; i++) {
        try {
          const mod = await import(THREE_CDNS[i]);
          const THREE = mod && mod.WebGLRenderer ? mod : mod && mod.default;
          if (THREE && THREE.WebGLRenderer) {
            return THREE;
          }
        } catch (err) {
          lastError = err;
        }
      }
      threePromise = null;
      const err = new Error(
        "Could not load 3D engine (Three.js) from CDN. Check your internet connection and try again."
      );
      err.cause = lastError;
      throw err;
    })();

    return threePromise;
  }

  function resolveImageSource(src) {
    if (src === null || src === undefined || src === "") {
      return Promise.resolve(null);
    }

    if (typeof src === "string") {
      return new Promise(function (resolve, reject) {
        const img = new Image();
        if (!/^data:|^blob:/i.test(src)) {
          img.crossOrigin = "anonymous";
        }
        img.onload = function () {
          resolve(img);
        };
        img.onerror = function () {
          reject(new Error("Failed to load image texture."));
        };
        img.src = src;
      });
    }

    if (
      typeof src === "object" &&
      (src.tagName === "CANVAS" || typeof src.getContext === "function")
    ) {
      return Promise.resolve(src);
    }

    if (typeof src === "object" && src.tagName === "IMG") {
      if (src.complete && src.naturalWidth > 0) {
        return Promise.resolve(src);
      }
      return new Promise(function (resolve, reject) {
        function onLoad() {
          cleanup();
          resolve(src);
        }
        function onError() {
          cleanup();
          reject(new Error("Image element failed to load."));
        }
        function cleanup() {
          src.removeEventListener("load", onLoad);
          src.removeEventListener("error", onError);
        }
        src.addEventListener("load", onLoad);
        src.addEventListener("error", onError);
      });
    }

    return Promise.reject(
      new TypeError(
        "GeoViewer3D.open expects an HTMLImageElement, HTMLCanvasElement, or URL string."
      )
    );
  }

  function createTexture(THREE, source, isColor, maxAnisotropy) {
    if (!source) return null;
    const isCanvas =
      source.tagName === "CANVAS" || typeof source.getContext === "function";
    const tex = isCanvas
      ? new THREE.CanvasTexture(source)
      : new THREE.Texture(source);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    if ("SRGBColorSpace" in THREE && "NoColorSpace" in THREE) {
      tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    }
    if (maxAnisotropy) {
      tex.anisotropy = Math.min(8, maxAnisotropy);
    }
    tex.needsUpdate = true;
    return tex;
  }

  function buildStarfield(THREE) {
    const count = 2400;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);

    // Deterministic LCG so the starfield looks clean and consistent
    let seed = 1337;
    function rand() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }

    for (let i = 0; i < count; i++) {
      const u = rand();
      const v = rand();
      const theta = u * Math.PI * 2;
      const phi = Math.acos(2 * v - 1);
      const r = 70 + rand() * 50;

      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.cos(phi);
      positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);

      const brightness = 0.45 + Math.pow(rand(), 2.2) * 0.55;
      const tint = rand();
      if (tint < 0.2) {
        // Cool blue-white star
        colors[i * 3] = brightness * 0.78;
        colors[i * 3 + 1] = brightness * 0.88;
        colors[i * 3 + 2] = brightness;
      } else if (tint > 0.88) {
        // Subtle warm star
        colors[i * 3] = brightness;
        colors[i * 3 + 1] = brightness * 0.9;
        colors[i * 3 + 2] = brightness * 0.76;
      } else {
        colors[i * 3] = brightness;
        colors[i * 3 + 1] = brightness;
        colors[i * 3 + 2] = brightness;
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.PointsMaterial({
      size: 0.38,
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      sizeAttenuation: true,
      depthWrite: false,
    });

    const points = new THREE.Points(geo, mat);
    return { points: points, geometry: geo, material: mat };
  }

  function buildLatLonGrid(THREE) {
    const group = new THREE.Group();
    const majorPositions = [];
    const minorPositions = [];

    function pushCircle(target, latDeg, segments) {
      const lat = (latDeg * Math.PI) / 180;
      const y = Math.sin(lat);
      const r = Math.cos(lat);
      for (let i = 0; i < segments; i++) {
        const a0 = (i / segments) * Math.PI * 2;
        const a1 = ((i + 1) / segments) * Math.PI * 2;
        target.push(
          Math.cos(a0) * r,
          y,
          Math.sin(a0) * r,
          Math.cos(a1) * r,
          y,
          Math.sin(a1) * r
        );
      }
    }

    function pushMeridian(target, lonDeg, segments) {
      const lon = (lonDeg * Math.PI) / 180;
      const cosL = Math.cos(lon);
      const sinL = Math.sin(lon);
      for (let i = 0; i < segments; i++) {
        const p0 = -Math.PI / 2 + (i / segments) * Math.PI;
        const p1 = -Math.PI / 2 + ((i + 1) / segments) * Math.PI;
        target.push(
          Math.cos(p0) * cosL,
          Math.sin(p0),
          Math.cos(p0) * sinL,
          Math.cos(p1) * cosL,
          Math.sin(p1),
          Math.cos(p1) * sinL
        );
      }
    }

    for (let lat = -60; lat <= 60; lat += 30) {
      pushCircle(lat === 0 ? majorPositions : minorPositions, lat, 96);
    }
    for (let lon = 0; lon < 360; lon += 30) {
      pushMeridian(lon === 0 ? majorPositions : minorPositions, lon, 64);
    }

    const minorGeo = new THREE.BufferGeometry();
    minorGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(minorPositions, 3)
    );
    const minorMat = new THREE.LineBasicMaterial({
      color: 0xd8e0f0,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    group.add(new THREE.LineSegments(minorGeo, minorMat));

    const majorGeo = new THREE.BufferGeometry();
    majorGeo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(majorPositions, 3)
    );
    const majorMat = new THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    });
    group.add(new THREE.LineSegments(majorGeo, majorMat));

    group.visible = false;
    return {
      group: group,
      geometries: [minorGeo, majorGeo],
      materials: [minorMat, majorMat],
    };
  }


  const NOISE = [
    "float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }",
    "float noise(vec3 x) {",
    "  vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);",
    "  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),",
    "             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);",
    "}",
    "float fbm(vec3 p) { return 0.55 * noise(p) + 0.3 * noise(p * 2.13) + 0.15 * noise(p * 4.37); }",
  ].join("\n");

  const SURFACE_VERTEX = [
    "uniform sampler2D uHeight;",
    "uniform float uDisplace, uBias;",
    "varying vec3 vDir, vWorld;",
    "void main() {",
    "  vec3 d = normalize(position);",
    "  vec2 st = vec2(atan(-d.z, d.x) / 6.2831853 + 0.5, asin(clamp(d.y, -1.0, 1.0)) / 3.14159265 + 0.5);",
    "  float h = uDisplace > 0.0 ? textureLod(uHeight, st, 2.0).r : 0.0;",
    "  vec4 wp = modelMatrix * vec4(d * (1.0 + uBias + uDisplace * h), 1.0);",
    "  vDir = d; vWorld = wp.xyz;",
    "  gl_Position = projectionMatrix * viewMatrix * wp;",
    "}",
  ].join("\n");

  // Everything is worked out per pixel from the direction from the centre, so there is no seam at the map edge and
  // nothing pinches at the poles. Normals come from the height picture at its full size.
  const SURFACE_FRAGMENT = [
    "uniform sampler2D uMap, uHeight, uSea, uOverlay, uLines;",
    "uniform float uHasHeight, uRelief, uHasOverlay, uHasLines, uMagma, uNight, uAirAmount;",
    "uniform int uSeaMode;",
    "uniform vec3 uSunDir, uAir;",
    "varying vec3 vDir, vWorld;",
    NOISE,
    "vec2 gx, gy;",
    "float heightAt(vec2 st) { return pow(textureGrad(uHeight, st, gx, gy).r, 0.7); }",
    "void main() {",
    "  vec3 d = normalize(vDir);",
    "  float c = max(length(d.xz), 0.02);",
    "  float u = atan(-d.z, d.x) / 6.2831853 + 0.5;",
    "  float v = asin(clamp(d.y, -1.0, 1.0)) / 3.14159265 + 0.5;",
    // two ways to count u: take the one with no jump here, so mip levels stay right across 180°
    "  float u1 = fract(u), u2 = fract(u + 0.5) - 0.5;",
    "  float uu = fwidth(u1) <= fwidth(u2) + 1e-6 ? u1 : u2;",
    "  gx = vec2(dFdx(uu), dFdx(v)); gy = vec2(dFdy(uu), dFdy(v));",
    "  float px = length(fwidth(d));",
    // the map's cells are bigger than pixels up close: wobble the look-up so coasts are not stair steps
    "  vec2 wob = vec2(fbm(d * 120.0), fbm(d * 120.0 + 31.7)) - 0.5;",
    "  vec2 st = vec2(u + wob.x * 0.011 / (6.2831853 * max(c, 0.15)), v + wob.y * 0.011 / 3.14159265);",
    "  vec3 col = textureGrad(uMap, st, gx, gy).rgb;",
    "  float raw = uHasHeight > 0.5 ? textureGrad(uHeight, st, gx, gy).r : 0.0;",
    "  float low = uHasHeight * (1.0 - smoothstep(0.002, 0.009, raw));",
    "  float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));",
    "  float sea = 0.0;",
    "  if (uSeaMode == 1) sea = smoothstep(0.35, 0.65, textureGrad(uSea, st, gx, gy).r);",
    "  else if (uSeaMode == 2) sea = low;",
    "  else if (uSeaMode == 3) sea = low * smoothstep(1.3, 1.9, col.b / (col.r + 0.004)) * (1.0 - smoothstep(0.25, 0.45, lum));",
    "  float hot = smoothstep(4.5, 6.5, col.r / (col.g + 0.01)) * smoothstep(0.45, 0.7, col.r);",
    "  float magma = uMagma * (uSeaMode == 1 ? max(sea, hot) : hot);",
    "  float land = 1.0 - max(sea, magma);",
    "  float near = 1.0 - smoothstep(0.1, 1.3, length(cameraPosition) - 1.0);",
    "  col *= 1.0 + (fbm(d * 520.0) - 0.5) * 0.28 * near * land + ((fbm(d * 38.0) - 0.5) * 0.16 + (fbm(d * 7.0) - 0.5) * 0.2) * land;",
    "  vec3 east = vec3(d.z, 0.0, -d.x) / c;",
    "  vec3 north = cross(d, east);",
    "  vec3 n = d;",
    "  if (uHasHeight > 0.5 && uRelief > 0.0) {",
    "    float e = 1.4 / 2048.0;",
    "    float du = e / (2.0 * max(c, 0.1));",
    "    float dx = heightAt(st + vec2(du, 0.0)) - heightAt(st - vec2(du, 0.0));",
    "    float dy = heightAt(st + vec2(0.0, e)) - heightAt(st - vec2(0.0, e));",
    "    float k = uRelief * 0.5 / (2.0 * e * 3.14159265) * smoothstep(0.03, 0.2, c);",
    "    n = normalize(d - (east * dx + north * dy) * k * land);",
    "  }",
    // fine grain on the ground, so it stays solid close up
    "  vec2 grain = vec2(noise(d * 430.0), noise(d * 430.0 + 9.2)) - 0.5;",
    "  n = normalize(n + (east * grain.x + north * grain.y) * 0.32 * near * land);",
    "  vec3 L = normalize(uSunDir);",
    "  vec3 V = normalize(cameraPosition - vWorld);",
    "  float ndl = dot(d, L);",
    "  float day = smoothstep(-0.09, 0.24, ndl);",
    "  vec4 over = uHasOverlay > 0.5 ? textureGrad(uOverlay, vec2(u, v), gx, gy) : vec4(0.0);",
    "  col = mix(col, over.rgb, over.a);",
    "  float diffuse = day * clamp(0.3 + 0.8 * max(ndl, 0.0) + 1.1 * (dot(n, L) - ndl), 0.04, 1.5);",
    "  vec3 lit = col * (vec3(1.08, 1.04, 0.98) * diffuse + vec3(0.018, 0.022, 0.034) + 0.22 * over.a);",
    "  float amt = min(uAirAmount, 1.0);",
    "  float dusk = smoothstep(-0.1, 0.06, ndl) * (1.0 - smoothstep(0.06, 0.3, ndl));",
    "  lit *= mix(vec3(1.0), vec3(1.35, 0.82, 0.55), dusk * amt);",
    "  float ndv = max(dot(d, V), 0.0);",
    "  if (sea > 0.0) {",
    // sun glint and a little sky in the liquid. Ripples tilt it, and fade out before they get as small as pixels;
    // the grid of the noise is turned so it never lines up into squares
    "    mat3 turn = mat3(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);",
    "    vec3 p = turn * d * 700.0, q = turn * (turn * d) * 1600.0;",
    "    vec3 wave = (vec3(noise(p), noise(p + 5.1), noise(p + 11.3)) - 0.5) * (1.0 - smoothstep(0.15, 0.6, px * 700.0))",
    "      + (vec3(noise(q), noise(q + 7.7), noise(q + 3.9)) - 0.5) * 0.5 * (1.0 - smoothstep(0.15, 0.6, px * 1600.0));",
    "    vec3 w = normalize(d + wave * 0.11);",
    // a wide soft patch, drawn out along the sun-to-eye line when the sun is low
    "    float low = 1.0 - max(ndl, 0.0);",
    "    vec3 H = normalize(L + V);",
    "    vec3 off = H - w * dot(w, H);",
    // left unnormalised: it shrinks to nothing straight under the eye, so there is no pinwheel there
    "    float along = dot(off, V - d * dot(d, V));",
    "    float s = 1.0 + 3.0 * low * low;",
    "    float r2 = dot(off, off) - along * along * (1.0 - 1.0 / (s * s));",
    "    float glint = (0.18 * exp(-r2 / 0.04) + 0.05 * exp(-r2 / 0.18)) * (1.0 + 1.5 * low * low * low);",
    "    vec3 sun = mix(vec3(1.0, 0.9, 0.72), vec3(1.0, 0.58, 0.3), low * low * amt);",
    "    vec3 hue = col / max(max(col.r, col.g), max(col.b, 0.001));",
    "    lit += sun * mix(vec3(1.0), hue, 0.4) * glint * day * sea * (1.0 - over.a);",
    "    lit = mix(lit, uAir * day * 0.55, sea * amt * pow(1.0 - ndv, 4.0) * 0.7);",
    "  }",
    "  if (magma > 0.0) {",
    "    float flow = fbm(d * 14.0 + fbm(d * 33.0) * 1.2);",
    "    float crack = 1.0 - smoothstep(0.0, 0.07, abs(noise(d * 55.0 + flow * 3.0) - 0.5));",
    "    vec3 glow = col * mix(vec3(0.55, 0.4, 0.4), vec3(1.05, 1.45, 1.1), smoothstep(0.3, 0.72, flow));",
    "    glow = mix(glow, vec3(1.0, 0.55, 0.08), crack * 0.32 * smoothstep(0.35, 0.65, noise(d * 9.0)));",
    "    lit = mix(lit, glow, magma * (1.0 - over.a));",
    "  }",
    // ground next to magma catches its light at night
    "  else if (uMagma > 0.5) lit += vec3(0.02, 0.004, 0.0) * (1.0 - day);",
    // a very faint light at night, on land more than liquid, so coasts can just be made out; only lifts what is darker
    "  lit = max(lit, mix(vec3(0.0012, 0.0018, 0.0032), vec3(0.0045, 0.0055, 0.0075) + col * 0.012, land) * (uNight * (1.0 - day)));",
    // close up, night is lifted like bright moonlight so the ground can be read; from far away it stays night
    "  float hill = clamp(1.0 + 1.4 * dot(n - d, north - east), 0.6, 1.5);",
    "  lit = max(lit, (vec3(0.006, 0.008, 0.012) + col * vec3(0.2, 0.25, 0.36)) * hill * (near * (1.0 - day)));",
    "  float haze = uAirAmount * (0.035 + 0.6 * pow(1.0 - ndv, 2.6));",
    "  lit = mix(lit, uAir * (day * 0.82 + 0.008), clamp(haze, 0.0, 0.9) * (1.0 - 0.75 * magma));",
    "  if (uHasLines > 0.5) { vec4 ink = textureGrad(uLines, vec2(u, v), gx, gy); lit = mix(lit, ink.rgb, ink.a); }",
    "  gl_FragColor = vec4(lit, 1.0);",
    "  #include <colorspace_fragment>",
    "}",
  ].join("\n");

  // One soft shell: brightness falls off with how high above the ground the line of sight passes.
  const SKY_VERTEX = [
    "varying vec3 vWorld;",
    "void main() {",
    "  vec4 wp = modelMatrix * vec4(position, 1.0);",
    "  vWorld = wp.xyz;",
    "  gl_Position = projectionMatrix * viewMatrix * wp;",
    "}",
  ].join("\n");
  const SKY_FRAGMENT = [
    "uniform vec3 uSunDir, uAir;",
    "uniform float uAirAmount, uThick, uScale;",
    "varying vec3 vWorld;",
    "void main() {",
    "  vec3 ro = cameraPosition / uScale;",
    "  vec3 rd = normalize(vWorld - cameraPosition);",
    "  vec3 p = ro + rd * max(-dot(ro, rd), 0.0);",
    "  float up = max(length(p) - 1.0, 0.0);",
    "  float a = exp(-up / uThick) * (1.0 - smoothstep(3.0 * uThick, 5.8 * uThick, up));",
    "  float ndl = dot(normalize(p), normalize(uSunDir));",
    "  float day = smoothstep(-0.28, 0.32, ndl);",
    "  vec3 tint = mix(uAir * vec3(1.5, 0.75, 0.45), uAir, smoothstep(-0.1, 0.3, ndl));",
    "  gl_FragColor = vec4(tint, clamp(uAirAmount * a * (0.02 + 0.92 * day), 0.0, 1.0));",
    "  #include <colorspace_fragment>",
    "}",
  ].join("\n");

  function buildSurface(THREE) {
    return new THREE.ShaderMaterial({
      uniforms: {
        uMap: { value: null },
        uHeight: { value: null },
        uSea: { value: null },
        uOverlay: { value: null },
        uLines: { value: null },
        uHasHeight: { value: 0 },
        uHasOverlay: { value: 0 },
        uOnSea: { value: 1 }, // for the model alone
        uHasLines: { value: 0 },
        uDisplace: { value: 0 },
        uBias: { value: 0 },
        uRelief: { value: 0 },
        uMagma: { value: 1 },
        uNight: { value: 1 },
        uSeaMode: { value: 3 },
        uSunDir: { value: new THREE.Vector3(1, 0.35, 1).normalize() },
        uAir: { value: new THREE.Color(SKIES.water) },
        uAirAmount: { value: 0.75 },
      },
      vertexShader: SURFACE_VERTEX,
      fragmentShader: SURFACE_FRAGMENT,
    });
  }

  function buildAtmosphere(THREE, surface) {
    const geo = new THREE.SphereGeometry(1, 96, 48);
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uSunDir: surface.uniforms.uSunDir,
        uAir: surface.uniforms.uAir,
        uAirAmount: surface.uniforms.uAirAmount,
        uThick: { value: 0.011 },
        uScale: { value: 1 },
      },
      vertexShader: SKY_VERTEX,
      fragmentShader: SKY_FRAGMENT,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(geo, mat);
    return { mesh: mesh, geometry: geo, material: mat };
  }

  function createOverlayDOM() {
    const overlay = document.createElement("div");
    overlay.id = OVERLAY_ID;
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-label", "3D Globe Viewer");

    overlay.innerHTML = [
      '<div class="gv3d-stage">',
      '  <div class="gv3d-topbar">',
      '    <div class="gv3d-title">3D Globe <span class="gv3d-hint">Drag to orbit · Right/Shift-drag to tilt · Scroll/pinch to zoom · Click a place · Double click to fly · Esc to close</span></div>',
      '    <div class="gv3d-top-actions">',
      '      <button type="button" class="gv3d-compass" data-action="north" aria-label="Reset North and horizon" title="Reset North (compass)">',
      '        <svg viewBox="0 0 24 24" aria-hidden="true">',
      '          <polygon class="gv3d-needle-n" points="12,3 15,12 12,10.5 9,12" fill="#e5484d"/>',
      '          <polygon points="12,21 9,12 12,13.5 15,12" fill="#7c8599"/>',
      '          <circle cx="12" cy="12" r="1.4" fill="#e6e8ee"/>',
      "        </svg>",
      "      </button>",
      '      <button type="button" class="gv3d-close-x" data-action="close" aria-label="Close 3D viewer" title="Close (Esc)">&times;</button>',
      "    </div>",
      "  </div>",
      '  <div class="gv3d-corner">',
      '  <div class="gv3d-sky-note" hidden></div>',
      '  <div class="gv3d-key" role="group" aria-label="Legend"></div>',
      '  <div class="gv3d-hud" aria-live="off">',
      '    <span class="gv3d-hud-item"><span class="gv3d-hud-label">Pos</span><span data-hud="latlon">--</span></span>',
      '    <span class="gv3d-hud-sep" aria-hidden="true"></span>',
      '    <span class="gv3d-hud-item"><span class="gv3d-hud-label">Alt</span><span data-hud="alt">--</span></span>',
      '    <span class="gv3d-hud-sep" aria-hidden="true"></span>',
      '    <span class="gv3d-hud-item"><span class="gv3d-hud-label">Tilt</span><span data-hud="tilt">0&deg;</span></span>',
      "  </div>",
      "  </div>",
      '  <div class="gv3d-pins"></div>',
      '  <div class="gv3d-card" role="status" aria-live="polite" hidden></div>',
      '  <div class="gv3d-status">',
      '    <div class="gv3d-status-msg">Loading 3D globe...</div>',
      "  </div>",
      "</div>",
      '<div class="gv3d-toolbar">',
      '  <div class="gv3d-group">',
      '  <label class="gv3d-control" title="Terrain relief exaggeration">',
      '    <span class="gv3d-control-label">Relief</span>',
      '    <input type="range" class="gv3d-slider" data-control="relief" min="0" max="1.50" step="0.01" value="' +
        DEFAULTS.relief +
        '">',
      '    <input type="number" class="gv3d-number" data-value="relief" min="0" max="10" step="0.01" value="' +
        DEFAULTS.relief.toFixed(2) +
        '" aria-label="Terrain relief value" title="Type a relief value (0 to 10)">',
      "  </label>",
      '  <label class="gv3d-control" title="Sun azimuth angle">',
      '    <span class="gv3d-control-label">Sun</span>',
      '    <input type="range" class="gv3d-slider" data-control="sun" min="0" max="360" step="1" value="' +
        DEFAULTS.sunAngle +
        '">',
      '    <span class="gv3d-control-value" data-value="sun">' +
        DEFAULTS.sunAngle +
        "&deg;</span>",
      "  </label>",
      '  <label class="gv3d-control" data-time hidden>',
      '    <span class="gv3d-control-label" data-name="time">Year</span>',
      '    <input type="range" class="gv3d-slider" data-control="time" min="0" step="10">',
      '    <span class="gv3d-control-value" data-value="time"></span>',
      "  </label>",
      '  <label class="gv3d-control" data-season title="Time of year, from the planet\'s axial tilt" hidden>',
      '    <span class="gv3d-control-label">Season</span>',
      '    <input type="range" class="gv3d-slider" data-control="season" min="0" max="1" step="0.01" value="0">',
      '    <span class="gv3d-control-value" data-value="season"></span>',
      "  </label>",
      "  </div>",
      '  <span class="gv3d-divider" aria-hidden="true"></span>',
      '  <div class="gv3d-group">',
      '  <details class="gv3d-menu" hidden>',
      '    <summary class="gv3d-btn">Layer: <b></b> </summary>',
      '    <div class="gv3d-layers" role="group" aria-label="Layers"></div>',
      "  </details>",
      '  <button type="button" class="gv3d-btn" data-action="play" hidden>Play / pause history</button>',
      '  <button type="button" class="gv3d-btn" data-action="model" aria-pressed="false" hidden></button>',
      '  <button type="button" class="gv3d-btn" data-action="spin" aria-pressed="false">Auto-spin</button>',
      '  <button type="button" class="gv3d-btn" data-action="grid" aria-pressed="false">Lat/Lon grid</button>',
      '  <button type="button" class="gv3d-btn" data-action="north">Reset north</button>',
      '  <button type="button" class="gv3d-btn" data-action="reset">Reset view</button>',
      '  <button type="button" class="gv3d-btn" data-action="fit" hidden></button>',
      '  <button type="button" class="gv3d-btn" data-action="close">Close</button>',
      "  </div>",
      "</div>",
    ].join("\n");

    document.body.appendChild(overlay);
    return {
      overlay: overlay,
      stage: overlay.querySelector(".gv3d-stage"),
      status: overlay.querySelector(".gv3d-status"),
      statusMsg: overlay.querySelector(".gv3d-status-msg"),
      compassSvg: overlay.querySelector(".gv3d-compass svg"),
      hudLatLon: overlay.querySelector('[data-hud="latlon"]'),
      hudAlt: overlay.querySelector('[data-hud="alt"]'),
      hudTilt: overlay.querySelector('[data-hud="tilt"]'),
      pins: overlay.querySelector(".gv3d-pins"),
      skyNote: overlay.querySelector(".gv3d-sky-note"),
      card: overlay.querySelector(".gv3d-card"),
      layers: overlay.querySelector(".gv3d-layers"),
      menu: overlay.querySelector(".gv3d-menu"),
      menuName: overlay.querySelector(".gv3d-menu summary b"),
      key: overlay.querySelector(".gv3d-key"),
      fitBtn: overlay.querySelector('[data-action="fit"]'),
      season: overlay.querySelector("[data-season]"),
      seasonSlider: overlay.querySelector('[data-control="season"]'),
      time: overlay.querySelector("[data-time]"),
      timeSlider: overlay.querySelector('[data-control="time"]'),
      timeName: overlay.querySelector('[data-name="time"]'),
      timeVal: overlay.querySelector('[data-value="time"]'),
      seasonVal: overlay.querySelector('[data-value="season"]'),
      reliefSlider: overlay.querySelector('[data-control="relief"]'),
      reliefVal: overlay.querySelector('[data-value="relief"]'),
      sunSlider: overlay.querySelector('[data-control="sun"]'),
      sunVal: overlay.querySelector('[data-value="sun"]'),
      modelBtn: overlay.querySelector('[data-action="model"]'),
      spinBtn: overlay.querySelector('[data-action="spin"]'),
      gridBtn: overlay.querySelector('[data-action="grid"]'),
      northBtns: overlay.querySelectorAll('[data-action="north"]'),
      resetBtn: overlay.querySelector('[data-action="reset"]'),
      closeBtns: overlay.querySelectorAll('[data-action="close"]'),
    };
  }

  function showStatus(dom, message, isError) {
    if (!dom || !dom.status || !dom.statusMsg) return;
    dom.status.hidden = false;
    dom.statusMsg.textContent = message;
    dom.statusMsg.classList.toggle("gv3d-status-error", Boolean(isError));
  }

  function hideStatus(dom) {
    if (!dom || !dom.status) return;
    dom.status.hidden = true;
  }

  function formatLatLon(lat, lon) {
    const latDir = lat >= 0 ? "N" : "S";
    const lonDir = lon >= 0 ? "E" : "W";
    return (
      Math.abs(lat).toFixed(2) +
      "\u00b0 " +
      latDir +
      ", " +
      Math.abs(lon).toFixed(2) +
      "\u00b0 " +
      lonDir
    );
  }

  function formatAltitude(altUnits) {
    const km = Math.max(0, altUnits * EARTH_RADIUS_KM);
    if (km >= 1000) {
      return Math.round(km).toLocaleString() + " km";
    }
    return Math.round(km) + " km";
  }

  function seasonName(v) {
    return ["Spring", "Summer", "Autumn", "Winter"][Math.round(v * 4) % 4] + " (N)";
  }

  function updateSun(s) {
    if (!s || !s.globeMat) return;
    const tilt = s.opts.tilt;
    const decl = Number.isFinite(tilt)
      ? Math.asin(Math.sin((tilt * Math.PI) / 180) * Math.sin(s.season * Math.PI * 2))
      : (LEGACY_DECLINATION * Math.PI) / 180;
    const rad = (s.sunAngle * Math.PI) / 180;
    s.globeMat.uniforms.uSunDir.value.set(
      Math.cos(decl) * Math.cos(rad),
      Math.sin(decl),
      Math.cos(decl) * Math.sin(rad)
    );
  }

  function updateRelief(s) {
    if (!s || !s.globeMat) return;
    const m = getReliefMetrics(s.relief, s.hasHeight);
    const u = s.globeMat.uniforms;
    u.uRelief.value = m.active;
    u.uDisplace.value = m.displace;
    u.uBias.value = m.bias;
    if (s.model) s.model.setHeight(s.relief);
    if (s.atmo) {
      // the air stays at the ground: an exaggerated peak may stick out of it
      const scale = clamp(m.peakRadius - 0.01, 1.0, 1.02);
      s.atmo.mesh.material.uniforms.uScale.value = scale;
      s.atmo.mesh.scale.setScalar(scale * (1 + 6 * s.atmo.material.uniforms.uThick.value));
    }
    if (s.grid && s.grid.group) {
      const gridScale = Math.max(1.006, m.peakRadius + 0.012);
      s.grid.group.scale.set(gridScale, gridScale, gridScale);
    }
    s.pinList.forEach(function (pin) {
      pin.radius = surfaceRadius(s, pin.data.lat, pin.data.lon) + 0.004;
    });
  }

  // -- moons and rings -----------------------------------------------------------------------------------------

  // True distances (Earth's Moon: 60 radii) would put a moon out of sight, so they are squeezed, keeping their order.
  function moonDistance(d) {
    return 1.5 + 0.55 * Math.log(1 + Math.max(0, d - 1));
  }

  // A wide lens stretches a ball near the edge of the picture into an egg. Each moon's outline is drawn as it would
  // look in the middle of the picture (turned there, then put back where it is); its depth stays the true one.
  const MOON_VERTEX = [
    "varying vec3 vN;",
    "void main() {",
    "  vN = normalize(mat3(modelMatrix) * normal);",
    "  vec4 p = modelViewMatrix * vec4(position, 1.0);",
    "  gl_Position = projectionMatrix * p;",
    "  vec3 c = modelViewMatrix[3].xyz, u = normalize(c);",
    "  if (u.z < 0.0) {",
    "    vec3 r = p.xyz - c, k = cross(u, vec3(0.0, 0.0, -1.0));",
    "    r = r * -u.z + cross(k, r) + k * dot(k, r) / (1.0 - u.z);",
    "    vec4 mid = projectionMatrix * vec4(c, 1.0);",
    "    vec2 lens = vec2(projectionMatrix[0][0], projectionMatrix[1][1]);",
    "    gl_Position.xy = (mid.xy / mid.w + lens * r.xy / (length(c) - r.z)) * gl_Position.w;",
    "  }",
    "}",
  ].join("\n");

  function dropSky(s) {
    (s.sky || []).forEach(function (mesh) {
      s.scene.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.dispose();
    });
    s.sky = [];
  }

  // How far back the camera must be, looking at the current place, for every ring edge and moon to be on screen.
  function fitAltitude(s) {
    const theta = s.targetTheta, phi = s.targetPhi;
    const f = [Math.sin(phi) * Math.sin(theta), Math.cos(phi), Math.sin(phi) * Math.cos(theta)];
    const right = [Math.cos(theta), 0, -Math.sin(theta)];
    const up = [-Math.cos(phi) * Math.sin(theta), Math.sin(phi), -Math.cos(phi) * Math.cos(theta)];
    const tanV = Math.tan((s.camera.fov * Math.PI) / 360);
    const tanH = tanV * s.camera.aspect;
    const dot = function (a, b) {
      return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    let far = 0;
    const need = function (p, size) {
      far = Math.max(far, dot(p, f) + Math.max((Math.abs(dot(p, right)) + size) / (0.94 * tanH), (Math.abs(dot(p, up)) + size) / (0.82 * tanV)));
    };
    s.sky.forEach(function (mesh) {
      const outer = mesh.geometry.parameters.outerRadius;
      if (outer) {
        for (let i = 0; i < 32; i++) need([outer * Math.cos((i * Math.PI) / 16), 0, outer * Math.sin((i * Math.PI) / 16)], 0);
      } else {
        need(mesh.position.toArray(), mesh.geometry.parameters.radius);
      }
    });
    return far - 1;
  }

  // Never further than where the planet still fills about a third of the height.
  function fitSky(s, most) {
    s.targetAltitude = clamp(fitAltitude(s), Math.min(s.targetAltitude, most), most);
  }

  function buildSky(s) {
    const THREE = s.THREE;
    dropSky(s);
    const rings = s.opts.rings;
    if (rings && rings.outer > rings.inner) {
      const mat = new THREE.ShaderMaterial({
        uniforms: {
          uInner: { value: rings.inner },
          uOuter: { value: rings.outer },
          uAlpha: { value: clamp(1 - Math.exp(-rings.depth), 0.12, 0.92) },
        },
        vertexShader:
          "varying float vR; void main() { vR = length(position.xy); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
        fragmentShader: [
          "uniform float uInner; uniform float uOuter; uniform float uAlpha; varying float vR;",
          "void main() {",
          "  float x = (vR - uInner) / (uOuter - uInner);",
          "  float band = 0.75 + 0.25 * sin(x * 47.0) * sin(x * 13.0 + 1.0);",
          "  float edge = smoothstep(0.0, 0.04, x) * smoothstep(1.0, 0.96, x);",
          "  gl_FragColor = vec4(vec3(0.82, 0.76, 0.66) * band, uAlpha * edge * band);",
          "}",
        ].join("\n"),
        side: THREE.DoubleSide,
        transparent: true,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(new THREE.RingGeometry(rings.inner, rings.outer, 160, 1), mat);
      ring.rotation.x = -Math.PI / 2; // over the equator
      s.scene.add(ring);
      s.sky.push(ring);
    }
    (s.opts.moons || []).forEach(function (moon, i) {
      const mat = new THREE.ShaderMaterial({
        uniforms: { uSunDir: s.globeMat.uniforms.uSunDir },
        vertexShader: MOON_VERTEX,
        fragmentShader:
          "uniform vec3 uSunDir; varying vec3 vN; void main() { float d = max(dot(vN, uSunDir), 0.0); gl_FragColor = vec4(vec3(0.62, 0.6, 0.57) * (0.12 + 0.88 * d), 1.0); }",
      });
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(clamp(moon.radius, 0.025, 0.9), 32, 16), mat);
      const d = moonDistance(moon.distance);
      // to one side and the other, never straight in front of the planet or hidden behind it
      const at = s.theta + (i % 2 ? -1 : 1) * [1.6, 2.3, 1.0][Math.floor(i / 2) % 3] + 0.11 * Math.floor(i / 6);
      const lean = ((moon.tilt || 0) * Math.PI) / 180;
      mesh.position.set(d * Math.sin(at), d * Math.sin(lean) * Math.sin(at), d * Math.cos(at) * Math.cos(lean));
      mesh.name = moon.name || "";
      s.scene.add(mesh);
      s.sky.push(mesh);
    });
    const what = [(s.opts.moons || []).length ? "moons" : "", rings && rings.outer > rings.inner ? "rings" : ""];
    s.dom.fitBtn.hidden = !s.sky.length;
    s.dom.fitBtn.textContent = "Fit " + what.filter(Boolean).join(" and ");
    s.dom.skyNote.hidden = !s.sky.length;
    s.dom.skyNote.textContent = [
      s.opts.rings ? "Rings are true to size." : "",
      (s.opts.moons || []).length ? "Moons: sizes true (tiny ones drawn larger), distances drawn much nearer than true." : "",
    ].join(" ").trim();
    // step back once, a little, so that what circles the planet shows; the button goes the whole way
    if (s.sky.length && !s.skySeen) {
      s.skySeen = true;
      fitSky(s, Math.max(s.targetAltitude, 3.2));
    }
  }

  // -- places: height, picking, the card, pins, borders, layers --------------------------------------------

  // Grey value (0..1) of a picture at a place, or null when it cannot be read. Each picture is read once, at half
  // size, so that hovering does not fetch it back from the graphics card every time.
  function sample(s, src, lat, lon) {
    if (!src) return null;
    let data = s.pixels.get(src);
    if (!data) {
      try {
        const c = document.createElement("canvas");
        c.width = 1024;
        c.height = 512;
        const g = c.getContext("2d", { willReadFrequently: true });
        g.imageSmoothingEnabled = false;
        g.drawImage(src, 0, 0, c.width, c.height);
        data = g.getImageData(0, 0, c.width, c.height).data;
      } catch (_) {
        return null;
      }
      s.pixels.set(src, data);
    }
    const x = clamp(Math.floor(((lon + 180) / 360) * 1024), 0, 1023);
    const y = clamp(Math.floor(((90 - lat) / 180) * 512), 0, 511);
    return data[(y * 1024 + x) * 4] / 255;
  }

  function heightAt(s, lat, lon) {
    return sample(s, s.heightSource, lat, lon);
  }

  function surfaceRadius(s, lat, lon) {
    if (s.model) return s.model.radius(lat, lon);
    const m = getReliefMetrics(s.relief, s.hasHeight);
    return 1 + m.bias + m.displace * (m.displace ? heightAt(s, lat, lon) || 0 : 0);
  }

  function isLiquid(s, lat, lon, height) {
    if (s.opts.liquid === "none") return false;
    if (s.seaSource) return sample(s, s.seaSource, lat, lon) > 0.5;
    return height === 0;
  }

  function placeAt(s, lat, lon, pin) {
    const h = heightAt(s, lat, lon);
    const scale = Number.isFinite(s.opts.heightMetres) ? s.opts.heightMetres : 9000;
    return {
      lat: lat,
      lon: lon,
      height: h === null ? null : Math.round(h * scale),
      liquid: isLiquid(s, lat, lon, h),
      pin: pin || null,
    };
  }

  // Where the line of sight through a screen point meets the ground, as {lat, lon}, or null.
  function hitAt(s, clientX, clientY) {
    if (!s || !s.renderer || !s.camera) return null;
    const rect = s.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    s._ndc.set(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1
    );
    s._raycaster.setFromCamera(s._ndc, s.camera);
    const origin = s._raycaster.ray.origin;
    const dir = s._raycaster.ray.direction;
    const b = origin.dot(dir);
    let radius = s.model ? 1 : 1 + getReliefMetrics(s.relief, s.hasHeight).bias;
    let out = null;
    for (let pass = 0; pass < 2; pass++) {
      const disc = b * b - origin.dot(origin) + radius * radius;
      const t = -b - Math.sqrt(disc);
      if (disc < 0 || t < 0) break;
      const hit = s._vHit.copy(origin).addScaledVector(dir, t).normalize();
      out = {
        lat: (Math.asin(clamp(hit.y, -1, 1)) * 180) / Math.PI,
        lon: (Math.atan2(-hit.z, hit.x) * 180) / Math.PI,
      };
      radius = surfaceRadius(s, out.lat, out.lon);
    }
    return out;
  }

  function describe(place) {
    const bits = [formatLatLon(place.lat, place.lon)];
    if (place.liquid) bits.push("sea");
    else if (place.height !== null) bits.push(place.height.toLocaleString() + " m");
    return bits;
  }

  function hideCard(s) {
    s.pickToken += 1;
    s.dom.card.hidden = true;
    s.dom.card.textContent = "";
  }

  function fillCard(s, title, lines) {
    const card = s.dom.card;
    card.textContent = "";
    const x = document.createElement("button");
    x.type = "button";
    x.textContent = "\u00d7";
    x.setAttribute("aria-label", "Close place details");
    x.onclick = function () {
      hideCard(s);
    };
    const h = document.createElement("h3");
    h.textContent = title;
    card.append(x, h);
    lines.forEach(function (line) {
      const p = document.createElement("p");
      p.textContent = String(line);
      card.appendChild(p);
    });
    card.hidden = false;
  }

  function pick(s, lat, lon, pin) {
    const place = placeAt(s, lat, lon, pin);
    const where = describe(place);
    const title = (pin && pin.label) || where[0];
    const own = pin && pin.label ? [where.join(" \u00b7 ")] : where.slice(1); // when the page has no words
    const base = pin && pin.label ? [where[0]] : [];
    hideCard(s);
    fillCard(s, title, s.opts.onPick ? base : own);
    if (!s.opts.onPick) return;
    const token = s.pickToken;
    Promise.resolve()
      .then(function () {
        return s.opts.onPick(place);
      })
      .then(function (answer) {
        if (token !== s.pickToken || state !== s) return;
        if (!answer) return fillCard(s, title, own);
        const obj = typeof answer === "object" && !Array.isArray(answer);
        const lines = obj ? answer.lines || [] : [].concat(answer);
        fillCard(s, (obj && answer.title) || title, base.concat(lines));
      })
      .catch(function (err) {
        if (token === s.pickToken && state === s) {
          fillCard(s, title, base.concat("Could not look this place up: " + (err && err.message)));
        }
      });
  }

  function flyTo(s, lat, lon, altitude) {
    s.velTheta = 0;
    s.velPhi = 0;
    s.targetTheta = s.theta + wrapAngle(((lon + 90) * Math.PI) / 180 - s.theta);
    s.targetPhi = clamp(((90 - lat) * Math.PI) / 180, 0.06, Math.PI - 0.06);
    if (Number.isFinite(altitude)) {
      s.targetAltitude = clamp(altitude, DEFAULTS.minAltitude, DEFAULTS.maxAltitude);
    }
  }

  // Who gets a name when two would overlap.
  function pinRank(d) {
    return d.picked ? 3e12 : d.yours ? 2e12 : Number.isFinite(d.people) ? d.people : 1e12;
  }

  function buildPins(s) {
    s.dom.pins.textContent = "";
    s.pinList = (s.opts.pins || [])
      .filter(function (d) {
        return d && Number.isFinite(d.lat) && Number.isFinite(d.lon);
      })
      .sort(function (a, b) {
        return pinRank(b) - pinRank(a);
      })
      .map(function (data, i, all) {
        const el = document.createElement("button");
        el.type = "button";
        el.className = "gv3d-pin";
        el.style.zIndex = String(all.length - i); // the largest on top
        const dot = el.appendChild(document.createElement("i"));
        if (data.color) dot.style.background = data.color;
        el.appendChild(document.createElement("span")).textContent = data.label || "";
        el.setAttribute("aria-label", data.label || formatLatLon(data.lat, data.lon));
        el.onclick = function () {
          flyTo(s, data.lat, data.lon);
          pick(s, data.lat, data.lon, data);
        };
        s.dom.pins.appendChild(el);
        return { data: data, el: el, radius: surfaceRadius(s, data.lat, data.lon) + 0.004, at: "", size: 0, width: 0 };
      });
    // read every name's width in one go, before anything is hidden
    s.pinList.forEach(function (pin) {
      pin.width = pin.el.lastChild.offsetWidth;
    });
    s.pinList.forEach(function (pin) {
      pin.el.hidden = true;
    });
  }

  function placePins(s) {
    if (!s.pinList.length) return;
    const w = s.dom.stage.clientWidth;
    const h = s.dom.stage.clientHeight;
    s.camera.updateMatrixWorld();
    // dots grow a little up close, as on the flat map
    const grow = Math.min(1.6, 0.85 * Math.sqrt(Math.max(1, DEFAULTS.altitude / s.altitude)));
    const names = []; // boxes of the names placed so far: [left, top, right]
    s.pinList.forEach(function (pin) {
      const n = toVector(pin.data.lat, pin.data.lon);
      const v = s._vPin.set(n[0], n[1], n[2]).multiplyScalar(pin.radius);
      const c = s.camera.position;
      const facing = n[0] * (c.x - v.x) + n[1] * (c.y - v.y) + n[2] * (c.z - v.z) > 0;
      v.project(s.camera);
      const shown = facing && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
      if (pin.el.hidden === shown) pin.el.hidden = !shown;
      if (!shown) return;
      const x = ((v.x + 1) / 2) * w;
      const y = ((1 - v.y) / 2) * h;
      const size = Number.isFinite(pin.data.r) ? Math.round(2 * pin.data.r * grow + 2) : 10;
      if (size !== pin.size) {
        pin.size = size;
        pin.el.style.setProperty("--d", size + "px");
      }
      const at = "translate(" + x.toFixed(1) + "px," + y.toFixed(1) + "px)";
      if (at !== pin.at) pin.el.style.transform = pin.at = at;
      const left = x + size / 2 + 5;
      // a name right at the edge of the planet would hang out into space
      const fits =
        n[0] * c.x + n[1] * c.y + n[2] * c.z > 1 + 0.12 * (c.length() - 1) &&
        !names.some(function (b) {
          return left < b[2] + 4 && left + pin.width + 4 > b[0] && Math.abs(y - b[1]) < 14;
        });
      if (fits) names.push([left - size - 5, y, left + pin.width]);
      pin.el.classList.toggle("gv3d-nameless", !fits);
    });
  }

  // Borders are painted on a picture laid over the ground, so they follow the terrain.
  function buildBorders(s) {
    const u = s.globeMat.uniforms;
    if (s.linesTex) {
      s.linesTex.dispose();
      s.linesTex = null;
    }
    const borders = s.opts.borders || [];
    u.uHasLines.value = borders.length ? 1 : 0;
    u.uLines.value = null;
    if (!borders.length) return;
    const c = document.createElement("canvas");
    c.width = 2048;
    c.height = 1024;
    const g = c.getContext("2d");
    g.lineWidth = 2;
    g.lineJoin = g.lineCap = "round";
    borders.forEach(function (border) {
      const points = Array.isArray(border) ? border : border.points || [];
      g.strokeStyle = border.color || "rgba(255,255,255,0.85)";
      g.lineWidth = border.width || 2;
      let last = null;
      const path = points.map(function (p) {
        // take the short way round between neighbours
        last = last === null ? p[1] : p[1] - 360 * Math.round((p[1] - last) / 360);
        return [((last + 180) / 360) * c.width, ((90 - p[0]) / 180) * c.height];
      });
      [-c.width, 0, c.width].forEach(function (shift) {
        g.beginPath();
        path.forEach(function (p, i) {
          if (i) g.lineTo(p[0] + shift, p[1]);
          else g.moveTo(p[0] + shift, p[1]);
        });
        g.stroke();
      });
    });
    s.linesTex = createTexture(s.THREE, c, true, s.maxAniso);
    u.uLines.value = s.linesTex;
  }

  function showLayer(s, id) {
    const layer = (s.opts.layers || []).find(function (l) {
      return String(l.id) === id;
    });
    s.layer = id; // kept while a picture has no layers (the movie), so it comes back after
    const u = s.globeMat.uniforms;
    s.dom.layers.querySelectorAll("button").forEach(function (b) {
      const on = b.dataset.layer === (layer ? id : "");
      b.setAttribute("aria-pressed", String(on));
      if (on) s.dom.menuName.textContent = b.textContent;
    });
    u.uHasOverlay.value = 0;
    s.dom.key.textContent = "";
    if (!layer) return;
    const cache = s.layerCache;
    if (!cache.has(id)) {
      cache.set(
        id,
        Promise.resolve()
          .then(function () {
            return typeof layer.image === "function" ? layer.image() : layer.image;
          })
          .then(resolveImageSource)
          .then(function (src) {
            return createTexture(s.THREE, src, true, s.maxAniso);
          })
      );
    }
    cache.get(id).then(
      function (tex) {
        if (state !== s || s.layer !== id || s.layerCache !== cache || !tex) return;
        u.uOverlay.value = tex;
        u.uHasOverlay.value = 1;
        u.uOnSea.value = layer.sea === false ? 0 : 1;
        s.dom.key.replaceChildren(...((layer.key && layer.key()) || []));
      },
      function (err) {
        cache.delete(id);
        if (state === s && s.layer === id) {
          fillCard(s, layer.label || id, ["Could not draw this layer: " + (err && err.message)]);
        }
      }
    );
  }

  function dropLayers(s) {
    s.layerCache.forEach(function (p) {
      p.then(
        function (tex) {
          if (tex) tex.dispose();
        },
        function () {}
      );
    });
    s.layerCache = new Map();
  }

  function dropModel(s) {
    if (!s.model) return;
    s.scene.remove(s.model.group);
    s.model.dispose();
    s.model = null;
    s.globeMesh.visible = true;
    s.camera.near = 0.002;
    s.camera.updateProjectionMatrix();
    updateRelief(s);
  }

  // The other way to draw the ground. The one on show stays until the new one is ready.
  function showModel(s, on) {
    const model = s.opts.model;
    const btn = s.dom.modelBtn;
    const token = (s.modelToken = {});
    btn.hidden = !model;
    btn.removeAttribute("aria-busy");
    if (!model || !on) dropModel(s);
    if (!model) return; // s.modelOn is kept, so it comes back after the movie
    s.modelOn = on;
    btn.textContent = model.label;
    btn.setAttribute("aria-pressed", String(on));
    // the first entry of the layer menu is the ground itself, whichever way it is drawn
    const ground = s.dom.layers.firstElementChild;
    if (ground) ground.textContent = on ? model.label : s.opts.base || "Satellite";
    if (ground && ground.getAttribute("aria-pressed") === "true") s.dom.menuName.textContent = ground.textContent;
    if (!on) return;
    const going = function () {
      return state === s && s.modelToken === token;
    };
    btn.setAttribute("aria-busy", "true");
    Promise.resolve()
      .then(function () {
        return model.make(s.THREE, s.renderer, s.globeMat.uniforms, going);
      })
      .then(
        function (made) {
          if (!going()) {
            if (made) made.dispose();
            return;
          }
          btn.removeAttribute("aria-busy");
          if (!made) return;
          const first = !s.model;
          dropModel(s);
          s.model = made;
          s.scene.add(made.group);
          s.globeMesh.visible = false;
          if (first) made.rise();
          updateRelief(s);
        },
        function (err) {
          if (!going()) return;
          s.modelOn = false;
          btn.removeAttribute("aria-busy");
          btn.setAttribute("aria-pressed", "false");
          fillCard(s, model.label, ["Could not draw this view: " + (err && err.message)]);
        }
      );
  }

  // Puts the options onto the open globe. `changed` names the keys that are new.
  function applyOptions(s, changed) {
    if (!s.globeMat) return;
    const u = s.globeMat.uniforms;
    const opts = s.opts;
    const sky = skyOf(opts);
    u.uAir.value.set(sky.color);
    u.uAirAmount.value = sky.amount;
    s.atmo.material.uniforms.uThick.value = sky.height;
    s.atmo.mesh.visible = sky.amount > 0;
    u.uMagma.value = !opts.liquid || opts.liquid === "lava" ? 1 : 0;

    if (changed.has("seaMask")) {
      if (s.seaTex) s.seaTex.dispose();
      s.seaTex = null;
      s.seaSource = null;
      u.uSea.value = null;
      if (opts.seaMask) {
        const mask = opts.seaMask;
        resolveImageSource(mask).then(
          function (src) {
            if (state !== s || s.opts.seaMask !== mask) return;
            s.seaSource = src;
            s.seaTex = createTexture(s.THREE, src, false, s.maxAniso);
            u.uSea.value = s.seaTex;
            applyOptions(s, new Set());
          },
          function () {}
        );
      }
    }
    u.uNight.value = opts.liquid === "lava" || opts.liquid === "none" ? 0 : 1;
    // 0 no liquid, 1 the mask, 2 the lowest ground, 3 lowest ground that looks like water
    u.uSeaMode.value =
      opts.liquid === "none" ? 0 : s.seaTex ? 1 : !opts.liquid || opts.liquid === "water" ? 3 : 2;

    s.dom.season.hidden = !Number.isFinite(opts.tilt);
    const time = opts.time;
    s.dom.time.hidden = !time;
    if (time) {
      s.dom.timeName.textContent = time.label || "Year";
      s.dom.timeSlider.step = time.step || 10;
      s.dom.timeSlider.max = time.max;
      s.dom.timeSlider.value = time.value;
      s.dom.timeVal.textContent = time.text(+time.value);
      s.dom.timeSlider.oninput = function () {
        time.value = +s.dom.timeSlider.value;
        s.dom.timeVal.textContent = time.text(time.value);
        time.set(time.value);
      };
    }
    s.dom.seasonVal.textContent = seasonName(s.season);
    const play = s.dom.overlay.querySelector('[data-action="play"]');
    play.hidden = !opts.onPlay;
    play.onclick = opts.onPlay || null;

    if (changed.has("layers")) {
      dropLayers(s);
      s.dom.layers.textContent = "";
      const layers = opts.layers || [];
      s.dom.menu.hidden = !layers.length;
      (layers.length ? [{ id: "", label: opts.base || "Satellite" }].concat(layers) : []).forEach(function (layer) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "gv3d-btn";
        b.dataset.layer = String(layer.id);
        b.textContent = layer.label || layer.id;
        b.onclick = function () {
          // pressing the chosen layer again goes back to the ground itself
          showLayer(s, s.layer === b.dataset.layer ? null : b.dataset.layer || null);
          if (s.dom.menu.open) {
            s.dom.menu.open = false;
            s.dom.menu.firstElementChild.focus();
          }
        };
        s.dom.layers.appendChild(b);
      });
      showLayer(s, s.layer);
    }
    if (changed.has("moons") || changed.has("rings")) buildSky(s);
    if (changed.has("model")) showModel(s, s.modelOn === null ? Boolean(opts.model && opts.model.on) : s.modelOn);
    if (changed.has("borders")) buildBorders(s);
    if (changed.has("pins")) buildPins(s);
    updateRelief(s);
    updateSun(s);
  }

  function updateCamera(s) {
    const THREE = s.THREE;
    const sinPhi = Math.sin(s.phi);
    const cosPhi = Math.cos(s.phi);
    const sinTheta = Math.sin(s.theta);
    const cosTheta = Math.cos(s.theta);

    // Surface focus point on unit sphere
    const fx = sinPhi * sinTheta;
    const fy = cosPhi;
    const fz = sinPhi * cosTheta;

    const focusDir = s._vFocus.set(fx, fy, fz).normalize();

    // Local tangent basis: north & east
    const worldY = s._vWorldY.set(0, 1, 0);
    const north = s._vNorth
      .copy(worldY)
      .addScaledVector(focusDir, -worldY.dot(focusDir));
    if (north.lengthSq() < 1e-6) {
      north.set(0, 0, -1);
    } else {
      north.normalize();
    }
    const east = s._vEast.crossVectors(north, focusDir).normalize();

    // Apply heading rotation in tangent plane
    const cosH = Math.cos(s.heading);
    const sinH = Math.sin(s.heading);
    const fwd = s._vFwd
      .set(0, 0, 0)
      .addScaledVector(north, cosH)
      .addScaledVector(east, sinH)
      .normalize();

    // Camera position with tilt toward the horizon
    const cosT = Math.cos(s.tilt);
    const sinT = Math.sin(s.tilt);
    const camPos = s._vCam
      .copy(focusDir)
      .addScaledVector(focusDir, s.altitude * cosT)
      .addScaledVector(fwd, -s.altitude * sinT);

    // Prevent camera from clipping inside displaced terrain
    const m = getReliefMetrics(s.relief, s.hasHeight);
    const to = s.model && camPos.length() < 1.6 && camPos.clone().normalize();
    const minSurfaceR = !s.model
      ? m.peakRadius + 0.02
      : !to
        ? 1
        : s.model.radius((Math.asin(clamp(to.y, -1, 1)) * 180) / Math.PI, (Math.atan2(-to.z, to.x) * 180) / Math.PI) + 0.02;
    if (camPos.length() < minSurfaceR) {
      camPos.normalize().multiplyScalar(minSurfaceR);
    }

    // Up vector orthogonal to view ray for all tilt angles [0, pi/2)
    const upVec = s._vUp
      .set(0, 0, 0)
      .addScaledVector(fwd, cosT)
      .addScaledVector(focusDir, sinT)
      .normalize();

    s.camera.position.copy(camPos);
    s.camera.up.copy(upVec);
    s.camera.lookAt(focusDir);

    // Update compass needle & altitude/tilt HUD
    if (s.dom.compassSvg) {
      const deg = (-s.heading * 180) / Math.PI;
      s.dom.compassSvg.style.transform = "rotate(" + deg.toFixed(1) + "deg)";
    }
    if (s.dom.hudAlt) {
      const camAlt = Math.max(0, s.camera.position.length() - 1.0);
      s.dom.hudAlt.textContent = formatAltitude(camAlt);
    }
    if (s.dom.hudTilt) {
      const tiltDeg = Math.round((s.tilt * 180) / Math.PI);
      s.dom.hudTilt.textContent = tiltDeg + "\u00b0";
    }
  }

  function updateCursorLatLon(s, clientX, clientY) {
    if (!s || !s.dom.hudLatLon) return;
    const hit = hitAt(s, clientX, clientY);
    if (!hit) {
      s.dom.hudLatLon.textContent = "--";
      return;
    }
    s.dom.hudLatLon.textContent = describe(placeAt(s, hit.lat, hit.lon)).join(" \u00b7 ");
  }

  function resizeRenderer(s) {
    if (!s || !s.renderer || !s.camera || !s.dom.stage) return;
    const w = Math.max(1, s.dom.stage.clientWidth);
    const h = Math.max(1, s.dom.stage.clientHeight);
    s.camera.aspect = w / h;
    // keep the whole globe in view on a tall screen
    s.camera.fov = w < h ? (Math.atan(Math.tan((21 * Math.PI) / 180) * (h / w)) * 360) / Math.PI : 42;
    s.camera.updateProjectionMatrix();
    s.renderer.setSize(w, h, false);
  }

  function initScene(s, THREE) {
    const stage = s.dom.stage;
    const w = Math.max(1, stage.clientWidth || window.innerWidth);
    const h = Math.max(1, stage.clientHeight || window.innerHeight);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    if ("SRGBColorSpace" in THREE) {
      renderer.outputColorSpace = THREE.SRGBColorSpace;
    }
    renderer.domElement.tabIndex = 0;
    renderer.domElement.setAttribute(
      "aria-label",
      "Globe. Arrow keys turn it, plus and minus zoom, Enter describes the place in the middle."
    );
    stage.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, w / h, 0.002, 260);

    const stars = buildStarfield(THREE);
    scene.add(stars.points);

    const globeGeo = new THREE.SphereGeometry(1, 384, 192);
    const globeMat = buildSurface(THREE);
    const globeMesh = new THREE.Mesh(globeGeo, globeMat);
    globeMesh.frustumCulled = false;
    scene.add(globeMesh);

    const atmo = buildAtmosphere(THREE, globeMat);
    scene.add(atmo.mesh);

    const grid = buildLatLonGrid(THREE);
    scene.add(grid.group);

    s.THREE = THREE;
    s.renderer = renderer;
    s.scene = scene;
    s.camera = camera;
    s.stars = stars;
    s.globeGeo = globeGeo;
    s.globeMat = globeMat;
    s.globeMesh = globeMesh;
    s.atmo = atmo;
    s.grid = grid;
    s.maxAniso = renderer.capabilities.getMaxAnisotropy();

    // Reusable scratch vectors (avoid per-frame allocations)
    s._vFocus = new THREE.Vector3();
    s._vWorldY = new THREE.Vector3(0, 1, 0);
    s._vNorth = new THREE.Vector3();
    s._vEast = new THREE.Vector3();
    s._vFwd = new THREE.Vector3();
    s._vCam = new THREE.Vector3();
    s._vUp = new THREE.Vector3();
    s._vHit = new THREE.Vector3();
    s._vPin = new THREE.Vector3();
    s._ndc = new THREE.Vector2();
    s._raycaster = new THREE.Raycaster();

    updateCamera(s);
    resizeRenderer(s);

    // Pointer, tilt, inertia & wheel interaction
    const pointers = new Map();
    let pinchStartDist = 0;
    let pinchStartAlt = s.targetAltitude;
    let dragMode = "orbit"; // "orbit" | "tilt"

    function pointerDistance() {
      const vals = Array.from(pointers.values());
      const dx = vals[0].x - vals[1].x;
      const dy = vals[0].y - vals[1].y;
      return Math.hypot(dx, dy);
    }

    function onContextMenu(e) {
      e.preventDefault();
    }

    let downAt = null; // where a press that may still be a click began
    let movedAt = 0;

    function onPointerDown(e) {
      if (e.target !== renderer.domElement) return;
      const isRight = e.button === 2;
      const isTilt = isRight || e.shiftKey;
      if (
        e.pointerType === "mouse" &&
        e.button !== 0 &&
        e.button !== 2
      ) {
        return;
      }

      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (renderer.domElement.setPointerCapture) {
        try {
          renderer.domElement.setPointerCapture(e.pointerId);
        } catch (_) {
          // ignore
        }
      }

      if (pointers.size === 1) {
        dragMode = isTilt ? "tilt" : "orbit";
        downAt = isTilt ? null : { x: e.clientX, y: e.clientY };
        s.isDragging = true;
        s.velTheta = 0;
        s.velPhi = 0;
        stage.classList.add("gv3d-dragging");
      } else if (pointers.size === 2) {
        downAt = null;
        pinchStartDist = pointerDistance();
        pinchStartAlt = s.targetAltitude;
      }
    }

    function onPointerMove(e) {
      updateCursorLatLon(s, e.clientX, e.clientY);

      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      prev.x = e.clientX;
      prev.y = e.clientY;
      movedAt = e.timeStamp;
      if (downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) > 6) downAt = null;

      if (pointers.size === 1) {
        if (dragMode === "tilt" || e.shiftKey) {
          s.targetHeading += dx * 0.006;
          s.targetTilt = clamp(s.targetTilt - dy * 0.0055, 0, DEFAULTS.maxTilt);
          s.velTheta = 0;
          s.velPhi = 0;
        } else {
          // Orbit drag scaled by altitude for crisp close-up control
          const altScale = clamp(s.altitude / DEFAULTS.altitude, 0.02, 2.5);
          const speed = 0.0052 * altScale;
          const cosH = Math.cos(s.heading);
          const sinH = Math.sin(s.heading);
          const dEast = dx * cosH + dy * sinH;
          const dNorth = -dx * sinH + dy * cosH;

          const dTheta = -dEast * speed / Math.max(0.28, Math.sin(s.phi));
          const dPhi = -dNorth * speed;

          s.targetTheta += dTheta;
          s.targetPhi = clamp(s.targetPhi + dPhi, 0.06, Math.PI - 0.06);

          // Store angular velocity for Google Earth-style inertia on release
          s.velTheta = dTheta * 38;
          s.velPhi = dPhi * 38;
        }
      } else if (pointers.size === 2 && pinchStartDist > 0) {
        const dist = pointerDistance();
        if (dist > 0) {
          const factor = pinchStartDist / dist;
          s.targetAltitude = clamp(
            pinchStartAlt * factor,
            DEFAULTS.minAltitude,
            DEFAULTS.maxAltitude
          );
        }
      }
    }

    function onPointerUp(e) {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) {
        pinchStartDist = 0;
      }
      if (pointers.size === 0) {
        s.isDragging = false;
        dragMode = "orbit";
        stage.classList.remove("gv3d-dragging");
        // held still before letting go: no glide
        if (e.timeStamp - movedAt > 90 || reducedMotion()) {
          s.velTheta = 0;
          s.velPhi = 0;
        }
        if (downAt && e.type === "pointerup") {
          s.velTheta = 0;
          s.velPhi = 0;
          const hit = hitAt(s, e.clientX, e.clientY);
          if (hit) pick(s, hit.lat, hit.lon);
          else hideCard(s);
        }
        downAt = null;
      }
    }

    function onDoubleClick(e) {
      const hit = hitAt(s, e.clientX, e.clientY);
      if (hit) flyTo(s, hit.lat, hit.lon, s.targetAltitude * 0.4);
    }

    function onPointerLeave() {
      if (!s.isDragging && s.dom.hudLatLon) {
        s.dom.hudLatLon.textContent = "--";
      }
    }

    function onWheel(e) {
      e.preventDefault();
      const delta = Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 120);
      const factor = 1 + delta * 0.0018;
      const was = s.targetAltitude;
      s.targetAltitude = clamp(
        was * factor,
        DEFAULTS.minAltitude,
        DEFAULTS.maxAltitude
      );
      // zooming in keeps the place under the pointer where it is (near enough)
      const hit = s.targetAltitude < was && hitAt(s, e.clientX, e.clientY);
      if (hit) {
        const f = 1 - s.targetAltitude / was;
        const theta = ((hit.lon + 90) * Math.PI) / 180;
        const phi = ((90 - hit.lat) * Math.PI) / 180;
        s.targetTheta += wrapAngle(theta - s.targetTheta) * f;
        s.targetPhi = clamp(s.targetPhi + (phi - s.targetPhi) * f, 0.06, Math.PI - 0.06);
      }
    }

    function onContextLost(e) {
      e.preventDefault();
      showStatus(
        s.dom,
        "WebGL context was lost. Close and reopen the 3D viewer to restore it.",
        true
      );
    }

    const canvas = renderer.domElement;
    canvas.addEventListener("contextmenu", onContextMenu);
    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("dblclick", onDoubleClick);
    canvas.addEventListener("webglcontextlost", onContextLost);

    s.cleanups.push(function () {
      canvas.removeEventListener("contextmenu", onContextMenu);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("dblclick", onDoubleClick);
      canvas.removeEventListener("webglcontextlost", onContextLost);
    });

    function onResize() {
      resizeRenderer(s);
    }
    window.addEventListener("resize", onResize);
    s.cleanups.push(function () {
      window.removeEventListener("resize", onResize);
    });

    // Animation loop with smooth inertia & damping
    let lastTime = performance.now();
    function tick(now) {
      if (!state || state !== s) return;
      s.rafId = requestAnimationFrame(tick);

      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;

      if (s.autoSpin && !s.isDragging) {
        s.targetTheta += dt * 0.24;
      } else if (!s.isDragging) {
        // Inertia coasting after drag release
        if (Math.abs(s.velTheta) > 1e-4 || Math.abs(s.velPhi) > 1e-4) {
          s.targetTheta += s.velTheta * dt;
          s.targetPhi = clamp(
            s.targetPhi + s.velPhi * dt,
            0.06,
            Math.PI - 0.06
          );
          const friction = Math.exp(-dt * 5.2);
          s.velTheta *= friction;
          s.velPhi *= friction;
        }
      }

      const damp = reducedMotion() ? 1 : 1 - Math.exp(-dt * 9);
      s.theta += (s.targetTheta - s.theta) * damp;
      s.phi += (s.targetPhi - s.phi) * damp;
      s.altitude += (s.targetAltitude - s.altitude) * damp;
      s.tilt += (s.targetTilt - s.tilt) * damp;
      s.heading += (s.targetHeading - s.heading) * damp;

      updateCamera(s);
      if (s.model) {
        // steps far away are as thin as the shore: the nearer the near plane is to the ground, the better depths are told apart
        s.camera.near = Math.max(0.002, (s.camera.position.length() - 1.2) * 0.5);
        s.camera.updateProjectionMatrix();
        s.model.frame(s.camera, s._vFocus, s.altitude, dt);
      }
      placePins(s);
      s.renderer.render(s.scene, s.camera);
    }
    s.rafId = requestAnimationFrame(tick);
  }

  function applyTextures(s, colorSource, heightSource) {
    const THREE = s.THREE;
    const newColorTex = createTexture(THREE, colorSource, true, s.maxAniso);
    const newHeightTex = createTexture(THREE, heightSource, false, s.maxAniso);

    if (s.colorTex) {
      s.colorTex.dispose();
    }
    if (s.heightTex) {
      s.heightTex.dispose();
    }

    s.colorTex = newColorTex;
    s.heightTex = newHeightTex;
    s.heightSource = heightSource;
    s.pixels.clear();
    s.hasHeight = Boolean(newHeightTex);

    s.globeMat.uniforms.uMap.value = newColorTex;
    s.globeMat.uniforms.uHeight.value = newHeightTex;
    s.globeMat.uniforms.uHasHeight.value = s.hasHeight ? 1 : 0;

    if (s.dom.reliefSlider) {
      s.dom.reliefSlider.disabled = !s.hasHeight;
      s.dom.reliefSlider.title = s.hasHeight
        ? "Terrain relief exaggeration"
        : "No heightmap provided";
    }
    if (s.dom.reliefVal) {
      s.dom.reliefVal.disabled = !s.hasHeight;
      s.dom.reliefVal.title = s.hasHeight
        ? "Type a relief value (0 to 10)"
        : "No heightmap provided";
    }
    updateRelief(s);
  }

  function bindToolbar(s) {
    const dom = s.dom;

    function onKeyDown(e) {
      if (e.key === "Escape") {
        if (dom.menu.open) {
          dom.menu.open = false;
          dom.menu.firstElementChild.focus();
        } else if (!dom.card.hidden) hideCard(s);
        else close();
        return;
      }
      if (!s.renderer || e.ctrlKey || e.metaKey || e.altKey) return;
      if (/^(INPUT|SELECT|TEXTAREA)$/.test((e.target && e.target.tagName) || "")) return;
      // in the open layer menu the arrows move between layers instead of turning the globe
      const move = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -2, ArrowDown: 2 }[e.key];
      if (move && dom.menu.open && dom.menu.contains(e.target)) {
        const all = Array.from(dom.layers.children);
        const i = all.indexOf(e.target);
        all[i < 0 ? 0 : (i + move + all.length) % all.length].focus();
        e.preventDefault();
        return;
      }
      const step = 0.12 * clamp(s.targetAltitude / DEFAULTS.altitude, 0.05, 1.5);
      const zoom = function (f) {
        s.targetAltitude = clamp(s.targetAltitude * f, DEFAULTS.minAltitude, DEFAULTS.maxAltitude);
      };
      if (e.key === "ArrowLeft") s.targetTheta -= step;
      else if (e.key === "ArrowRight") s.targetTheta += step;
      else if (e.key === "ArrowUp") s.targetPhi = clamp(s.targetPhi - step, 0.06, Math.PI - 0.06);
      else if (e.key === "ArrowDown") s.targetPhi = clamp(s.targetPhi + step, 0.06, Math.PI - 0.06);
      else if (e.key === "+" || e.key === "=") zoom(0.8);
      else if (e.key === "-") zoom(1.25);
      else if (e.key === "Enter" && e.target === s.renderer.domElement) {
        const r = s.renderer.domElement.getBoundingClientRect();
        const hit = hitAt(s, r.left + r.width / 2, r.top + r.height / 2);
        if (hit) pick(s, hit.lat, hit.lon);
      } else return;
      s.velTheta = 0;
      s.velPhi = 0;
      e.preventDefault();
    }
    window.addEventListener("keydown", onKeyDown);
    s.cleanups.push(function () {
      window.removeEventListener("keydown", onKeyDown);
    });

    function onOutside(e) {
      if (!dom.menu.contains(e.target)) dom.menu.open = false;
    }
    dom.overlay.addEventListener("pointerdown", onOutside);
    dom.fitBtn.onclick = function () {
      if (!s.camera) return;
      s.velTheta = 0;
      s.velPhi = 0;
      s.targetTilt = 0;
      s.targetHeading = 0;
      fitSky(s, 7);
    };
    s.cleanups.push(function () {
      dom.overlay.removeEventListener("pointerdown", onOutside);
    });

    function onCloseClick() {
      close();
    }
    dom.closeBtns.forEach(function (btn) {
      btn.addEventListener("click", onCloseClick);
      s.cleanups.push(function () {
        btn.removeEventListener("click", onCloseClick);
      });
    });

    function onReliefSliderInput() {
      const next = sanitizeRelief(dom.reliefSlider.value);
      if (next === null) return;
      s.relief = next;
      dom.reliefVal.value = s.relief.toFixed(2);
      updateRelief(s);
    }
    dom.reliefSlider.addEventListener("input", onReliefSliderInput);
    s.cleanups.push(function () {
      dom.reliefSlider.removeEventListener("input", onReliefSliderInput);
    });

    function onReliefNumberInput() {
      const next = sanitizeRelief(dom.reliefVal.value);
      if (next === null) return;
      s.relief = next;
      dom.reliefSlider.value = String(clamp(s.relief, RELIEF_MIN, RELIEF_SLIDER_MAX));
      updateRelief(s);
    }
    function onReliefNumberCommit() {
      const next = sanitizeRelief(dom.reliefVal.value);
      if (next !== null) {
        s.relief = next;
        updateRelief(s);
      }
      dom.reliefVal.value = s.relief.toFixed(2);
      dom.reliefSlider.value = String(clamp(s.relief, RELIEF_MIN, RELIEF_SLIDER_MAX));
    }
    dom.reliefVal.addEventListener("input", onReliefNumberInput);
    dom.reliefVal.addEventListener("change", onReliefNumberCommit);
    dom.reliefVal.addEventListener("blur", onReliefNumberCommit);
    s.cleanups.push(function () {
      dom.reliefVal.removeEventListener("input", onReliefNumberInput);
      dom.reliefVal.removeEventListener("change", onReliefNumberCommit);
      dom.reliefVal.removeEventListener("blur", onReliefNumberCommit);
    });

    function onSunInput() {
      s.sunAngle = parseFloat(dom.sunSlider.value);
      dom.sunVal.textContent = Math.round(s.sunAngle) + "\u00b0";
      updateSun(s);
    }
    dom.sunSlider.addEventListener("input", onSunInput);
    s.cleanups.push(function () {
      dom.sunSlider.removeEventListener("input", onSunInput);
    });

    function onSeasonInput() {
      s.season = parseFloat(dom.seasonSlider.value);
      dom.seasonVal.textContent = seasonName(s.season);
      updateSun(s);
    }
    dom.seasonSlider.addEventListener("input", onSeasonInput);
    s.cleanups.push(function () {
      dom.seasonSlider.removeEventListener("input", onSeasonInput);
    });

    dom.modelBtn.onclick = function () {
      if (s.globeMat) showModel(s, !s.modelOn);
    };

    function onSpinClick() {
      s.autoSpin = !s.autoSpin;
      dom.spinBtn.setAttribute("aria-pressed", String(s.autoSpin));
    }
    dom.spinBtn.addEventListener("click", onSpinClick);
    s.cleanups.push(function () {
      dom.spinBtn.removeEventListener("click", onSpinClick);
    });

    function onGridClick() {
      s.showGrid = !s.showGrid;
      dom.gridBtn.setAttribute("aria-pressed", String(s.showGrid));
      if (s.grid && s.grid.group) {
        s.grid.group.visible = s.showGrid;
      }
    }
    dom.gridBtn.addEventListener("click", onGridClick);
    s.cleanups.push(function () {
      dom.gridBtn.removeEventListener("click", onGridClick);
    });

    function onNorthClick() {
      s.targetHeading = 0;
      s.targetTilt = 0;
    }
    dom.northBtns.forEach(function (btn) {
      btn.addEventListener("click", onNorthClick);
      s.cleanups.push(function () {
        btn.removeEventListener("click", onNorthClick);
      });
    });

    function onResetClick() {
      s.targetTheta = s.theta + wrapAngle(DEFAULTS.theta - s.theta);
      s.targetPhi = DEFAULTS.phi;
      s.targetAltitude = DEFAULTS.altitude;
      s.targetTilt = DEFAULTS.tilt;
      s.targetHeading = DEFAULTS.heading;
      s.velTheta = 0;
      s.velPhi = 0;
    }
    dom.resetBtn.addEventListener("click", onResetClick);
    s.cleanups.push(function () {
      dom.resetBtn.removeEventListener("click", onResetClick);
    });
  }

  function close() {
    openToken += 1;
    if (!state) return;

    const s = state;
    state = null;

    if (s.rafId !== null) {
      cancelAnimationFrame(s.rafId);
      s.rafId = null;
    }

    for (let i = 0; i < s.cleanups.length; i++) {
      try {
        s.cleanups[i]();
      } catch (_) {
        // ignore cleanup errors
      }
    }
    s.cleanups.length = 0;

    dropLayers(s);
    if (s.scene) dropSky(s);
    if (s.model) s.model.dispose();
    s.model = null;
    ["colorTex", "heightTex", "seaTex", "linesTex"].forEach(function (key) {
      if (s[key]) {
        s[key].dispose();
        s[key] = null;
      }
    });
    if (s.globeGeo) {
      s.globeGeo.dispose();
      s.globeGeo = null;
    }
    if (s.globeMat) {
      s.globeMat.dispose();
      s.globeMat = null;
    }
    if (s.stars) {
      if (s.stars.geometry) s.stars.geometry.dispose();
      if (s.stars.material) s.stars.material.dispose();
      s.stars = null;
    }
    if (s.atmo) {
      s.atmo.geometry.dispose();
      s.atmo.material.dispose();
      s.atmo = null;
    }
    if (s.grid) {
      s.grid.geometries.forEach(function (g) {
        g.dispose();
      });
      s.grid.materials.forEach(function (m) {
        m.dispose();
      });
      s.grid = null;
    }
    if (s.renderer) {
      if (s.renderer.domElement && s.renderer.domElement.parentNode) {
        s.renderer.domElement.parentNode.removeChild(s.renderer.domElement);
      }
      s.renderer.dispose();
      s.renderer = null;
    }
    if (s.dom && s.dom.overlay && s.dom.overlay.parentNode) {
      s.dom.overlay.parentNode.removeChild(s.dom.overlay);
    }
  }

  // third: the timeline's play function, or an options object (top of the file).
  async function open(colorImage, heightImage, third) {
    if (typeof document === "undefined") {
      throw new Error("GeoViewer3D.open requires a browser DOM.");
    }

    injectStyles();
    const token = ++openToken;

    if (!state) {
      const dom = createOverlayDOM();
      state = {
        dom: dom,
        THREE: null,
        renderer: null,
        scene: null,
        camera: null,
        stars: null,
        globeGeo: null,
        globeMat: null,
        globeMesh: null,
        atmo: null,
        grid: null,
        opts: {},
        changed: new Set(["seaMask", "layers", "borders", "pins"]),
        sky: [],
        skySeen: false,
        model: null, // the other way to draw the ground, while it is on show
        modelOn: null, // whether it was asked for; null: not said yet
        modelToken: null,
        season: 0,
        seaTex: null,
        linesTex: null,
        seaSource: null,
        heightSource: null,
        pixels: new Map(),
        layer: null,
        layerCache: new Map(),
        pinList: [],
        pickToken: 0,
        maxAniso: 1,
        colorTex: null,
        heightTex: null,
        hasHeight: false,
        rafId: null,
        cleanups: [],
        isDragging: false,
        theta: DEFAULTS.theta,
        phi: DEFAULTS.phi,
        altitude: DEFAULTS.altitude,
        tilt: DEFAULTS.tilt,
        heading: DEFAULTS.heading,
        targetTheta: DEFAULTS.theta,
        targetPhi: DEFAULTS.phi,
        targetAltitude: DEFAULTS.altitude,
        targetTilt: DEFAULTS.tilt,
        targetHeading: DEFAULTS.heading,
        velTheta: 0,
        velPhi: 0,
        relief: DEFAULTS.relief,
        sunAngle: DEFAULTS.sunAngle,
        autoSpin: DEFAULTS.autoSpin && !reducedMotion(),
        showGrid: DEFAULTS.showGrid,
      };
      bindToolbar(state);
    }

    const s = state;
    if (third && typeof third === "object") {
      s.opts = Object.assign({}, third);
      ["seaMask", "layers", "borders", "pins", "moons", "rings", "model"].forEach(function (k) {
        s.changed.add(k);
      });
    } else {
      s.opts.onPlay = third || null;
    }
    const play = s.dom.overlay.querySelector('[data-action="play"]');
    play.hidden = !s.opts.onPlay;
    play.onclick = s.opts.onPlay || null;
    if (!s.renderer) {
      showStatus(s.dom, "Loading 3D globe...", false);
    }

    try {
      const results = await Promise.all([
        s.THREE ? Promise.resolve(s.THREE) : loadThree(),
        resolveImageSource(colorImage),
        resolveImageSource(heightImage),
      ]);

      if (token !== openToken || state !== s) {
        return;
      }

      const THREE = results[0];
      const colorSrc = results[1];
      const heightSrc = results[2];

      if (!colorSrc) {
        throw new Error("A color map image is required to open the 3D globe.");
      }

      if (!s.renderer) {
        initScene(s, THREE);
      }

      applyTextures(s, colorSrc, heightSrc);
      applyOptions(s, s.changed);
      s.changed = new Set();
      hideStatus(s.dom);
    } catch (err) {
      if (token !== openToken || state !== s) {
        return;
      }
      const msg =
        err && err.message
          ? err.message
          : "Unable to initialize the 3D globe viewer.";
      showStatus(s.dom, msg, true);
    }
  }

  global.GeoViewer3D = {
    open: open,
    close: close,
    loadThree: loadThree,
    setOptions: function (more) {
      if (!state || !more) return;
      Object.assign(state.opts, more);
      Object.keys(more).forEach(function (k) {
        state.changed.add(k);
      });
      if (!state.globeMat) return; // still loading: open() applies them
      applyOptions(state, state.changed);
      state.changed = new Set();
    },
    flyTo: function (lat, lon, altitude) {
      if (state && Number.isFinite(lat) && Number.isFinite(lon)) flyTo(state, lat, lon, altitude);
    },
    isOpen: function () {
      return state !== null;
    },
    // The canvases given to open() have been drawn on again. Mipmaps of a picture that changes
    // every frame cost more than they are worth.
    refresh: function () {
      if (!state) return;
      state.pixels.clear();
      if (state.model && state.model.refresh) state.model.refresh();
      [state.colorTex, state.heightTex].forEach(function (tex) {
        if (!tex) return;
        tex.generateMipmaps = false;
        tex.minFilter = 1006; // THREE.LinearFilter
        tex.needsUpdate = true;
      });
    },
  };
})(typeof window !== "undefined" ? window : globalThis);
