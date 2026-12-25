/* GeoMaker 3D Globe Viewer (Google Earth-style)
 * Exposes window.GeoViewer3D = { open(colorImage, heightImage), close() }
 * Plain JS, no build step; lazily loads Three.js from CDN on first open().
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

  const DEFAULTS = {
    theta: 0.4,
    phi: Math.PI * 0.42,
    altitude: 1.85,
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

  function getReliefMetrics(relief, hasHeight) {
    const active =
      hasHeight && Number.isFinite(relief)
        ? clamp(relief, RELIEF_MIN, RELIEF_MAX)
        : 0;
    const bias = -Math.min(active * 0.35, 0.45);
    const peakRadius = 1.0 + active + bias;
    return {
      active: active,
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

.gv3d-hud {
  position: absolute;
  left: 16px;
  bottom: 14px;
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
  z-index: 2;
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
  width: 104px;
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
  .gv3d-hud {
    left: 10px;
    bottom: 10px;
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

  function buildAtmosphere(THREE) {
    const sunUniform = { value: new THREE.Vector3(1, 0.35, 1).normalize() };

    // Outer Fresnel blue atmosphere limb halo
    const outerGeo = new THREE.SphereGeometry(1.068, 72, 36);
    const outerMat = new THREE.ShaderMaterial({
      uniforms: {
        uSunDir: sunUniform,
        uColor: { value: new THREE.Color(0x3b82f6) },
      },
      vertexShader: [
        "varying vec3 vNormal;",
        "varying vec3 vWorldPos;",
        "void main() {",
        "  vec4 wp = modelMatrix * vec4(position, 1.0);",
        "  vWorldPos = wp.xyz;",
        "  vNormal = normalize(mat3(modelMatrix) * normal);",
        "  gl_Position = projectionMatrix * viewMatrix * wp;",
        "}",
      ].join("\n"),
      fragmentShader: [
        "uniform vec3 uSunDir;",
        "uniform vec3 uColor;",
        "varying vec3 vNormal;",
        "varying vec3 vWorldPos;",
        "void main() {",
        "  vec3 viewDir = normalize(cameraPosition - vWorldPos);",
        "  float fresnel = pow(clamp(1.0 - max(dot(viewDir, -vNormal), 0.0), 0.0, 1.0), 3.4);",
        "  float day = smoothstep(-0.3, 0.5, dot(vNormal, normalize(uSunDir)));",
        "  float alpha = fresnel * (0.24 + 0.72 * day);",
        "  gl_FragColor = vec4(uColor, alpha);",
        "}",
      ].join("\n"),
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
    });
    const outerMesh = new THREE.Mesh(outerGeo, outerMat);

    // Subtle inner horizon haze visible when tilted toward the horizon
    const innerGeo = new THREE.SphereGeometry(1.005, 72, 36);
    const innerMat = new THREE.ShaderMaterial({
      uniforms: {
        uSunDir: sunUniform,
        uColor: { value: new THREE.Color(0x60a5fa) },
      },
      vertexShader: [
        "varying vec3 vNormal;",
        "varying vec3 vWorldPos;",
        "void main() {",
        "  vec4 wp = modelMatrix * vec4(position, 1.0);",
        "  vWorldPos = wp.xyz;",
        "  vNormal = normalize(mat3(modelMatrix) * normal);",
        "  gl_Position = projectionMatrix * viewMatrix * wp;",
        "}",
      ].join("\n"),
      fragmentShader: [
        "uniform vec3 uSunDir;",
        "uniform vec3 uColor;",
        "varying vec3 vNormal;",
        "varying vec3 vWorldPos;",
        "void main() {",
        "  vec3 viewDir = normalize(cameraPosition - vWorldPos);",
        "  float fresnel = pow(clamp(1.0 - max(dot(viewDir, vNormal), 0.0), 0.0, 1.0), 4.2);",
        "  float day = smoothstep(-0.25, 0.45, dot(vNormal, normalize(uSunDir)));",
        "  float alpha = fresnel * (0.08 + 0.34 * day);",
        "  gl_FragColor = vec4(uColor, alpha);",
        "}",
      ].join("\n"),
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
      transparent: true,
      depthWrite: false,
    });
    const innerMesh = new THREE.Mesh(innerGeo, innerMat);

    const group = new THREE.Group();
    group.add(outerMesh);
    group.add(innerMesh);

    return {
      group: group,
      sunUniform: sunUniform,
      geometries: [outerGeo, innerGeo],
      materials: [outerMat, innerMat],
    };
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
      '    <div class="gv3d-title">3D Globe <span class="gv3d-hint">Drag to orbit · Right/Shift-drag to tilt · Scroll/pinch to zoom · Esc to close</span></div>',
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
      '  <div class="gv3d-hud" aria-live="off">',
      '    <span class="gv3d-hud-item"><span class="gv3d-hud-label">Pos</span><span data-hud="latlon">--</span></span>',
      '    <span class="gv3d-hud-sep" aria-hidden="true"></span>',
      '    <span class="gv3d-hud-item"><span class="gv3d-hud-label">Alt</span><span data-hud="alt">--</span></span>',
      '    <span class="gv3d-hud-sep" aria-hidden="true"></span>',
      '    <span class="gv3d-hud-item"><span class="gv3d-hud-label">Tilt</span><span data-hud="tilt">0&deg;</span></span>',
      "  </div>",
      '  <div class="gv3d-status">',
      '    <div class="gv3d-status-msg">Loading 3D globe...</div>',
      "  </div>",
      "</div>",
      '<div class="gv3d-toolbar">',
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
      '  <span class="gv3d-divider" aria-hidden="true"></span>',
      '  <button type="button" class="gv3d-btn" data-action="play" hidden>Play / pause history</button>',
      '  <button type="button" class="gv3d-btn" data-action="spin" aria-pressed="false">Auto-spin</button>',
      '  <button type="button" class="gv3d-btn" data-action="grid" aria-pressed="false">Lat/Lon grid</button>',
      '  <button type="button" class="gv3d-btn" data-action="north">Reset north</button>',
      '  <button type="button" class="gv3d-btn" data-action="reset">Reset view</button>',
      '  <button type="button" class="gv3d-btn" data-action="close">Close</button>',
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
      reliefSlider: overlay.querySelector('[data-control="relief"]'),
      reliefVal: overlay.querySelector('[data-value="relief"]'),
      sunSlider: overlay.querySelector('[data-control="sun"]'),
      sunVal: overlay.querySelector('[data-value="sun"]'),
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

  function updateSun(s) {
    if (!s || !s.sunLight) return;
    const rad = (s.sunAngle * Math.PI) / 180;
    const elev = 0.38;
    const x = Math.cos(rad) * 4.0;
    const y = Math.sin(elev) * 3.2;
    const z = Math.sin(rad) * 4.0;
    s.sunLight.position.set(x, y, z);
    if (s.atmo && s.atmo.sunUniform) {
      s.atmo.sunUniform.value.set(x, y, z).normalize();
    }
  }

  function updateRelief(s) {
    if (!s || !s.globeMat) return;
    const m = getReliefMetrics(s.relief, s.hasHeight);
    s.globeMat.displacementScale = m.active;
    s.globeMat.displacementBias = m.bias;
    s.globeMat.bumpScale = Math.min(m.active * 0.32, 0.6);
    if (s.atmo && s.atmo.group) {
      const atmoScale = Math.max(1.0, (m.peakRadius + 0.03) / 1.068);
      s.atmo.group.scale.set(atmoScale, atmoScale, atmoScale);
    }
    if (s.grid && s.grid.group) {
      const gridScale = Math.max(1.006, m.peakRadius + 0.012);
      s.grid.group.scale.set(gridScale, gridScale, gridScale);
    }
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
    const minSurfaceR = m.peakRadius + 0.02;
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
    if (!s || !s.renderer || !s.camera || !s.dom.hudLatLon) return;
    const rect = s.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -((clientY - rect.top) / rect.height) * 2 + 1;

    s._ndc.set(ndcX, ndcY);
    s._raycaster.setFromCamera(s._ndc, s.camera);

    // Fast analytic ray-sphere intersection with unit globe
    const origin = s._raycaster.ray.origin;
    const dir = s._raycaster.ray.direction;
    const b = origin.dot(dir);
    const c = origin.dot(origin) - 1.0;
    const disc = b * b - c;

    if (disc < 0) {
      s.dom.hudLatLon.textContent = "--";
      return;
    }

    const t = -b - Math.sqrt(disc);
    if (t < 0) {
      s.dom.hudLatLon.textContent = "--";
      return;
    }

    const hit = s._vHit.copy(origin).addScaledVector(dir, t).normalize();
    const lat = (Math.asin(clamp(hit.y, -1, 1)) * 180) / Math.PI;
    const lon = (Math.atan2(-hit.z, hit.x) * 180) / Math.PI;
    s.dom.hudLatLon.textContent = formatLatLon(lat, lon);
  }

  function resizeRenderer(s) {
    if (!s || !s.renderer || !s.camera || !s.dom.stage) return;
    const w = Math.max(1, s.dom.stage.clientWidth);
    const h = Math.max(1, s.dom.stage.clientHeight);
    s.camera.aspect = w / h;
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
    if ("ACESFilmicToneMapping" in THREE) {
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.06;
    }
    stage.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, w / h, 0.002, 260);

    const stars = buildStarfield(THREE);
    scene.add(stars.points);

    const globeGeo = new THREE.SphereGeometry(1, 224, 112);
    const globeMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.86,
      metalness: 0.04,
    });
    const globeMesh = new THREE.Mesh(globeGeo, globeMat);
    scene.add(globeMesh);

    const atmo = buildAtmosphere(THREE);
    scene.add(atmo.group);

    const grid = buildLatLonGrid(THREE);
    scene.add(grid.group);

    const sunLight = new THREE.DirectionalLight(0xfffaf0, 2.25);
    scene.add(sunLight);

    const ambientLight = new THREE.AmbientLight(0x8ea4c4, 0.45);
    scene.add(ambientLight);

    const hemiLight = new THREE.HemisphereLight(0xb8cde8, 0x1c2230, 0.25);
    scene.add(hemiLight);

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
    s.sunLight = sunLight;
    s.ambientLight = ambientLight;
    s.hemiLight = hemiLight;

    // Reusable scratch vectors (avoid per-frame allocations)
    s._vFocus = new THREE.Vector3();
    s._vWorldY = new THREE.Vector3(0, 1, 0);
    s._vNorth = new THREE.Vector3();
    s._vEast = new THREE.Vector3();
    s._vFwd = new THREE.Vector3();
    s._vCam = new THREE.Vector3();
    s._vUp = new THREE.Vector3();
    s._vHit = new THREE.Vector3();
    s._ndc = new THREE.Vector2();
    s._raycaster = new THREE.Raycaster();

    updateSun(s);
    updateRelief(s);
    updateCamera(s);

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
        s.isDragging = true;
        s.velTheta = 0;
        s.velPhi = 0;
        stage.classList.add("gv3d-dragging");
      } else if (pointers.size === 2) {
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
      }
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
      s.targetAltitude = clamp(
        s.targetAltitude * factor,
        DEFAULTS.minAltitude,
        DEFAULTS.maxAltitude
      );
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
    canvas.addEventListener("webglcontextlost", onContextLost);

    s.cleanups.push(function () {
      canvas.removeEventListener("contextmenu", onContextMenu);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("wheel", onWheel);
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

      const damp = 1 - Math.exp(-dt * 11);
      s.theta += (s.targetTheta - s.theta) * damp;
      s.phi += (s.targetPhi - s.phi) * damp;
      s.altitude += (s.targetAltitude - s.altitude) * damp;
      s.tilt += (s.targetTilt - s.tilt) * damp;
      s.heading += (s.targetHeading - s.heading) * damp;

      updateCamera(s);
      s.renderer.render(s.scene, s.camera);
    }
    s.rafId = requestAnimationFrame(tick);
  }

  function applyTextures(s, colorSource, heightSource) {
    const THREE = s.THREE;
    const maxAniso =
      s.renderer && s.renderer.capabilities
        ? s.renderer.capabilities.getMaxAnisotropy()
        : 1;

    const newColorTex = createTexture(THREE, colorSource, true, maxAniso);
    const newHeightTex = createTexture(THREE, heightSource, false, maxAniso);

    if (s.colorTex) {
      s.colorTex.dispose();
    }
    if (s.heightTex) {
      s.heightTex.dispose();
    }

    s.colorTex = newColorTex;
    s.heightTex = newHeightTex;
    s.hasHeight = Boolean(newHeightTex);

    s.globeMat.map = newColorTex;
    s.globeMat.displacementMap = newHeightTex;
    s.globeMat.bumpMap = newHeightTex;
    s.globeMat.needsUpdate = true;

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
        close();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    s.cleanups.push(function () {
      window.removeEventListener("keydown", onKeyDown);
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
      s.targetTheta = DEFAULTS.theta;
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

    if (s.colorTex) {
      s.colorTex.dispose();
      s.colorTex = null;
    }
    if (s.heightTex) {
      s.heightTex.dispose();
      s.heightTex = null;
    }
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
      s.atmo.geometries.forEach(function (g) {
        g.dispose();
      });
      s.atmo.materials.forEach(function (m) {
        m.dispose();
      });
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

  // onPlay: given by the timeline, to start and pause its movie from here.
  async function open(colorImage, heightImage, onPlay) {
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
        sunLight: null,
        ambientLight: null,
        hemiLight: null,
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
        autoSpin: DEFAULTS.autoSpin,
        showGrid: DEFAULTS.showGrid,
      };
      bindToolbar(state);
    }

    const s = state;
    const play = s.dom.overlay.querySelector('[data-action="play"]');
    play.hidden = !onPlay;
    play.onclick = onPlay || null;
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
    isOpen: function () {
      return state !== null;
    },
    // The canvases given to open() have been drawn on again. Mipmaps of a picture that changes
    // every frame cost more than they are worth.
    refresh: function () {
      if (!state) return;
      [state.colorTex, state.heightTex].forEach(function (tex) {
        if (!tex) return;
        tex.generateMipmaps = false;
        tex.minFilter = 1006; // THREE.LinearFilter
        tex.needsUpdate = true;
      });
    },
  };
})(typeof window !== "undefined" ? window : globalThis);
