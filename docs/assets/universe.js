/* LeakLens universe — dependency-free WebGL2 scenes for the static site.
   Everything drawn here comes from the checked-in fixtures or the documented
   benchmark counts; nothing simulates a scan that did not happen. */
import { fixtures } from "./fixtures.mjs";

const TAU = Math.PI * 2;
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)");
const registry = new Set();
let scheduled = 0;
let lastFrame = 0;
let installed = false;

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const mix = (a, b, t) => a + (b - a) * t;
const smooth = (edge0, edge1, value) => {
  const t = clamp((value - edge0) / (edge1 - edge0 || 1), 0, 1);
  return t * t * (3 - 2 * t);
};
const hex = (value) => {
  const n = parseInt(value.replace("#", ""), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

const COLORS = {
  teal: hex("#5eead4"),
  cyan: hex("#22d3ee"),
  violet: hex("#a78bfa"),
  blue: hex("#8ab4ff"),
  amber: hex("#f7c65a"),
  red: hex("#ff7f7f"),
  green: hex("#7ee787"),
  steel: hex("#5b7fa6"),
  white: hex("#eaf6ff"),
};

/* --- mat4 (column-major, gl-matrix layout) ------------------------------- */
const perspective = (out, fovy, aspect, near, far) => {
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
};

const lookAt = (out, eye, center, up) => {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len;
  zy /= len;
  zz /= len;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz);
  if (len < 1e-6) {
    xx = 1;
    xy = 0;
    xz = 0;
  } else {
    xx /= len;
    xy /= len;
    xz /= len;
  }
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
};

const multiply = (out, a, b) => {
  for (let c = 0; c < 4; c += 1) {
    for (let r = 0; r < 4; r += 1) {
      out[c * 4 + r] =
        a[r] * b[c * 4] +
        a[4 + r] * b[c * 4 + 1] +
        a[8 + r] * b[c * 4 + 2] +
        a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
};

/* --- shaders ------------------------------------------------------------- */
/* Every scene shares one atmosphere: a fog term in clip space fades far
   geometry toward the horizon colour, so depth reads without depth testing. */
const FOG = `
  uniform vec3 uFogColor;
  uniform float uFogNear;
  uniform float uFogFar;
`;

const POINT_VS = `#version 300 es
in vec3 aPos;
in vec3 aColor;
in float aSize;
in float aAlpha;
uniform mat4 uVP;
uniform float uTime;
uniform float uDrift;
uniform float uScale;
uniform float uDpr;
${FOG}
out vec3 vColor;
out float vAlpha;
out float vFog;
out float vSeed;
void main() {
  float seed = fract(sin(dot(aPos, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
  vec3 p = aPos;
  p.x += sin(uTime * 0.43 + seed * 6.283) * uDrift;
  p.y += cos(uTime * 0.37 + seed * 5.117) * uDrift;
  p.z += sin(uTime * 0.31 + seed * 3.731) * uDrift;
  vec4 clip = uVP * vec4(p, 1.0);
  gl_Position = clip;
  float depth = clamp(1.0 / max(clip.w, 0.001), 0.0, 1.0);
  gl_PointSize = clamp(aSize * uScale * depth * uDpr, 0.0, 46.0);
  vColor = aColor;
  vAlpha = aAlpha * (0.86 + 0.14 * sin(uTime * 1.7 + seed * 6.283));
  vFog = smoothstep(uFogNear, uFogFar, clip.w);
  vSeed = seed;
}`;

const POINT_FS = `#version 300 es
precision highp float;
in vec3 vColor;
in float vAlpha;
in float vFog;
in float vSeed;
uniform vec3 uFogColor;
out vec4 outColor;
void main() {
  vec2 d = gl_PointCoord - vec2(0.5);
  float dist = length(d);
  if (dist > 0.5) discard;
  float core = smoothstep(0.5, 0.07, dist);
  float halo = smoothstep(0.5, 0.11, dist);
  float rim = smoothstep(0.46, 0.3, dist) - smoothstep(0.3, 0.16, dist);
  // Cold inner core, violet prismatic rim: one sprite reads as a light, not a dot.
  vec3 color = mix(vColor, vColor * vec3(0.8, 0.95, 1.15), halo * 0.22);
  color = mix(color, vec3(0.72, 0.6, 1.0), rim * 0.3);
  float alpha = (core * 0.82 + halo * halo * 0.5) * vAlpha;
  alpha *= 1.0 - vFog * 0.92;
  if (alpha < 0.004) discard;
  color = mix(color, uFogColor, vFog * 0.8);
  outColor = vec4(color * (0.5 + core * 0.55), alpha);
}`;

const LINE_VS = `#version 300 es
in vec3 aPos;
in vec3 aColor;
in float aAlpha;
uniform mat4 uVP;
${FOG}
out vec3 vColor;
out float vAlpha;
out float vFog;
void main() {
  vec4 clip = uVP * vec4(aPos, 1.0);
  gl_Position = clip;
  vColor = aColor;
  vAlpha = aAlpha;
  vFog = smoothstep(uFogNear, uFogFar, clip.w);
}`;

const LINE_FS = `#version 300 es
precision highp float;
in vec3 vColor;
in float vAlpha;
in float vFog;
uniform vec3 uFogColor;
out vec4 outColor;
void main() {
  float alpha = vAlpha * (1.0 - vFog * 0.9);
  if (alpha < 0.004) discard;
  outColor = vec4(mix(vColor, uFogColor, vFog * 0.75), alpha);
}`;

/* Triangles exist only for glass: low-alpha membranes with bright edges drawn
   as lines on top. Additive blending makes overlaps read as thicker glass. */
const MESH_VS = `#version 300 es
in vec3 aPos;
in vec3 aColor;
in float aAlpha;
uniform mat4 uVP;
${FOG}
out vec3 vColor;
out float vAlpha;
out float vFog;
void main() {
  vec4 clip = uVP * vec4(aPos, 1.0);
  gl_Position = clip;
  vColor = aColor;
  vAlpha = aAlpha;
  vFog = smoothstep(uFogNear, uFogFar, clip.w);
}`;

const MESH_FS = `#version 300 es
precision highp float;
in vec3 vColor;
in float vAlpha;
in float vFog;
uniform vec3 uFogColor;
out vec4 outColor;
void main() {
  float alpha = vAlpha * (1.0 - vFog * 0.9);
  if (alpha < 0.003) discard;
  outColor = vec4(mix(vColor, uFogColor, vFog * 0.8), alpha);
}`;

const BG_VS = `#version 300 es
void main() {
  vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  gl_Position = vec4(p[gl_VertexID], 0.0, 1.0);
}`;

const BG_FS = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform vec3 uTop;
uniform vec3 uBottom;
uniform vec3 uGlowColor;
uniform vec2 uGlowPos;
uniform float uGlowPower;
uniform float uAlpha;
uniform float uTime;
out vec4 outColor;
float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}
float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 5; i++) {
    v += a * noise(p);
    p = p * 2.03 + vec2(17.0, 9.0);
    a *= 0.5;
  }
  return v;
}
void main() {
  vec2 uv = gl_FragCoord.xy / uRes;
  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 q = vec2(uv.x * aspect, uv.y);
  vec3 color = mix(uBottom, uTop, smoothstep(0.0, 1.0, uv.y));

  // Two drifting nebula bands give the void structure and scale.
  float drift = uTime * 0.01;
  vec2 warp = vec2(fbm(q * 1.35 + drift), fbm(q * 1.35 - drift + 5.2));
  float neb = fbm(q * 1.5 + warp * 0.85 + vec2(0.0, drift * 2.0));
  neb = smoothstep(0.3, 0.92, neb);
  color += uGlowColor * neb * 0.07;

  // Primary and counter glow: the composition has two light sources.
  vec2 delta = (uv - uGlowPos) * vec2(aspect, 1.0);
  color += uGlowColor * 0.5 * exp(-dot(delta, delta) * uGlowPower * 1.3);
  vec2 counter = (uv - vec2(1.0 - uGlowPos.x, 1.0 - uGlowPos.y)) * vec2(aspect, 1.0);
  color += uGlowColor * 0.12 * exp(-dot(counter, counter) * uGlowPower * 0.9);

  // Sparse fixed stars: texture, not motion.
  vec2 cell = floor(gl_FragCoord.xy / 2.0);
  float star = step(0.9986, hash(cell));
  color += vec3(0.78, 0.93, 1.0) * star * (0.2 + 0.4 * hash(cell + 3.1));

  // Vignette keeps the centre of every scene legible; grain kills banding.
  float vig = smoothstep(1.15, 0.2, length((uv - 0.5) * vec2(aspect, 1.0)));
  color *= 0.32 + 0.68 * vig;
  float grain = (hash(gl_FragCoord.xy + fract(uTime) * 97.0) - 0.5) * 0.016;
  outColor = vec4(max(color + grain, 0.0), uAlpha);
}`;

/* --- tooltip ------------------------------------------------------------- */
let tip = null;
const tooltip = () => {
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "scene-tip";
    tip.setAttribute("role", "status");
    document.body.append(tip);
  }
  return tip;
};
const showTip = (html, x, y) => {
  const node = tooltip();
  node.innerHTML = html;
  node.classList.add("is-on");
  const pad = 14;
  const width = node.offsetWidth;
  node.style.transform = `translate3d(${Math.min(x + pad, window.innerWidth - width - 12)}px, ${y + pad}px, 0)`;
};
const hideTip = () => tip?.classList.remove("is-on");

/* --- stage --------------------------------------------------------------- */
export class Stage {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.options = options;
    this.gl = null;
    this.ok = false;
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.dprCap = options.dprCap || 1.75;
    this.points = null;
    this.lines = null;
    this.mesh = null;
    this.screen = null;
    this.screenW = 0;
    this.vp = new Float32Array(16);
    this.proj = new Float32Array(16);
    this.view = new Float32Array(16);
    this.eye = [0, 0, 3];
    this.camera = {
      yaw: options.yaw ?? 0,
      pitch: options.pitch ?? 0.18,
      dist: options.dist ?? 3.2,
      fov: options.fov ?? 46,
      target: options.target ?? [0, 0, 0],
    };
    this.time = 0;
    this.dirty = true;
    this.visible = false;
    this.onFrame = null;
    this.init();
  }

  init() {
    try {
      const gl = this.canvas.getContext("webgl2", {
        alpha: true,
        antialias: true,
        premultipliedAlpha: false,
        preserveDrawingBuffer: true,
        powerPreference: "low-power",
      });
      if (!gl) throw new Error("no webgl2");
      this.gl = gl;
      this.drawPoints = this.program(POINT_VS, POINT_FS, ["aPos", "aColor", "aSize", "aAlpha"]);
      this.drawLines = this.program(LINE_VS, LINE_FS, ["aPos", "aColor", "aAlpha"]);
      this.drawMesh = this.program(MESH_VS, MESH_FS, ["aPos", "aColor", "aAlpha"]);
      this.drawBg = this.program(BG_VS, BG_FS, []);
      this.emptyVao = gl.createVertexArray();
      this.bg = optionsBg(this.options);
      const fog = this.options.fog || {};
      this.fog = {
        color: new Float32Array(fog.color || (this.bg ? this.bg.bottom : [0.012, 0.022, 0.034])),
        near: fog.near ?? 2.2,
        far: fog.far ?? 9.5,
      };
      this.ok = true;
    } catch {
      this.ok = false;
      fallback(this.canvas);
    }
  }

  program(vsSource, fsSource, attributes) {
    const gl = this.gl;
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(shader) || "shader");
      }
      return shader;
    };
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vsSource));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fsSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program) || "link");
    }
    const buffers = [];
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    attributes.forEach((name, index) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(index);
      const size = name === "aAlpha" || name === "aSize" ? 1 : 3;
      gl.vertexAttribPointer(index, size, gl.FLOAT, false, 0, 0);
      buffers.push({ name, size, buffer });
    });
    gl.bindVertexArray(null);
    return {
      program,
      vao,
      buffers,
      uniforms: new Map(),
      use() {
        gl.useProgram(program);
      },
      uniform(name) {
        if (!this.uniforms.has(name)) this.uniforms.set(name, gl.getUniformLocation(program, name));
        return this.uniforms.get(name);
      },
    };
  }

  upload(target, name, data) {
    if (!this.ok) return;
    const gl = this.gl;
    const entry = target.buffers.find((item) => item.name === name);
    if (!entry) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, entry.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  }

  update(target, name, data) {
    if (!this.ok || !target) return;
    const gl = this.gl;
    const entry = target.buffers.find((item) => item.name === name);
    if (!entry) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, entry.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
  }

  setPoints({ positions, colors, sizes, alphas, drift = 0 }) {
    if (!this.ok) return null;
    const count = positions.length / 3;
    const target = { count, drift, vao: this.drawPoints.vao, buffers: this.drawPoints.buffers };
    this.upload(target, "aPos", positions);
    this.upload(target, "aColor", colors);
    this.upload(target, "aSize", sizes);
    this.upload(target, "aAlpha", alphas);
    this.points = target;
    this.screen = new Float32Array(count * 3);
    return target;
  }

  setLines({ positions, colors, alphas }) {
    if (!this.ok) return null;
    const target = { count: positions.length / 6, vao: this.drawLines.vao, buffers: this.drawLines.buffers };
    this.upload(target, "aPos", positions);
    this.upload(target, "aColor", colors);
    this.upload(target, "aAlpha", alphas);
    this.lines = target;
    return target;
  }

  /* Triangles for glass volumes and instrument faces. Drawn before lines so
     edges sit on top of the membrane. */
  setMesh({ positions, colors, alphas }) {
    if (!this.ok) return null;
    const target = { count: positions.length / 9, vao: this.drawMesh.vao, buffers: this.drawMesh.buffers };
    this.upload(target, "aPos", positions);
    this.upload(target, "aColor", colors);
    this.upload(target, "aAlpha", alphas);
    this.mesh = target;
    return target;
  }

  setCamera(partial) {
    Object.assign(this.camera, partial);
  }

  resize() {
    if (!this.ok) return;
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width));
    const height = Math.max(1, Math.round(rect.height));
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.dpr = Math.min(window.devicePixelRatio || 1, this.dprCap);
    this.canvas.width = Math.round(width * this.dpr);
    this.canvas.height = Math.round(height * this.dpr);
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    this.dirty = true;
  }

  render(t) {
    if (!this.ok) return;
    const gl = this.gl;
    this.resize();
    const { yaw, pitch, dist, fov, target } = this.camera;
    const cosPitch = Math.cos(pitch);
    this.eye = [
      target[0] + Math.sin(yaw) * cosPitch * dist,
      target[1] + Math.sin(pitch) * dist,
      target[2] + Math.cos(yaw) * cosPitch * dist,
    ];
    perspective(this.proj, (fov * Math.PI) / 180, this.width / Math.max(this.height, 1), 0.05, 40);
    lookAt(this.view, this.eye, target, [0, 1, 0]);
    multiply(this.vp, this.proj, this.view);

    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);

    if (this.bg) {
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      this.drawBackground(t);
    }

    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    if (this.mesh) this.renderMesh();
    if (this.lines) this.renderLines();
    if (this.points) this.renderPoints(t);
    this.projectPoints();
  }

  drawBackground(t) {
    const gl = this.gl;
    const draw = this.drawBg;
    draw.use();
    gl.bindVertexArray(this.emptyVao);
    gl.uniform2f(draw.uniform("uRes"), this.width, this.height);
    gl.uniform3fv(draw.uniform("uTop"), this.bg.top);
    gl.uniform3fv(draw.uniform("uBottom"), this.bg.bottom);
    gl.uniform3fv(draw.uniform("uGlowColor"), this.bg.glow);
    gl.uniform2fv(draw.uniform("uGlowPos"), this.bg.glowPos);
    gl.uniform1f(draw.uniform("uGlowPower"), this.bg.glowPower);
    gl.uniform1f(draw.uniform("uAlpha"), this.bg.alpha);
    gl.uniform1f(draw.uniform("uTime"), t);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  fogUniforms(draw) {
    const gl = this.gl;
    gl.uniform3fv(draw.uniform("uFogColor"), this.fog.color);
    gl.uniform1f(draw.uniform("uFogNear"), this.fog.near);
    gl.uniform1f(draw.uniform("uFogFar"), this.fog.far);
  }

  renderPoints(t) {
    const gl = this.gl;
    const draw = this.drawPoints;
    draw.use();
    gl.bindVertexArray(this.points.vao);
    const scale = (this.height * this.dpr) / (2 * Math.tan((this.camera.fov * Math.PI) / 360));
    gl.uniformMatrix4fv(draw.uniform("uVP"), false, this.vp);
    gl.uniform1f(draw.uniform("uTime"), t);
    gl.uniform1f(draw.uniform("uDrift"), REDUCED.matches ? 0 : this.points.drift);
    gl.uniform1f(draw.uniform("uScale"), scale);
    gl.uniform1f(draw.uniform("uDpr"), this.dpr);
    this.fogUniforms(draw);
    gl.drawArrays(gl.POINTS, 0, this.points.count);
  }

  renderLines() {
    const gl = this.gl;
    const draw = this.drawLines;
    draw.use();
    gl.bindVertexArray(this.lines.vao);
    gl.uniformMatrix4fv(draw.uniform("uVP"), false, this.vp);
    this.fogUniforms(draw);
    gl.drawArrays(gl.LINES, 0, this.lines.count * 2);
  }

  renderMesh() {
    const gl = this.gl;
    const draw = this.drawMesh;
    draw.use();
    gl.bindVertexArray(this.mesh.vao);
    gl.uniformMatrix4fv(draw.uniform("uVP"), false, this.vp);
    this.fogUniforms(draw);
    gl.drawArrays(gl.TRIANGLES, 0, this.mesh.count * 3);
  }

  /* Screen positions are cached for picking and DOM labels. */
  projectPoints(world = null) {
    if (!this.points) return;
    const m = this.vp;
    const out = this.screen;
    const positions = world || this.pointsWorld;
    if (!positions) return;
    for (let i = 0; i < this.points.count; i += 1) {
      const x = positions[i * 3];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 0.001) {
        out[i * 3 + 2] = 0;
        continue;
      }
      const ndcX = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
      const ndcY = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
      out[i * 3] = (ndcX * 0.5 + 0.5) * this.width;
      out[i * 3 + 1] = (1 - (ndcY * 0.5 + 0.5)) * this.height;
      out[i * 3 + 2] = w;
    }
  }

  trackPoints(world) {
    this.pointsWorld = world;
  }

  /* One world point to CSS pixels, for DOM labels that must stay selectable. */
  project(x, y, z) {
    const m = this.vp;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0.001) return null;
    return {
      x: ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w / 2 + 0.5) * this.width,
      y: (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w / 2 + 0.5)) * this.height,
    };
  }

  pick(clientX, clientY, radius = 26) {
    if (!this.screen) return -1;
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    let best = -1;
    let bestDistance = radius;
    for (let i = 0; i < this.points.count; i += 1) {
      if (!this.screen[i * 3 + 2]) continue;
      const distance = Math.hypot(this.screen[i * 3] - x, this.screen[i * 3 + 1] - y);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = i;
      }
    }
    return best;
  }

  invalidate() {
    this.dirty = true;
    if (REDUCED.matches && this.onFrame) {
      this.time = performance.now() / 1000;
      this.onFrame(this.time, performance.now());
      this.dirty = false;
      return;
    }
    this.render(this.time);
    schedule();
  }

  register(onFrame) {
    this.onFrame = onFrame;
    registry.add(this);
    if ("IntersectionObserver" in window) {
      this.observer = new IntersectionObserver(
        (entries) => {
          this.visible = entries.some((entry) => entry.isIntersecting);
          if (this.visible) schedule();
        },
        { rootMargin: "220px 0px" }
      );
      this.observer.observe(this.canvas);
    } else {
      this.visible = true;
    }
    if ("ResizeObserver" in window) {
      this.resizeObserver = new ResizeObserver(() => {
        this.resize();
        if (REDUCED.matches) this.invalidate();
      });
      this.resizeObserver.observe(this.canvas);
    }
    this.render(0);
    if (REDUCED.matches && this.onFrame) this.onFrame(0, performance.now());
    schedule();
    return this;
  }

  tick(ms) {
    if (!this.ok || !this.visible || !this.onFrame) return;
    if (document.hidden) return;
    this.time = ms / 1000;
    if (REDUCED.matches) {
      if (!this.dirty) return;
      this.dirty = false;
    }
    this.onFrame(this.time, ms);
  }

  destroy() {
    registry.delete(this);
    this.observer?.disconnect();
    this.resizeObserver?.disconnect();
    if (!this.ok) return;
    const gl = this.gl;
    for (const draw of [this.drawPoints, this.drawLines, this.drawMesh, this.drawBg]) {
      draw.buffers.forEach((entry) => gl.deleteBuffer(entry.buffer));
      gl.deleteVertexArray(draw.vao);
      gl.deleteProgram(draw.program);
    }
    gl.deleteVertexArray(this.emptyVao);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    this.ok = false;
  }
}

const optionsBg = (options) => {
  if (options.bg === false) return null;
  const bg = options.bg || {};
  return {
    top: bg.top || [0.035, 0.06, 0.09],
    bottom: bg.bottom || [0.008, 0.014, 0.024],
    glow: bg.glow || COLORS.teal,
    glowPos: bg.glowPos || [0.62, 0.46],
    glowPower: bg.glowPower ?? 2.4,
    alpha: bg.alpha ?? 0.85,
  };
};

/* Unsupported WebGL2 keeps the page usable: the caption stays, the canvas
   fades out, and one line explains where the same data is readable. */
export const fallback = (canvas) => {
  canvas.dataset.webgl = "off";
  canvas.parentElement?.classList.add("scene-fallback");
  if (canvas.dataset.fallback && !canvas.parentElement?.querySelector(".scene-note")) {
    const note = document.createElement("p");
    note.className = "scene-note";
    note.textContent = canvas.dataset.fallback;
    canvas.after(note);
  }
};

const schedule = () => {
  if (scheduled || REDUCED.matches) return;
  scheduled = requestAnimationFrame(loop);
};

const loop = (ms) => {
  scheduled = 0;
  if (document.hidden) return;
  if (ms - lastFrame < 15) {
    schedule();
    return;
  }
  lastFrame = ms;
  for (const scene of registry) scene.tick(ms);
  if (!REDUCED.matches) schedule();
};

if (!installed) {
  installed = true;
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) schedule();
  });
  // With reduced motion, scroll choreography jumps between still frames
  // instead of animating, so the journey still follows the page.
  addEventListener(
    "scroll",
    () => {
      if (REDUCED.matches) for (const scene of registry) scene.invalidate();
    },
    { passive: true }
  );
  REDUCED.addEventListener?.("change", () => {
    for (const scene of registry) scene.invalidate();
    schedule();
  });
}

/* --- shared data --------------------------------------------------------- */
const fraction = (() => {
  let seed = 0x9e3779b9;
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
})();

const plotFor = (id) => fixtures.overlaps.find((item) => item.id === id)?.plot;

/* Positions from the recorded split fixture, centred in a 3-D box. */
const splitPoints = (scale = 2.1) => {
  const plot = plotFor("overlap_exact");
  if (!plot) return { train: [], test: [], dup: [], links: [] };
  const map = (row, source) => ({
    x: (row.x - 0.5) * scale,
    y: (row.y - 0.5) * scale,
    z: (row.z - 0.5) * scale,
    dup: Boolean(row.dup),
    source,
    row,
  });
  const train = plot.train.map((row) => map(row, "train"));
  const test = plot.test.map((row) => map(row, "test"));
  const links = [];
  for (const point of test) {
    if (point.row.pair === null || point.row.pair === undefined) continue;
    const partner = train[point.row.pair];
    if (partner) links.push([point, partner]);
  }
  const dup = test.filter((point) => point.dup);
  return { train, test, dup, links, counts: plot.counts };
};

/* --- scene: homepage hero field ----------------------------------------- */
/* A spiral data galaxy: three arms, a dense core, orbit rings and dust. It is
   procedural composition, not measured data, so it carries no counts. */
const heroScene = (canvas) => {
  const stage = new Stage(canvas, {
    bg: {
      top: [0.028, 0.052, 0.08],
      bottom: [0.004, 0.008, 0.014],
      glowPos: [0.62, 0.5],
      glowPower: 2.4,
      alpha: 0.62,
    },
    fog: { near: 3.6, far: 14 },
    yaw: -0.45,
    pitch: 0.42,
    dist: 4.1,
    target: [-0.12, 0.02, 0],
    fov: 52,
    dprCap: 1.5,
  });
  if (!stage.ok) return;

  const wide = window.innerWidth > 760;
  const arms = 3;
  const armCount = wide ? 1180 : 520;
  const clumpCount = wide ? 46 : 20;
  const coreCount = wide ? 200 : 90;
  const dustCount = wide ? 260 : 110;
  const count = armCount + clumpCount + coreCount + dustCount;
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const size = new Float32Array(count);
  const alpha = new Float32Array(count);
  const TEAL = [0.26, 0.95, 0.85];
  const CYAN = [0.32, 0.84, 1];
  const VIOLET = [0.66, 0.54, 1];
  const WHITE = [0.86, 0.96, 1];

  const SCALE = 2;
  for (let i = 0; i < armCount; i += 1) {
    const arm = i % arms;
    const t = Math.pow(fraction(), 0.7);
    const radius = (0.28 + t * 2.05) * SCALE;
    const angle = (arm / arms) * TAU + t * 3.3 + (fraction() - 0.5) * 0.42;
    const spread = (0.04 + t * 0.13) * SCALE;
    pos[i * 3] = Math.cos(angle) * radius + (fraction() - 0.5) * spread;
    pos[i * 3 + 1] = (fraction() - 0.5) * (0.18 - t * 0.11) + Math.sin(angle * 2) * 0.025;
    pos[i * 3 + 2] = Math.sin(angle) * radius + (fraction() - 0.5) * spread;
    const tone = t < 0.22 ? WHITE : t < 0.62 ? TEAL : t < 0.86 ? CYAN : VIOLET;
    col.set(tone, i * 3);
    size[i] = 0.008 + (1 - t) * 0.02;
    alpha[i] = 0.55 + fraction() * 0.4;
  }

  // Soft clumps along the arms give the galaxy volume instead of a flat speckle.
  for (let i = 0; i < clumpCount; i += 1) {
    const j = armCount + i;
    const arm = i % arms;
    const t = 0.15 + Math.pow(fraction(), 0.8) * 0.85;
    const radius = (0.28 + t * 2.05) * SCALE;
    const angle = (arm / arms) * TAU + t * 3.3 + (fraction() - 0.5) * 0.5;
    pos[j * 3] = Math.cos(angle) * radius;
    pos[j * 3 + 1] = (fraction() - 0.5) * 0.14;
    pos[j * 3 + 2] = Math.sin(angle) * radius;
    col.set(t > 0.7 ? VIOLET : TEAL, j * 3);
    size[j] = 0.07 + fraction() * 0.14;
    alpha[j] = 0.05 + fraction() * 0.06;
  }

  const coreStart = armCount + clumpCount;
  for (let i = 0; i < coreCount; i += 1) {
    const j = coreStart + i;
    const r = Math.pow(fraction(), 1.8) * 0.26;
    const theta = fraction() * TAU;
    const phi = Math.acos(2 * fraction() - 1);
    pos[j * 3] = Math.sin(phi) * Math.cos(theta) * r;
    pos[j * 3 + 1] = Math.cos(phi) * r * 0.7;
    pos[j * 3 + 2] = Math.sin(phi) * Math.sin(theta) * r;
    col.set(fraction() > 0.45 ? WHITE : CYAN, j * 3);
    size[j] = 0.012 + fraction() * 0.026;
    alpha[j] = 0.5 + fraction() * 0.45;
  }
  // One large soft sprite reads as the core's light.
  const flare = coreStart + coreCount - 1;
  pos[flare * 3 + 1] = 0;
  size[flare] = 0.6;
  alpha[flare] = 0.55;

  const dustStart = armCount + clumpCount + coreCount;
  for (let i = 0; i < dustCount; i += 1) {
    const j = dustStart + i;
    const angle = fraction() * TAU;
    const radius = (2.2 + fraction() * 1.9) * SCALE;
    pos[j * 3] = Math.cos(angle) * radius;
    pos[j * 3 + 1] = (fraction() - 0.5) * 1.4;
    pos[j * 3 + 2] = Math.sin(angle) * radius;
    col.set(fraction() > 0.8 ? VIOLET : COLORS.steel, j * 3);
    size[j] = 0.004 + fraction() * 0.008;
    alpha[j] = 0.12 + fraction() * 0.2;
  }
  stage.setPoints({ positions: pos, colors: col, sizes: size, alphas: alpha, drift: 0.014 });

  // Orbit rings give the galaxy a measured, instrument-like structure.
  const ring = [];
  const ringCol = [];
  const ringAlpha = [];
  for (const [radius, tone, strength] of [
    [0.85 * SCALE, COLORS.teal, 0.22],
    [1.45 * SCALE, COLORS.cyan, 0.17],
    [2.1 * SCALE, COLORS.violet, 0.14],
  ]) {
    const steps = 96;
    for (let i = 0; i < steps; i += 1) {
      const a = (i / steps) * TAU;
      const b = ((i + 1) / steps) * TAU;
      ring.push(Math.cos(a) * radius, 0, Math.sin(a) * radius, Math.cos(b) * radius, 0, Math.sin(b) * radius);
      ringCol.push(...tone, ...tone);
      ringAlpha.push(strength, strength);
    }
  }
  for (let i = 0; i < 24; i += 1) {
    const a = (i / 24) * TAU;
    ring.push(Math.cos(a) * 2.1 * SCALE, 0, Math.sin(a) * 2.1 * SCALE, Math.cos(a) * 2.2 * SCALE, 0, Math.sin(a) * 2.2 * SCALE);
    ringCol.push(...COLORS.cyan, ...COLORS.cyan);
    ringAlpha.push(0.36, 0.36);
  }
  stage.setLines({
    positions: new Float32Array(ring),
    colors: new Float32Array(ringCol),
    alphas: new Float32Array(ringAlpha),
  });

  let px = 0;
  let py = 0;
  const host = canvas.parentElement || canvas;
  host.addEventListener(
    "pointermove",
    (event) => {
      px = (event.clientX / window.innerWidth - 0.5) * 2;
      py = (event.clientY / window.innerHeight - 0.5) * 2;
    },
    { passive: true }
  );
  host.addEventListener("pointerleave", () => {
    px = 0;
    py = 0;
  });

  stage.register((t) => {
    stage.setCamera({
      yaw: -0.45 + px * 0.22 + Math.sin(t * 0.045) * 0.09,
      pitch: clamp(0.42 - py * 0.08 + Math.sin(t * 0.03) * 0.02, 0.12, 0.78),
      dist: 4.1 + Math.sin(t * 0.05) * 0.08,
    });
    stage.render(t);
  });
};

/* --- scene: cinematic scroll journey ------------------------------------ */
const journeyScene = (canvas) => {
  const section = canvas.closest("[data-journey]");
  const stage = new Stage(canvas, {
    bg: {
      top: [0.022, 0.042, 0.066],
      bottom: [0.003, 0.006, 0.011],
      glowPos: [0.5, 0.5],
      glowPower: 2.6,
      alpha: 0.6,
    },
    fog: { near: 2.4, far: 9 },
    fov: 48,
    dprCap: 1.6,
  });
  if (!stage.ok || !section) return;
  const data = splitPoints(1.7);
  if (!data.train.length) return;

  const TRAIN_TONE = [0.26, 0.55, 1];
  const TEST_TONE = [1, 0.62, 0.16];
  const DUP_TONE = [1, 0.28, 0.36];
  const points = [
    ...data.train.map((point) => ({ point, kind: "train" })),
    ...data.test.map((point) => ({ point, kind: "test" })),
  ];
  const count = points.length;
  const base = points.map(({ point }) => [point.x, point.y, point.z]);
  const kind = points.map(({ point, kind: source }) => (source === "train" ? 0 : point.dup ? 2 : 1));
  const links = data.links.map(([test, train]) => [
    points.findIndex(({ point }) => point === test),
    points.findIndex(({ point }) => point === train),
  ]);

  // Rows plus their floor reflection, a travelling packet per duplicate pair
  // with a short trail, then dust.
  const TRAIL = 3;
  const slot = 1 + TRAIL;
  const dustCount = window.innerWidth < 760 ? 80 : 170;
  const packetBase = count * 2;
  const dustStart = packetBase + links.length * slot;
  const total = dustStart + dustCount;
  const merged = new Float32Array(total * 3);
  const mergedCol = new Float32Array(total * 3);
  const mergedSize = new Float32Array(total);
  const mergedAlpha = new Float32Array(total);
  for (let i = 0; i < dustCount; i += 1) {
    const j = dustStart + i;
    const angle = fraction() * TAU;
    const radius = 2.2 + fraction() * 3.4;
    merged[j * 3] = Math.cos(angle) * radius;
    merged[j * 3 + 1] = -0.8 + fraction() * 2.6;
    merged[j * 3 + 2] = Math.sin(angle) * radius * 0.7 - 1.2;
    const tone = fraction() > 0.85 ? COLORS.violet : COLORS.steel;
    mergedCol.set(tone, j * 3);
    mergedSize[j] = 0.006 + fraction() * 0.012;
    mergedAlpha[j] = 0.08 + fraction() * 0.14;
  }
  stage.setPoints({ positions: merged, colors: mergedCol, sizes: mergedSize, alphas: mergedAlpha, drift: 0.012 });
  stage.trackPoints(merged);

  // Ground plane, centre divider, scan-plane frame, glass-box edges, links.
  const linePos = [];
  const lineCol = [];
  const lineAlpha = [];
  const segment = (a, b, color, start, end) => {
    linePos.push(...a, ...b);
    lineCol.push(...color, ...color);
    lineAlpha.push(start, end);
  };
  for (let i = -4; i <= 4; i += 1) {
    segment([-3.4, -1.04, i * 0.55], [3.4, -1.04, i * 0.55], COLORS.steel, 0.22, 0.02);
    segment([i * 0.85, -1.04, -2.2], [i * 0.85, -1.04, 2.2], COLORS.steel, 0.18, 0.02);
  }
  segment([0, -1.04, -2.2], [0, 1.6, -2.2], COLORS.teal, 0.3, 0.02);
  const scanVertex = linePos.length / 3;
  for (let i = 0; i < 4; i += 1) segment([0, 0, 0], [0, 0, 0], COLORS.cyan, 0.18, 0.18);
  // Twelve edges per side, rewritten every frame as the halves separate.
  const boxVertex = linePos.length / 3;
  for (let side = 0; side < 2; side += 1) {
    for (let i = 0; i < 12; i += 1) {
      segment([0, 0, 0], [0, 0, 0], side === 0 ? COLORS.teal : [0.64, 0.55, 1], 0.26, 0.26);
    }
  }
  const linkVertex = linePos.length / 3;
  for (const [a, b] of links) {
    segment([merged[a * 3], merged[a * 3 + 1], merged[a * 3 + 2]], [merged[b * 3], merged[b * 3 + 1], merged[b * 3 + 2]], COLORS.red, 0, 0);
  }
  // One light stem per row grounds the cloud: it reads as a data city, not dots.
  const stemVertex = linePos.length / 3;
  points.forEach(({ kind: source }) => {
    const tone = source === 0 ? TRAIN_TONE : source === 2 ? DUP_TONE : TEST_TONE;
    segment([0, -1.03, 0], [0, 0, 0], tone, 0.02, 0.14);
  });
  const mirrorVertex = linePos.length / 3;
  points.forEach(({ kind: source }) => {
    const tone = source === 0 ? TRAIN_TONE : source === 2 ? DUP_TONE : TEST_TONE;
    segment([0, -1.03, 0], [0, 0, 0], tone, 0.02, 0.02);
  });
  // Instrument horizon: one ring and twelve ticks.
  const ringVertex = linePos.length / 3;
  for (let i = 0; i < 72; i += 1) {
    const a = (i / 72) * TAU;
    const b = ((i + 1) / 72) * TAU;
    segment([Math.cos(a) * 2.9, -1.03, Math.sin(a) * 2.9], [Math.cos(b) * 2.9, -1.03, Math.sin(b) * 2.9], COLORS.teal, 0.14, 0.14);
  }
  for (let i = 0; i < 12; i += 1) {
    const a = (i / 12) * TAU;
    segment(
      [Math.cos(a) * 2.75, -1.03, Math.sin(a) * 2.75],
      [Math.cos(a) * 2.62, -1.03, Math.sin(a) * 2.62],
      COLORS.cyan,
      0.4,
      0.4
    );
  }
  const lineLive = new Float32Array(linePos);
  const alphaLive = new Float32Array(lineAlpha);
  stage.setLines({
    positions: lineLive,
    colors: new Float32Array(lineCol),
    alphas: alphaLive,
  });

  // Glass: two volumes that separate, plus the scanning plane between them.
  const BOX = 36; // vertices per box: 6 faces x 2 triangles x 3
  const SCAN = 6;
  const meshPos = new Float32Array((BOX * 2 + SCAN) * 3);
  const meshCol = new Float32Array((BOX * 2 + SCAN) * 3);
  const meshAlpha = new Float32Array(BOX * 2 + SCAN);
  const faceAlpha = [0.028, 0.03, 0.04, 0.04, 0.075, 0.012];
  for (let side = 0; side < 2; side += 1) {
    const tone = side === 0 ? [0.16, 0.66, 0.7] : [0.5, 0.42, 0.98];
    for (let face = 0; face < 6; face += 1) {
      for (let v = 0; v < 6; v += 1) {
        const index = side * BOX + face * 6 + v;
        meshCol.set(tone, index * 3);
        meshAlpha[index] = faceAlpha[face];
      }
    }
  }
  const scanMesh = BOX * 2;
  for (let v = 0; v < SCAN; v += 1) {
    meshCol.set(COLORS.cyan, (scanMesh + v) * 3);
    meshAlpha[scanMesh + v] = 0.06;
  }
  stage.setMesh({ positions: meshPos, colors: meshCol, alphas: meshAlpha });

  const writeBox = (start, cx, h) => {
    const x0 = cx - h;
    const x1 = cx + h;
    const quad = (a, b, c, d) => {
      meshPos.set([...a, ...b, ...c, ...a, ...c, ...d], start);
      start += 18;
    };
    quad([x0, -h, -h], [x1, -h, -h], [x1, h, -h], [x0, h, -h]);
    quad([x1, -h, h], [x0, -h, h], [x0, h, h], [x1, h, h]);
    quad([x0, -h, h], [x0, -h, -h], [x0, h, -h], [x0, h, h]);
    quad([x1, -h, -h], [x1, -h, h], [x1, h, h], [x1, h, -h]);
    quad([x0, h, -h], [x1, h, -h], [x1, h, h], [x0, h, h]);
    quad([x0, -h, h], [x1, -h, h], [x1, -h, -h], [x0, -h, -h]);
  };

  const chapters = [...section.querySelectorAll("[data-chapter]")];
  const rail = section.querySelector("[data-journey-rail]");
  const counter = section.querySelector("[data-journey-count]");
  const readout = section.querySelector("[data-journey-readout]");
  let activeChapter = -1;

  const layout = (p) => {
    const sep = 1.15 * smooth(0.1, 0.55, p);
    const focus = smooth(0.58, 0.8, p);
    const t = performance.now() / 1000;
    points.forEach((point, i) => {
      const [x, y, z] = base[i];
      merged[i * 3] = x + (kind[i] === 0 ? -sep : sep);
      merged[i * 3 + 1] = y;
      merged[i * 3 + 2] = z;
      const isDup = kind[i] === 2;
      const color = kind[i] === 0 ? TRAIN_TONE : isDup ? DUP_TONE : TEST_TONE;
      mergedCol.set(color, i * 3);
      mergedSize[i] = isDup ? 0.035 * (1 + focus * 0.6) : kind[i] === 0 ? 0.024 : 0.028;
      const dim = isDup ? 1 : mix(1, 0.14, focus);
      mergedAlpha[i] = (isDup ? 1 : kind[i] === 0 ? 0.72 : 0.9) * dim;
      const mirror = count + i;
      merged[mirror * 3] = merged[i * 3];
      merged[mirror * 3 + 1] = -2.06 - merged[i * 3 + 1];
      merged[mirror * 3 + 2] = merged[i * 3 + 2];
      mergedCol.set(color, mirror * 3);
      mergedSize[mirror] = mergedSize[i] * 0.72;
      mergedAlpha[mirror] = mergedAlpha[i] * 0.16;
      const stem = (stemVertex + i * 2) * 3;
      lineLive[stem] = merged[i * 3];
      lineLive[stem + 1] = -1.03;
      lineLive[stem + 2] = merged[i * 3 + 2];
      lineLive[stem + 3] = merged[i * 3];
      lineLive[stem + 4] = merged[i * 3 + 1];
      lineLive[stem + 5] = merged[i * 3 + 2];
      alphaLive[stemVertex + i * 2] = 0.02;
      alphaLive[stemVertex + i * 2 + 1] = (isDup ? 0.4 : 0.12) * dim;
      const mstem = (mirrorVertex + i * 2) * 3;
      lineLive[mstem] = merged[mirror * 3];
      lineLive[mstem + 1] = -1.03;
      lineLive[mstem + 2] = merged[mirror * 3 + 2];
      lineLive[mstem + 3] = merged[mirror * 3];
      lineLive[mstem + 4] = merged[mirror * 3 + 1];
      lineLive[mstem + 5] = merged[mirror * 3 + 2];
      alphaLive[mirrorVertex + i * 2] = 0.01;
      alphaLive[mirrorVertex + i * 2 + 1] = (isDup ? 0.16 : 0.05) * dim;
    });
    const h = 0.95;
    let vi = boxVertex;
    for (const side of [-1, 1]) {
      const x0 = side * sep - h;
      const x1 = side * sep + h;
      const edges = [
        [x0, -h, -h, x1, -h, -h],
        [x0, -h, h, x1, -h, h],
        [x0, h, -h, x1, h, -h],
        [x0, h, h, x1, h, h],
        [x0, -h, -h, x0, -h, h],
        [x1, -h, -h, x1, -h, h],
        [x0, h, -h, x0, h, h],
        [x1, h, -h, x1, h, h],
        [x0, -h, -h, x0, h, -h],
        [x1, -h, -h, x1, h, -h],
        [x0, -h, h, x0, h, h],
        [x1, -h, h, x1, h, h],
      ];
      for (const edge of edges) {
        lineLive.set(edge, vi * 3);
        vi += 2;
      }
    }
    writeBox(0, -sep, h);
    writeBox(BOX * 3, sep, h);

    // A scanning plane sweeps the space as the story advances: inspection, not
    // a simulated scan. Its frame and membrane share the scroll position.
    const scanZ = mix(-1.9, 1.9, smooth(0.04, 0.96, p)) + Math.sin(t * 0.4) * 0.03;
    const quad = [
      [-3.4, -1.02, scanZ],
      [3.4, -1.02, scanZ],
      [3.4, 1.35, scanZ],
      [-3.4, 1.35, scanZ],
    ];
    meshPos.set([...quad[0], ...quad[1], ...quad[2], ...quad[0], ...quad[2], ...quad[3]], scanMesh * 3);
    const frame = [
      quad[0], quad[1],
      quad[1], quad[2],
      quad[2], quad[3],
      quad[3], quad[0],
    ];
    frame.forEach((vertex, i) => lineLive.set(vertex, (scanVertex + i) * 3));
    for (let i = 0; i < 8; i += 1) alphaLive[scanVertex + i] = i % 2 ? 0.08 : 0.03;

    const travel = smooth(0.3, 0.55, p);
    links.forEach(([a, b], i) => {
      const head = (t * (REDUCED.matches ? 0 : 0.24) + i * 0.137) % 1;
      for (let k = 0; k < slot; k += 1) {
        const idx = packetBase + i * slot + k;
        const phase = (head - k * 0.035 + 1) % 1;
        merged[idx * 3] = mix(merged[a * 3], merged[b * 3], phase);
        merged[idx * 3 + 1] = mix(merged[a * 3 + 1], merged[b * 3 + 1], phase) + Math.sin(phase * Math.PI) * 0.24;
        merged[idx * 3 + 2] = mix(merged[a * 3 + 2], merged[b * 3 + 2], phase);
        mergedCol.set(k === 0 ? COLORS.red : COLORS.amber, idx * 3);
        mergedSize[idx] = k === 0 ? 0.03 : 0.02 * (1 - k / (slot + 1));
        mergedAlpha[idx] = (k === 0 ? 1 : 0.5 * (1 - k / slot)) * travel;
      }
    });
    links.forEach(([a, b], i) => {
      const offset = (linkVertex + i * 2) * 3;
      lineLive[offset] = merged[a * 3];
      lineLive[offset + 1] = merged[a * 3 + 1];
      lineLive[offset + 2] = merged[a * 3 + 2];
      lineLive[offset + 3] = merged[b * 3];
      lineLive[offset + 4] = merged[b * 3 + 1];
      lineLive[offset + 5] = merged[b * 3 + 2];
      alphaLive[linkVertex + i * 2] = 0.5 * travel;
      alphaLive[linkVertex + i * 2 + 1] = 0.14 * travel;
    });
    return { focus, sep };
  };

  const cameraAt = (p) => {
    const keys = [
      { at: 0, yaw: -1.05, pitch: 0.36, dist: 5.2, target: [0, 0.06, 0] },
      { at: 0.34, yaw: -0.12, pitch: 0.1, dist: 2.9, target: [0, 0.02, 0] },
      { at: 0.68, yaw: 0.5, pitch: 0.06, dist: 2.5, target: [0, 0.02, 0] },
      { at: 1, yaw: 0.92, pitch: 0.58, dist: 4.5, target: [0, 0.1, 0] },
    ];
    let i = 0;
    while (i < keys.length - 2 && p > keys[i + 1].at) i += 1;
    const a = keys[i];
    const b = keys[i + 1];
    const q = smooth(0, 1, (p - a.at) / Math.max(0.0001, b.at - a.at));
    return {
      yaw: mix(a.yaw, b.yaw, q),
      pitch: mix(a.pitch, b.pitch, q),
      dist: mix(a.dist, b.dist, q),
      target: [mix(a.target[0], b.target[0], q), mix(a.target[1], b.target[1], q), mix(a.target[2], b.target[2], q)],
    };
  };

  let px = 0;
  let py = 0;
  section.addEventListener(
    "pointermove",
    (event) => {
      px = (event.clientX / window.innerWidth - 0.5) * 2;
      py = (event.clientY / window.innerHeight - 0.5) * 2;
    },
    { passive: true }
  );
  section.addEventListener("pointerleave", () => {
    px = 0;
    py = 0;
  });

  stage.register((t) => {
    const rect = section.getBoundingClientRect();
    const totalScroll = Math.max(1, section.offsetHeight - window.innerHeight);
    const p = clamp(-rect.top / totalScroll, 0, 1);
    const { focus } = layout(p);
    stage.update(stage.points, "aPos", merged);
    stage.update(stage.points, "aColor", mergedCol);
    stage.update(stage.points, "aSize", mergedSize);
    stage.update(stage.points, "aAlpha", mergedAlpha);
    stage.update(stage.mesh, "aPos", meshPos);
    stage.update(stage.lines, "aPos", lineLive);
    stage.update(stage.lines, "aAlpha", alphaLive);
    const camera = cameraAt(p);
    camera.yaw += px * 0.05 + Math.sin(t * 0.07) * 0.015;
    camera.pitch = clamp(camera.pitch - py * 0.03, 0.02, 0.9);
    stage.setCamera(camera);
    stage.render(t);

    const chapter = p < 0.34 ? 0 : p < 0.68 ? 1 : 2;
    if (chapter !== activeChapter) {
      activeChapter = chapter;
      chapters.forEach((node, index) => node.classList.toggle("is-on", index === chapter));
    }
    if (rail) rail.style.transform = `scaleX(${Math.max(0.02, p).toFixed(4)})`;
    if (counter) counter.textContent = String(Math.round(20 * smooth(0.34, 0.6, p)));
    if (readout) readout.dataset.focus = String(focus > 0.5);
  });
  layout(0);
};

/* --- scene: detection pathways ------------------------------------------ */
const detectionScene = (canvas) => {
  const stage = new Stage(canvas, {
    bg: false,
    fov: 46,
    yaw: -0.12,
    pitch: 0.24,
    dist: 2.05,
    target: [0, 0, 0],
    dprCap: 1.5,
  });
  if (!stage.ok) return;
  const categories = [
    { id: "data", label: "Dataset statistics", count: 3 },
    { id: "splits", label: "Split integrity", count: 3 },
    { id: "pipeline", label: "Pipeline order", count: 3 },
    { id: "tuning", label: "Tuning and CV", count: 2 },
    { id: "time", label: "Time order", count: 1 },
    { id: "repro", label: "Reproducibility", count: 2 },
  ];
  const nodes = [];
  categories.forEach((category, index) => {
    const angle = (index / categories.length) * TAU - Math.PI / 2;
    const hub = [Math.cos(angle) * 1.62, Math.sin(angle) * 0.5, Math.sin(index * 1.7) * 0.22];
    nodes.push({ ...category, hub, angle, active: 0, target: 0 });
  });
  const core = [0, 0, 0];

  const dust = nodes.map((node) => node.count * 2);
  const pointCount =
    1 +
    nodes.length * 3 +
    nodes.reduce((sum, node) => sum + node.count, 0) +
    dust.reduce((sum, n) => sum + n, 0);
  const pos = new Float32Array(pointCount * 3);
  const col = new Float32Array(pointCount * 3);
  const size = new Float32Array(pointCount);
  const alpha = new Float32Array(pointCount);
  pos.set(core, 0);
  col.set(COLORS.white, 0);
  size[0] = 0.18;
  alpha[0] = 1;

  let cursor = 1;
  const hubIndex = new Map();
  const leafIndex = new Map();
  for (const node of nodes) {
    hubIndex.set(node.id, cursor);
    pos.set(node.hub, cursor * 3);
    col.set(COLORS.teal, cursor * 3);
    size[cursor] = 0.1;
    alpha[cursor] = 1;
    cursor += 1;
    const leaves = [];
    for (let i = 0; i < node.count; i += 1) {
      leaves.push(cursor);
      const spread = 0.3;
      const theta = (i / node.count) * TAU + node.angle;
      pos[cursor * 3] = node.hub[0] + Math.cos(theta) * spread;
      pos[cursor * 3 + 1] = node.hub[1] + Math.sin(theta) * spread * 0.62;
      pos[cursor * 3 + 2] = node.hub[2] + Math.sin(theta * 1.7) * 0.24;
      col.set(COLORS.cyan, cursor * 3);
      size[cursor] = 0.07;
      alpha[cursor] = 0.9;
      cursor += 1;
    }
    leafIndex.set(node.id, leaves);
    // Ambient dust gives each category visual mass; it carries no count.
    const dustCount = node.count * 2;
    for (let i = 0; i < dustCount; i += 1) {
      const theta = i * 2.399 + node.angle;
      const radius = 0.22 + ((i * 0.37) % 0.3);
      pos[cursor * 3] = node.hub[0] + Math.cos(theta) * radius;
      pos[cursor * 3 + 1] = node.hub[1] + Math.sin(theta) * radius * 0.55;
      pos[cursor * 3 + 2] = node.hub[2] + Math.sin(theta * 1.3) * 0.26;
      col.set(COLORS.steel, cursor * 3);
      size[cursor] = 0.036;
      alpha[cursor] = 0.4;
      cursor += 1;
    }
  }
  // Trailing slots carry one packet per hub-to-core path.
  const packetStart = cursor;
  for (const node of nodes) {
    pos.set(node.hub, cursor * 3);
    col.set(COLORS.violet, cursor * 3);
    size[cursor] = 0.026;
    alpha[cursor] = 0;
    cursor += 1;
  }
  // A soft halo makes each hub legible before any interaction.
  for (const node of nodes) {
    pos.set(node.hub, cursor * 3);
    col.set(COLORS.teal, cursor * 3);
    size[cursor] = 0.42;
    alpha[cursor] = 0.08;
    cursor += 1;
  }
  stage.setPoints({ positions: pos, colors: col, sizes: size, alphas: alpha, drift: 0.008 });
  stage.trackPoints(pos);

  // A translucent octahedron marks the shared root as an instrument core.
  const CORE_R = 0.34;
  const coreVerts = [
    [0, CORE_R, 0], [CORE_R, 0, 0], [0, 0, CORE_R],
    [CORE_R, 0, 0], [0, -CORE_R, 0], [0, 0, CORE_R],
    [0, -CORE_R, 0], [-CORE_R, 0, 0], [0, 0, CORE_R],
    [-CORE_R, 0, 0], [0, CORE_R, 0], [0, 0, CORE_R],
    [0, CORE_R, 0], [0, 0, -CORE_R], [CORE_R, 0, 0],
    [CORE_R, 0, 0], [0, 0, -CORE_R], [0, -CORE_R, 0],
    [0, -CORE_R, 0], [0, 0, -CORE_R], [-CORE_R, 0, 0],
    [-CORE_R, 0, 0], [0, 0, -CORE_R], [0, CORE_R, 0],
  ];
  const corePos = new Float32Array(coreVerts.flat());
  const coreAlpha = new Float32Array(coreVerts.length).fill(0.07);
  coreVerts.forEach((_, i) => coreAlpha[i] = i % 3 === 0 ? 0.14 : 0.06);
  const coreCol = new Float32Array(coreVerts.length * 3);
  for (let i = 0; i < coreVerts.length; i += 1) coreCol.set([0.6, 0.88, 1], i * 3);
  stage.setMesh({ positions: corePos, colors: coreCol, alphas: coreAlpha });

  const linePairs = [];
  for (const node of nodes) {
    linePairs.push([hubIndex.get(node.id), 0]);
    for (const leaf of leafIndex.get(node.id)) linePairs.push([hubIndex.get(node.id), leaf]);
  }
  const ORBIT = 96;
  const lpos = new Float32Array((linePairs.length + ORBIT) * 6);
  const lcol = new Float32Array((linePairs.length + ORBIT) * 6);
  const lalpha = new Float32Array((linePairs.length + ORBIT) * 2);
  linePairs.forEach(([a, b], i) => {
    lpos.set([pos[a * 3], pos[a * 3 + 1], pos[a * 3 + 2], pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]], i * 6);
    lcol.set([...COLORS.teal, ...COLORS.teal], i * 6);
    lalpha[i * 2] = a === 0 || b === 0 ? 0.2 : 0.4;
    lalpha[i * 2 + 1] = a === 0 || b === 0 ? 0.7 : 0.1;
  });
  // Two tilted instrument orbits around the core add measured depth.
  for (let i = 0; i < ORBIT; i += 1) {
    const ring = i < 48 ? 0 : 1;
    const k = i % 48;
    const radius = ring ? 1.16 : 0.74;
    const tilt = ring ? 0.22 : -0.14;
    const a = (k / 48) * TAU;
    const b = ((k + 1) / 48) * TAU;
    const at = (linePairs.length + i) * 6;
    lpos.set(
      [Math.cos(a) * radius, Math.sin(a) * radius * 0.52, Math.sin(a) * tilt, Math.cos(b) * radius, Math.sin(b) * radius * 0.52, Math.sin(b) * tilt],
      at
    );
    lcol.set([...COLORS.cyan, ...COLORS.cyan], at);
    lalpha[(linePairs.length + i) * 2] = ring ? 0.3 : 0.22;
    lalpha[(linePairs.length + i) * 2 + 1] = ring ? 0.3 : 0.22;
  }
  stage.setLines({ positions: lpos, colors: lcol, alphas: lalpha });

  // Category names stay in the DOM so they are readable without the shader.
  const labels = nodes.map((node) => {
    const label = document.createElement("span");
    label.className = "pathway-label";
    label.textContent = `${node.label} · ${node.count}`;
    canvas.parentElement.append(label);
    return label;
  });

  const setEmphasis = (id) => {
    for (const node of nodes) node.target = id === node.id ? 1 : 0;
    if (REDUCED.matches) stage.invalidate();
  };

  document.querySelectorAll("[data-detect-grid] [data-category]").forEach((card) => {
    card.addEventListener("pointerenter", () => setEmphasis(card.dataset.category));
    card.addEventListener("pointerleave", () => {
      if (!card.matches(":focus-within")) setEmphasis(null);
    });
    card.addEventListener("focusin", () => setEmphasis(card.dataset.category));
    card.addEventListener("focusout", () => setEmphasis(null));
  });
  document.querySelectorAll("[data-filter]").forEach((chip) => {
    chip.addEventListener("click", () => setEmphasis(chip.dataset.filter === "all" ? null : chip.dataset.filter));
  });

  // Dust must not shadow a hub, so hit-test the six hubs directly.
  const nearestHub = (event) => {
    if (!stage.screen) return null;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    let best = null;
    let bestDistance = 34;
    for (const node of nodes) {
      const index = hubIndex.get(node.id);
      if (!stage.screen[index * 3 + 2]) continue;
      const distance = Math.hypot(stage.screen[index * 3] - x, stage.screen[index * 3 + 1] - y);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = node;
      }
    }
    return best;
  };

  canvas.addEventListener("pointermove", (event) => {
    const node = nearestHub(event);
    if (node) {
      showTip(`<strong>${node.label}</strong><span>${node.count} detector kind${node.count === 1 ? "" : "s"} · click to filter</span>`, event.clientX, event.clientY);
      canvas.style.cursor = "pointer";
    } else {
      hideTip();
      canvas.style.cursor = "";
    }
  });
  canvas.addEventListener("pointerleave", hideTip);
  canvas.addEventListener("click", (event) => {
    const node = nearestHub(event);
    if (!node) return;
    document.querySelector(`[data-filter="${node.id}"]`)?.click();
    setEmphasis(node.id);
  });

  stage.register((t) => {
    let dirty = false;
    nodes.forEach((node, i) => {
      const next = mix(node.active, node.target, 0.12);
      if (Math.abs(next - node.active) > 0.001) dirty = true;
      node.active = next;
      const index = hubIndex.get(node.id);
      size[index] = 0.06 + node.active * 0.04;
      alpha[index] = 0.8 + node.active * 0.2;
      col.set(node.active > 0.4 ? COLORS.cyan : COLORS.teal, index * 3);
      for (const leaf of leafIndex.get(node.id)) alpha[leaf] = 0.5 + node.active * 0.5;

      const phase = (t * 0.32 + i * 0.17) % 1;
      const packet = packetStart + i;
      pos[packet * 3] = node.hub[0] * (1 - phase);
      pos[packet * 3 + 1] = node.hub[1] * (1 - phase) + Math.sin(phase * Math.PI) * 0.12;
      pos[packet * 3 + 2] = node.hub[2] * (1 - phase);
      alpha[packet] = (0.22 + node.active * 0.75) * Math.sin(phase * Math.PI);
    });
    if (dirty || !REDUCED.matches) {
      stage.update(stage.points, "aPos", pos);
      stage.update(stage.points, "aColor", col);
      stage.update(stage.points, "aSize", size);
      stage.update(stage.points, "aAlpha", alpha);
    }
    stage.setCamera({ yaw: -0.12 + Math.sin(t * 0.08) * 0.08, pitch: 0.24 + Math.sin(t * 0.05) * 0.03 });
    stage.render(t);
    nodes.forEach((node, i) => {
      const at = stage.project(node.hub[0], node.hub[1] + 0.26, node.hub[2]);
      const label = labels[i];
      if (!at) {
        label.style.opacity = "0";
        return;
      }
      label.style.opacity = node.active > 0.4 ? "1" : "0.72";
      label.style.transform = `translate3d(${at.x}px, ${at.y}px, 0) translate(-50%, -50%)`;
    });
  });
  stage.setCamera({ yaw: -0.12 });
  stage.render(0);
  setEmphasis(null);
};

/* --- scene: benchmark columns ------------------------------------------- */
const benchmarkScene = (canvas) => {
  const stage = new Stage(canvas, {
    bg: false,
    fov: 44,
    yaw: 0.16,
    pitch: 0.22,
    dist: 3.2,
    target: [0, 0.62, 0],
    dprCap: 1.5,
  });
  if (!stage.ok) return;
  // Recorded counts only: docs/BENCHMARK.md, docs/DATA_BENCHMARK.md,
  // docs/REALWORLD.md and docs/AI_REALWORLD.md.
  const columns = [
    { label: "scanner cases", value: 63, tone: "leaky", source: "docs/BENCHMARK.md" },
    { label: "scanner clean", value: 54, tone: "clean", source: "docs/BENCHMARK.md" },
    { label: "advanced cases", value: 32, tone: "mixed", source: "docs/BENCHMARK.md" },
    { label: "dataset leaky", value: 9, tone: "leaky", source: "docs/DATA_BENCHMARK.md" },
    { label: "dataset clean", value: 3, tone: "clean", source: "docs/DATA_BENCHMARK.md" },
    { label: "real-world leaks", value: 5, tone: "leaky", source: "docs/REALWORLD.md" },
    { label: "real-world clean", value: 3, tone: "clean", source: "docs/REALWORLD.md" },
  ];
  const max = 63;
  const points = [];
  const colors = [];
  const sizes = [];
  const alphas = [];
  const centers = [];
  const step = 0.78;
  const start = -((columns.length - 1) * step) / 2;
  columns.forEach((column, index) => {
    const x = start + index * step;
    const height = (column.value / max) * 1.7;
    const tone = column.tone === "leaky" ? COLORS.red : column.tone === "clean" ? COLORS.teal : COLORS.violet;
    const rows = Math.max(4, Math.round(height * 34));
    for (let i = 0; i < rows; i += 1) {
      points.push(x, 0.02 + (i / Math.max(1, rows - 1)) * height, 0);
      colors.push(...tone);
      sizes.push(0.075);
      alphas.push(0.45 + (i / rows) * 0.55);
    }
    points.push(x, height + 0.05, 0);
    colors.push(...tone);
    sizes.push(0.15);
    alphas.push(1);
    centers.push({ x, height, column });
  });
  const pos = new Float32Array(points);
  stage.setPoints({
    positions: pos,
    colors: new Float32Array(colors),
    sizes: new Float32Array(sizes),
    alphas: new Float32Array(alphas),
    drift: 0.004,
  });
  stage.trackPoints(pos);

  // Glass prisms and a floor slab give the chart optical depth; the dots stay
  // the recorded values.
  const BOX = 36;
  const SLAB = 6;
  const meshCount = centers.length * BOX + SLAB;
  const meshPos = new Float32Array(meshCount * 3);
  const meshCol = new Float32Array(meshCount * 3);
  const meshAlpha = new Float32Array(meshCount);
  const faceAlpha = [0.12, 0.14, 0.22, 0.22, 0.4, 0.05];
  centers.forEach((center, index) => {
    const tone = center.column.tone === "leaky" ? [0.9, 0.24, 0.3] : center.column.tone === "clean" ? [0.2, 0.8, 0.75] : [0.55, 0.45, 1];
    const hw = 0.24;
    const h = center.height;
    const x0 = center.x - hw;
    const x1 = center.x + hw;
    const z0 = -hw;
    const z1 = hw;
    let start = index * BOX;
    const quad = (a, b, c, d) => {
      meshPos.set([...a, ...b, ...c, ...a, ...c, ...d], start * 3);
      for (let v = 0; v < 6; v += 1) {
        meshCol.set(tone, (start + v) * 3);
        meshAlpha[start + v] = faceAlpha[Math.floor((start - index * BOX) / 6)];
      }
      start += 6;
    };
    quad([x0, 0, z0], [x1, 0, z0], [x1, h, z0], [x0, h, z0]);
    quad([x1, 0, z1], [x0, 0, z1], [x0, h, z1], [x1, h, z1]);
    quad([x0, 0, z1], [x0, 0, z0], [x0, h, z0], [x0, h, z1]);
    quad([x1, 0, z0], [x1, 0, z1], [x1, h, z1], [x1, h, z0]);
    quad([x0, h, z0], [x1, h, z0], [x1, h, z1], [x0, h, z1]);
    quad([x0, 0, z1], [x1, 0, z1], [x1, 0, z0], [x0, 0, z0]);
  });
  const slab = centers.length * BOX;
  meshPos.set([-2.7, -0.02, -1.5, 2.7, -0.02, -1.5, 2.7, -0.02, 1.5, -2.7, -0.02, -1.5, 2.7, -0.02, 1.5, -2.7, -0.02, 1.5], slab * 3);
  for (let v = 0; v < SLAB; v += 1) {
    meshCol.set(COLORS.teal, (slab + v) * 3);
    meshAlpha[slab + v] = 0.035;
  }
  stage.setMesh({ positions: meshPos, colors: meshCol, alphas: meshAlpha });

  // Floor grid and a baseline for each column.
  const grid = [];
  const gridCol = [];
  const gridAlpha = [];
  const push = (a, b, color, alpha) => {
    grid.push(...a, ...b);
    gridCol.push(...color, ...color);
    gridAlpha.push(alpha, alpha * 0.4);
  };
  for (let i = -3; i <= 3; i += 1) {
    push([i * step, 0, -1.4], [i * step, 0, 1.4], COLORS.steel, 0.16);
  }
  for (let i = -2; i <= 2; i += 1) {
    push([-2.4, 0, i * 0.55], [2.4, 0, i * 0.55], COLORS.steel, 0.1);
  }
  for (const mark of [20, 40, 60]) {
    const y = (mark / max) * 1.7;
    push([-2.55, y, -1.2], [2.55, y, -1.2], COLORS.steel, 0.14);
  }
  for (const center of centers) {
    const tone = center.column.tone === "leaky" ? COLORS.red : center.column.tone === "clean" ? COLORS.teal : COLORS.violet;
    push([center.x, 0.01, 0], [center.x, center.height, 0], tone, 0.2);
    const hw = 0.24;
    const h = center.height;
    const corners = [
      [center.x - hw, 0, -hw],
      [center.x + hw, 0, -hw],
      [center.x + hw, 0, hw],
      [center.x - hw, 0, hw],
    ];
    corners.forEach((corner, i) => {
      const next = corners[(i + 1) % 4];
      push(corner, [corner[0], h, corner[2]], tone, 0.5);
      push(corner, next, tone, 0.32);
      push([corner[0], h, corner[2]], [next[0], h, next[2]], tone, 0.7);
    });
  }
  stage.setLines({ positions: new Float32Array(grid), colors: new Float32Array(gridCol), alphas: new Float32Array(gridAlpha) });

  const labels = centers.map((center) => {
    const label = document.createElement("span");
    label.className = "bench-label";
    label.textContent = String(center.column.value);
    label.style.color =
      center.column.tone === "leaky" ? "#ffb3b3" : center.column.tone === "clean" ? "#8ff0e2" : "#c4b5fd";
    canvas.parentElement.append(label);
    return label;
  });
  const names = centers.map((center) => {
    const label = document.createElement("span");
    label.className = "bench-label bench-name";
    label.textContent = center.column.label;
    canvas.parentElement.append(label);
    return label;
  });

  let hovered = -1;
  canvas.addEventListener("pointermove", (event) => {
    const index = stage.pick(event.clientX, event.clientY, 34);
    if (index >= 0) {
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const nearest = centers.reduce(
        (best, center, i) => (Math.abs(center.x * 120 - x) < Math.abs(centers[best].x * 120 - x) ? i : best),
        0
      );
      hovered = nearest;
      const center = centers[nearest];
      showTip(
        `<strong>${center.column.value}</strong><span>${center.column.label} · recorded in ${center.column.source}</span>`,
        event.clientX,
        event.clientY
      );
      canvas.style.cursor = "crosshair";
    } else {
      hideTip();
      canvas.style.cursor = "";
      hovered = -1;
    }
  });
  canvas.addEventListener("pointerleave", () => {
    hideTip();
    hovered = -1;
  });

  stage.register((t) => {
    stage.setCamera({ yaw: 0.16 + Math.sin(t * 0.06) * 0.1, pitch: 0.22 + Math.sin(t * 0.045) * 0.02 });
    stage.render(t);
    centers.forEach((center, i) => {
      const at = stage.project(center.x, center.height + 0.14, 0);
      labels[i].style.opacity = at ? "0.9" : "0";
      if (at) labels[i].style.transform = `translate3d(${at.x}px, ${at.y}px, 0) translate(-50%, -50%)`;
      const base = stage.project(center.x, -0.06, 0.55);
      names[i].style.opacity = base ? "0.7" : "0";
      if (base) names[i].style.transform = `translate3d(${base.x}px, ${base.y}px, 0) translate(-50%, -50%)`;
    });
  });
};

/* --- scene: demo constellation ------------------------------------------ */
const demoScene = (canvas) => {
  const stage = new Stage(canvas, { bg: false, fov: 44, yaw: 0.1, pitch: 0.16, dist: 3.6, dprCap: 1.5 });
  if (!stage.ok) return;
  // The panel is much wider than tall, so the map is stretched into a wide ellipse.
  const wide = 2.2;
  const root = document.querySelector("[data-demo]");
  const groups = [
    { id: "code", label: "Code" },
    { id: "datasets", label: "Datasets" },
    { id: "overlaps", label: "Splits" },
  ];
  const nodes = [];
  const groupFixtures = new Map(groups.map((group) => [group.id, []]));
  for (const fixture of fixtures.code) groupFixtures.get("code").push(fixture);
  for (const fixture of fixtures.datasets) groupFixtures.get("datasets").push(fixture);
  for (const fixture of fixtures.overlaps) groupFixtures.get("overlaps").push(fixture);

  const positions = [];
  const colors = [];
  const sizes = [];
  const alphas = [];
  let index = 0;
  groups.forEach((group, groupIndex) => {
    const list = groupFixtures.get(group.id);
    const baseAngle = (groupIndex / groups.length) * TAU - Math.PI / 2;
    list.forEach((fixture, itemIndex) => {
      const spread = list.length > 1 ? (itemIndex / (list.length - 1) - 0.5) * 0.85 : 0;
      const angle = baseAngle + spread;
      const radius = 1.0 + (itemIndex % 2) * 0.12;
      const y = Math.sin(angle) * radius * 0.5 + (group.id === "overlaps" ? 0.26 : 0);
      const x = Math.cos(angle) * radius * wide;
      const high = fixture.findings.filter((finding) => finding.severity === "high").length;
      const tone = fixture.clean ? COLORS.green : high ? COLORS.red : COLORS.amber;
      positions.push(x, y, Math.sin(itemIndex * 1.3 + groupIndex) * 0.2);
      colors.push(...tone);
      sizes.push(fixture.clean ? 0.17 : 0.2 + Math.min(0.08, fixture.findings.length * 0.012));
      alphas.push(1);
      const lift = group.id === "overlaps" ? 0.26 : 0;
      // The three short code names sit on one arc; stagger them by pixels so they never collide.
      const labelShift = group.id === "code" ? (itemIndex - (list.length - 1) / 2) * 26 : 0;
      nodes.push({
        fixture,
        group: group.id,
        index,
        x,
        y,
        lx: Math.cos(angle) * 1.42 * wide,
        ly: Math.sin(angle) * 0.78 + lift,
        lz: Math.sin(itemIndex * 1.3 + groupIndex) * 0.2,
        labelShift,
      });
      index += 1;
    });
  });
  const count = nodes.length;
  // Ambient dust fills the map with the rest of the universe; it is decoration, not fixtures.
  const dustCount = window.innerWidth < 760 ? 70 : 130;
  for (let i = 0; i < dustCount; i += 1) {
    const angle = fraction() * TAU;
    const radius = 1.05 + fraction() * 0.75;
    positions.push(Math.cos(angle) * radius * wide, Math.sin(angle) * radius * 0.5, (fraction() - 0.5) * 0.9);
    const tone = fraction() > 0.82 ? COLORS.violet : COLORS.steel;
    colors.push(...tone);
    sizes.push(0.03 + fraction() * 0.06);
    alphas.push(0.3 + fraction() * 0.25);
  }
  // One satellite per recorded finding, orbiting its fixture only while that
  // fixture is selected: the satellite count is the real finding count.
  const satellites = [];
  nodes.forEach((node, i) => {
    node.sats = (node.fixture.findings || []).map((finding, k) => {
      const index = positions.length / 3;
      const angle = (k / Math.max(1, node.fixture.findings.length)) * TAU + i * 1.7;
      positions.push(node.x + Math.cos(angle) * 0.24, node.y + Math.sin(angle) * 0.18, node.lz + Math.sin(angle) * 0.1);
      colors.push(
        ...(finding.severity === "high" ? COLORS.red : finding.severity === "medium" ? COLORS.amber : COLORS.steel)
      );
      sizes.push(0.035);
      alphas.push(0);
      satellites.push({ node, index, angle, k });
      return index;
    });
  });
  // A soft halo per fixture gives each node presence at a glance.
  const halos = nodes.map((node) => {
    const index = positions.length / 3;
    positions.push(node.x, node.y, node.lz);
    const high = node.fixture.findings?.some((finding) => finding.severity === "high");
    colors.push(...(node.fixture.clean ? COLORS.green : high ? COLORS.red : COLORS.amber));
    sizes.push(0.5);
    alphas.push(0.08);
    return index;
  });
  const pos = new Float32Array(positions);
  const tone = new Float32Array(colors);
  const baseSize = new Float32Array(sizes);
  const baseAlpha = new Float32Array(alphas);
  const liveSize = new Float32Array(baseSize);
  const liveAlpha = new Float32Array(baseAlpha);
  stage.setPoints({ positions: pos, colors: tone, sizes: liveSize, alphas: liveAlpha, drift: 0.012 });
  stage.trackPoints(pos);

  const ring = [];
  const ringCol = [];
  const ringAlpha = [];
  const groupsAt = groups.map((group, groupIndex) => {
    const angle = (groupIndex / groups.length) * TAU - Math.PI / 2;
    return { ...group, angle };
  });
  const arc = [];
  const arcCol = [];
  const arcAlpha = [];
  groupsAt.forEach((group) => {
    const steps = 36;
    for (let i = 0; i < steps; i += 1) {
      const a = group.angle - 0.5 + (i / steps);
      const b = group.angle - 0.5 + ((i + 1) / steps);
      arc.push([Math.cos(a) * 1.35 * wide, Math.sin(a) * 0.67, 0], [Math.cos(b) * 1.35 * wide, Math.sin(b) * 0.67, 0]);
      arcCol.push([...COLORS.steel, ...COLORS.steel]);
      arcAlpha.push(0.8, 0.8);
    }
  });
  ring.push(...arc.flat(2));
  ringCol.push(...arcCol.flat(2));
  ringAlpha.push(...arcAlpha);
  // Short spokes tie each name to its node, so labels read as part of the map.
  for (const node of nodes) {
    ring.push(node.x, node.y, node.lz, node.lx, node.ly, node.lz);
    ringCol.push(...COLORS.steel, ...COLORS.steel);
    ringAlpha.push(0.5, 0.2);
  }
  // Focus instrument: a selection ring plus one filament per recorded finding.
  const FOCUS_SEGS = 40;
  const focusVertex = ring.length / 3;
  for (let i = 0; i < FOCUS_SEGS + satellites.length; i += 1) {
    ring.push(0, 0, 0, 0, 0, 0);
    ringCol.push(...COLORS.cyan, ...COLORS.cyan);
    ringAlpha.push(0, 0);
  }
  const ringPos = new Float32Array(ring);
  const ringAlphaArr = new Float32Array(ringAlpha);
  stage.setLines({ positions: ringPos, colors: new Float32Array(ringCol), alphas: ringAlphaArr });

  // DOM labels sit outside the canvas so the names stay selectable and readable.
  const labels = nodes.map((node) => {
    const label = document.createElement("span");
    label.className = "constellation-label";
    label.textContent = node.fixture.name;
    canvas.parentElement.append(label);
    return label;
  });

  const hud = document.querySelector("[data-constellation-hud]");
  const hudName = hud?.querySelector("[data-hud-name]");
  const hudMeta = hud?.querySelector("[data-hud-meta]");
  let hudFor = "";

  const select = (node) => {
    document.querySelector(`[data-fixture="${node.fixture.id}"] button`)?.click();
  };

  canvas.addEventListener("click", (event) => {
    const hit = stage.pick(event.clientX, event.clientY, 30);
    if (hit >= 0 && hit < count) select(nodes[hit]);
  });
  canvas.addEventListener("pointermove", (event) => {
    const hit = stage.pick(event.clientX, event.clientY, 30);
    if (hit >= 0 && hit < count) {
      const node = nodes[hit];
      const high = node.fixture.findings.filter((finding) => finding.severity === "high").length;
      const summary = node.fixture.clean
        ? "clean fixture"
        : `${node.fixture.findings.length} finding${node.fixture.findings.length === 1 ? "" : "s"}${high ? ` · ${high} high` : ""}`;
      showTip(
        `<strong>${node.fixture.name}</strong><span>${summary} · trust ${node.fixture.trustScore ?? "—"}/100 · click to open</span>`,
        event.clientX,
        event.clientY
      );
      canvas.style.cursor = "pointer";
    } else {
      hideTip();
      canvas.style.cursor = "";
    }
  });
  canvas.addEventListener("pointerleave", hideTip);

  const activeFixture = () => root?.dataset.activeFixture || "";
  // Selection changes must repaint even with reduced motion.
  root?.addEventListener("click", () => stage.invalidate());
  let camX = 0;
  let camY = 0;
  let camZ = 0;
  let camDist = 3.6;
  stage.register((t) => {
    const active = activeFixture();
    const focusNode = nodes.find((node) => node.fixture.id === active) || null;
    const targetX = focusNode ? focusNode.x : 0;
    const targetY = focusNode ? focusNode.y : 0;
    const targetZ = focusNode ? focusNode.lz : 0;
    camX = mix(camX, targetX, 0.07);
    camY = mix(camY, targetY, 0.07);
    camZ = mix(camZ, targetZ, 0.07);
    camDist = mix(camDist, focusNode ? 2.6 : 3.1, 0.06);

    if (hud && active !== hudFor) {
      hudFor = active;
      if (focusNode) {
        const counts = { high: 0, medium: 0, low: 0 };
        for (const finding of focusNode.fixture.findings || []) counts[finding.severity] += 1;
        const total = counts.high + counts.medium + counts.low;
        hudName.textContent = focusNode.fixture.name;
        hudMeta.textContent = total
          ? `trust ${focusNode.fixture.trustScore ?? "—"}/100 · ${total} finding${total === 1 ? "" : "s"} (${counts.high} high · ${counts.medium} medium)`
          : `trust ${focusNode.fixture.trustScore ?? "—"}/100 · clean fixture`;
      }
    }

    nodes.forEach((node, i) => {
      const on = node.fixture.id === active;
      liveSize[i] = baseSize[i] * (on ? 1.6 : 1);
      liveAlpha[i] = active ? (on ? 1 : baseAlpha[i] * 0.38) : baseAlpha[i];
    });
    for (let i = count; i < count + dustCount; i += 1) liveAlpha[i] = baseAlpha[i] * (active ? 0.3 : 1);
    for (const sat of satellites) {
      const on = focusNode === sat.node;
      liveAlpha[sat.index] = on ? 1 : 0;
      liveSize[sat.index] = on ? 0.07 : 0.02;
    }
    halos.forEach((index, i) => {
      const node = nodes[i];
      liveAlpha[index] = active ? (node.fixture.id === active ? 0.2 : 0.06) : 0.1;
    });
    stage.update(stage.points, "aSize", liveSize);
    stage.update(stage.points, "aAlpha", liveAlpha);

    const pulse = 0.3 + Math.sin(t * 1.6) * 0.012;
    for (let i = 0; i < FOCUS_SEGS; i += 1) {
      const a = (i / FOCUS_SEGS) * TAU;
      const b = ((i + 1) / FOCUS_SEGS) * TAU;
      const start = (focusVertex + i * 2) * 3;
      if (focusNode) {
        ringPos[start] = focusNode.x + Math.cos(a) * pulse;
        ringPos[start + 1] = focusNode.y + Math.sin(a) * pulse;
        ringPos[start + 2] = focusNode.lz;
        ringPos[start + 3] = focusNode.x + Math.cos(b) * pulse;
        ringPos[start + 4] = focusNode.y + Math.sin(b) * pulse;
        ringPos[start + 5] = focusNode.lz;
      } else {
        ringPos.fill(0, start, start + 6);
      }
      ringAlphaArr[focusVertex + i * 2] = focusNode ? (i % 5 === 0 ? 0.7 : 0.24) : 0;
      ringAlphaArr[focusVertex + i * 2 + 1] = focusNode ? (i % 5 === 0 ? 0.7 : 0.24) : 0;
    }
    satellites.forEach((sat, i) => {
      const on = focusNode === sat.node;
      const start = (focusVertex + FOCUS_SEGS + i) * 2;
      const offset = start * 3;
      ringPos[offset] = sat.node.x;
      ringPos[offset + 1] = sat.node.y;
      ringPos[offset + 2] = sat.node.lz;
      ringPos[offset + 3] = pos[sat.index * 3];
      ringPos[offset + 4] = pos[sat.index * 3 + 1];
      ringPos[offset + 5] = pos[sat.index * 3 + 2];
      ringAlphaArr[start] = on ? 0.2 : 0;
      ringAlphaArr[start + 1] = on ? 0.5 : 0;
    });
    stage.update(stage.lines, "aPos", ringPos);
    stage.update(stage.lines, "aAlpha", ringAlphaArr);

    stage.setCamera({
      yaw: 0.1 + Math.sin(t * 0.1) * 0.12,
      pitch: 0.16 + Math.sin(t * 0.07) * 0.03,
      dist: camDist,
      target: [camX, camY, camZ],
    });
    stage.render(t);
    nodes.forEach((node, i) => {
      const label = labels[i];
      const at = stage.project(node.lx, node.ly, node.lz);
      const visible = Boolean(at);
      label.style.transform = `translate3d(${at ? at.x : 0}px, ${at ? at.y + node.labelShift : 0}px, 0)`;
      label.style.opacity = active && node.fixture.id !== active ? "0.45" : "1";
      label.classList.toggle("is-on", visible);
      label.classList.toggle("is-active", node.fixture.id === active);
    });
  });
};

/* --- scene: documentation ambience -------------------------------------- */
const docsScene = (canvas) => {
  const stage = new Stage(canvas, {
    bg: { top: [0.03, 0.05, 0.075], bottom: [0.006, 0.01, 0.018], glowPos: [0.2, 0.15], glowPower: 3.4, alpha: 0.75 },
    yaw: 0.4,
    pitch: 0.1,
    dist: 3,
    fov: 55,
    dprCap: 1.2,
  });
  if (!stage.ok) return;
  const count = window.innerWidth < 760 ? 120 : 260;
  const pos = new Float32Array((count + 1) * 3);
  const col = new Float32Array((count + 1) * 3);
  const size = new Float32Array(count + 1);
  const alpha = new Float32Array(count + 1);
  for (let i = 0; i < count; i += 1) {
    pos[i * 3] = (fraction() - 0.5) * 4.2;
    pos[i * 3 + 1] = (fraction() - 0.5) * 2.6;
    pos[i * 3 + 2] = (fraction() - 0.5) * 2.4;
    const tone = fraction() > 0.82 ? COLORS.violet : COLORS.teal;
    col.set(tone, i * 3);
    size[i] = 0.004 + fraction() * 0.006;
    alpha[i] = 0.12 + fraction() * 0.2;
  }
  // One soft source behind the masthead anchors the field.
  pos[count * 3] = -0.3;
  pos[count * 3 + 1] = 0.5;
  pos[count * 3 + 2] = -1.4;
  col.set(COLORS.teal, count * 3);
  size[count] = 1.4;
  alpha[count] = 0.12;
  stage.setPoints({ positions: pos, colors: col, sizes: size, alphas: alpha, drift: 0.04 });

  // Three slow orbital arcs give the documentation field structure without
  // competing with the text.
  const arclines = [];
  const arccol = [];
  const arcalpha = [];
  const spin = [1.12, 1.62, 2.16];
  spin.forEach((radius, r) => {
    const segs = 84;
    for (let i = 0; i < segs; i += 1) {
      const a = (i / segs) * TAU;
      const b = ((i + 1) / segs) * TAU;
      const tilt = 0.1 + r * 0.12;
      arclines.push(
        Math.cos(a) * radius,
        Math.sin(a) * radius * 0.38,
        Math.sin(a * 1.3) * tilt,
        Math.cos(b) * radius,
        Math.sin(b) * radius * 0.38,
        Math.sin(b * 1.3) * tilt
      );
      arccol.push(...(r === 1 ? COLORS.cyan : COLORS.teal), ...(r === 1 ? COLORS.cyan : COLORS.teal));
      arcalpha.push(0.16 - r * 0.025, 0.16 - r * 0.025);
    }
  });
  stage.setLines({ positions: new Float32Array(arclines), colors: new Float32Array(arccol), alphas: new Float32Array(arcalpha) });

  stage.register((t) => {
    stage.setCamera({
      yaw: 0.4 + Math.sin(t * 0.035) * 0.12,
      pitch: 0.1 + Math.sin(t * 0.026) * 0.04,
    });
    stage.render(t);
  });
};

/* --- scene: live scan sweep --------------------------------------------- */
const liveScene = (canvas) => {
  const stage = new Stage(canvas, {
    bg: { top: [0.032, 0.055, 0.082], bottom: [0.006, 0.011, 0.019], glowPos: [0.5, 0.62], glowPower: 3, alpha: 0.8 },
    yaw: 0.02,
    pitch: 0.42,
    dist: 3.4,
    fov: 48,
    dprCap: 1.4,
  });
  if (!stage.ok) return;

  const grid = [];
  const gridCol = [];
  const gridAlpha = [];
  for (let i = -5; i <= 5; i += 1) {
    grid.push([i * 0.42, -0.4, -1.6], [i * 0.42, -0.4, 1.6]);
    gridCol.push([...COLORS.steel, ...COLORS.steel]);
    gridAlpha.push(0.24, 0.02);
  }
  for (let i = -5; i <= 5; i += 1) {
    grid.push([-2.1, -0.4, i * 0.32], [2.1, -0.4, i * 0.32]);
    gridCol.push([...COLORS.steel, ...COLORS.steel]);
    gridAlpha.push(0.04, 0.18);
  }
  // Concentric holographic rings and a cone of beams: instrument geometry that
  // only energises while a real request is in flight.
  const RING_SEGS = 64;
  const RINGS = 3;
  const ringStart = grid.length / 2;
  for (let r = 0; r < RINGS; r += 1) {
    for (let i = 0; i < RING_SEGS; i += 1) {
      grid.push([0, -0.37, 0], [0, -0.37, 0]);
      gridCol.push([...COLORS.cyan, ...COLORS.cyan]);
      gridAlpha.push(0, 0);
    }
  }
  const BEAM = 12;
  const beamStart = grid.length / 2;
  for (let i = 0; i < BEAM; i += 1) {
    grid.push([0, -0.37, 0], [0, -0.37, 0]);
    gridCol.push([...COLORS.teal, ...COLORS.teal]);
    gridAlpha.push(0, 0);
  }
  // The final segment is the sweep line; it is rewritten every frame.
  grid.push([-2.0, -0.37, 0], [2.0, -0.37, 0]);
  gridCol.push([...COLORS.cyan, ...COLORS.cyan]);
  gridAlpha.push(0.5, 0.06);
  const gridPos = new Float32Array(grid.flat(2));
  const gridColArr = new Float32Array(gridCol.flat(2));
  const gridAlphaArr = new Float32Array(gridAlpha);
  stage.setLines({ positions: gridPos, colors: gridColArr, alphas: gridAlphaArr });
  const sweepIndex = gridPos.length - 6;

  // A glass disc under the rings makes the instrument feel physical.
  const DISC = 48;
  const discPos = new Float32Array(DISC * 9);
  const discCol = new Float32Array(DISC * 9);
  const discAlpha = new Float32Array(DISC * 3);
  for (let i = 0; i < DISC; i += 1) {
    const a = (i / DISC) * TAU;
    const b = ((i + 1) / DISC) * TAU;
    discPos.set([0, -0.39, 0, Math.cos(a) * 1.18, -0.39, Math.sin(a) * 1.18, Math.cos(b) * 1.18, -0.39, Math.sin(b) * 1.18], i * 9);
    discCol.set([...COLORS.teal, ...COLORS.teal, ...COLORS.teal], i * 9);
    discAlpha.set([0.09, 0.03, 0.03], i * 3);
  }
  stage.setMesh({ positions: discPos, colors: discCol, alphas: discAlpha });

  const dotCount = 220;
  const pos = new Float32Array(dotCount * 3);
  const col = new Float32Array(dotCount * 3);
  const size = new Float32Array(dotCount);
  const alpha = new Float32Array(dotCount);
  for (let i = 0; i < dotCount; i += 1) {
    pos[i * 3] = (fraction() - 0.5) * 3.8;
    pos[i * 3 + 1] = -0.38;
    pos[i * 3 + 2] = (fraction() - 0.5) * 2.8;
    col.set(COLORS.teal, i * 3);
    size[i] = 0.005 + fraction() * 0.004;
    alpha[i] = 0.2 + fraction() * 0.4;
  }
  stage.setPoints({ positions: pos, colors: col, sizes: size, alphas: alpha, drift: 0 });

  // The sweep only runs while the page reports a real request in flight.
  const progress = document.querySelector("[data-progress]");
  let scanning = false;
  if (progress) {
    const sync = () => {
      scanning = !progress.hidden;
      canvas.dataset.scanning = String(scanning);
      if (REDUCED.matches) stage.invalidate();
    };
    sync();
    new MutationObserver(sync).observe(progress, { attributes: true, attributeFilter: ["hidden"] });
  }

  stage.register((t) => {
    const z = scanning ? Math.sin(t * 1.4) * 1.3 : 0.45 + Math.sin(t * 0.2) * 0.08;
    gridPos[sweepIndex + 2] = z;
    gridPos[sweepIndex + 5] = z;
    gridAlphaArr[gridAlphaArr.length - 2] = scanning ? 0.55 : 0.14;
    gridAlphaArr[gridAlphaArr.length - 1] = scanning ? 0.08 : 0.02;
    for (let r = 0; r < RINGS; r += 1) {
      const phase = scanning ? (t * 0.32 + r / RINGS) % 1 : 0;
      const radius = 0.42 + r * 0.26 + phase * 0.7;
      const alpha = scanning ? (1 - phase) * 0.42 : 0.16 + Math.sin(t * 0.6 + r) * 0.03;
      for (let i = 0; i < RING_SEGS; i += 1) {
        const a = (i / RING_SEGS) * TAU;
        const b = ((i + 1) / RING_SEGS) * TAU;
        const at = (ringStart + r * RING_SEGS + i) * 6;
        gridPos[at] = Math.cos(a) * radius;
        gridPos[at + 1] = -0.37;
        gridPos[at + 2] = Math.sin(a) * radius;
        gridPos[at + 3] = Math.cos(b) * radius;
        gridPos[at + 4] = -0.37;
        gridPos[at + 5] = Math.sin(b) * radius;
        gridAlphaArr[(ringStart + r * RING_SEGS + i) * 2] = alpha;
        gridAlphaArr[(ringStart + r * RING_SEGS + i) * 2 + 1] = alpha;
      }
    }
    for (let i = 0; i < BEAM; i += 1) {
      const a = (i / BEAM) * TAU + t * 0.08;
      const at = (beamStart + i) * 6;
      gridPos[at] = Math.cos(a) * 0.9;
      gridPos[at + 1] = -0.37;
      gridPos[at + 2] = Math.sin(a) * 0.9;
      gridPos[at + 3] = Math.cos(a) * 0.12;
      gridPos[at + 4] = 1.35;
      gridPos[at + 5] = Math.sin(a) * 0.12;
      gridAlphaArr[(beamStart + i) * 2] = scanning ? 0.2 : 0.07;
      gridAlphaArr[(beamStart + i) * 2 + 1] = scanning ? 0.06 : 0.02;
    }
    stage.update(stage.lines, "aPos", gridPos);
    stage.update(stage.lines, "aAlpha", gridAlphaArr);
    stage.setCamera({ pitch: 0.42 + Math.sin(t * 0.1) * 0.02 });
    stage.render(t);
  });
};

/* --- boot ---------------------------------------------------------------- */
const SCENES = {
  hero: heroScene,
  journey: journeyScene,
  detections: detectionScene,
  benchmarks: benchmarkScene,
  demo: demoScene,
  docs: docsScene,
  live: liveScene,
};

export const boot = () => {
  for (const canvas of document.querySelectorAll("[data-scene]")) {
    const factory = SCENES[canvas.dataset.scene];
    if (!factory) continue;
    try {
      factory(canvas);
      canvas.dataset.ready = "true";
    } catch {
      fallback(canvas);
    }
  }
};

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot, { once: true });
} else {
  boot();
}
