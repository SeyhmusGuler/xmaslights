/* TreeView: draws LEDs as glowing points in 3D.  No dependencies.
 *
 * Coordinates match the Python side: z is up, the viewer stands at -y, +x is to their right.
 *   var view = new TreeView(canvas);
 *   view.setLayout(Float32Array [x0,y0,z0, x1,...]);
 *   view.setColors(Uint8Array  [r0,g0,b0, r1,...]);   // call as often as frames arrive
 */
(function (global) {
  'use strict';

  var VS = [
    'attribute vec3 aPos;',
    'attribute vec3 aCol;',
    'attribute float aSize;',
    'uniform mat4 uMVP;',
    'uniform float uScale;',
    'uniform float uDist;',
    'uniform float uRadius;',
    'varying vec3 vCol;',
    'varying float vDepth;',
    'void main() {',
    '  vec4 p = uMVP * vec4(aPos, 1.0);',
    '  gl_Position = p;',
    '  gl_PointSize = max(2.0, uScale * aSize / max(p.w, 0.05));',
    '  vCol = aCol;',
    '  vDepth = clamp(1.0 - (p.w - uDist) / max(uRadius, 0.001) * 0.32, 0.45, 1.2);',
    '}'
  ].join('\n');

  var FS = [
    'precision mediump float;',
    'varying vec3 vCol;',
    'varying float vDepth;',
    'void main() {',
    '  float d = length(gl_PointCoord - vec2(0.5)) * 2.0;',
    '  if (d > 1.0) discard;',
    '  float glow = exp(-d * d * 5.5) * (1.0 - d * d);',
    '  float core = smoothstep(0.30, 0.08, d);',
    '  float lum = max(vCol.r, max(vCol.g, vCol.b));',
    '  vec3 c = vCol * glow * 1.25 + vec3(lum) * core * 0.35 + vec3(0.085) * smoothstep(0.16, 0.06, d);',
    '  gl_FragColor = vec4(c * vDepth, 1.0);',
    '}'
  ].join('\n');

  var LVS = [
    'attribute vec3 aPos;',
    'attribute vec3 aCol;',
    'uniform mat4 uMVP;',
    'varying vec3 vCol;',
    'void main() { gl_Position = uMVP * vec4(aPos, 1.0); vCol = aCol; }'
  ].join('\n');

  var LFS = ['precision mediump float;', 'varying vec3 vCol;', 'void main() { gl_FragColor = vec4(vCol, 1.0); }'].join('\n');

  function compile(gl, type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { throw new Error(gl.getShaderInfoLog(s)); }
    return s;
  }

  function program(gl, vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { throw new Error(gl.getProgramInfoLog(p)); }
    return p;
  }

  function TreeView(canvas, opts) {
    opts = opts || {};
    this.canvas = canvas;
    this.n = 0;
    this.pos = new Float32Array(0);
    this.col = new Uint8Array(0);
    this.size = new Float32Array(0);
    this.height = 2.6;
    this.radius = 1.0;
    this.yaw = 0.0;
    this.pitch = 0.1;
    this.zoom = 1.0;
    this.autoRotate = opts.autoRotate !== false;
    this.rotateSpeed = 0.12;
    this.pointSize = opts.pointSize || 1.0;
    this.onPick = null;
    this.extraLines = null;
    this._lastTouch = 0;
    this._pointers = {};
    this._lastTime = 0;
    this._mvp = new Float32Array(16);
    this._lineCount = 0;
    this.gl = null;
    try {
      this.gl = canvas.getContext('webgl', { antialias: true, alpha: false }) ||
                canvas.getContext('experimental-webgl', { antialias: true, alpha: false });
    } catch (e) { this.gl = null; }
    if (this.gl) { try { this._initGL(); } catch (e2) { this.gl = null; } }
    if (!this.gl) { this.ctx = canvas.getContext('2d'); }
    this.mode = this.gl ? 'webgl' : '2d';
    this._bind();
    var self = this;
    this._frame = function (now) { self._draw(now); global.requestAnimationFrame(self._frame); };
    global.requestAnimationFrame(this._frame);
  }

  TreeView.prototype._initGL = function () {
    var gl = this.gl;
    this.prog = program(gl, VS, FS);
    this.lprog = program(gl, LVS, LFS);
    this.bufPos = gl.createBuffer();
    this.bufCol = gl.createBuffer();
    this.bufSize = gl.createBuffer();
    this.bufLinePos = gl.createBuffer();
    this.bufLineCol = gl.createBuffer();
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.clearColor(0.012, 0.014, 0.022, 1.0);
  };

  TreeView.prototype.setLayout = function (xyz) {
    this.pos = xyz instanceof Float32Array ? xyz : new Float32Array(xyz);
    this.n = Math.floor(this.pos.length / 3);
    if (this.col.length !== this.n * 3) { this.col = new Uint8Array(this.n * 3); }
    this.size = new Float32Array(this.n);
    var i, zmax = 0.001, rmax = 0.001, zmin = 1e9;
    for (i = 0; i < this.n; i++) {
      this.size[i] = 1.0;
      var x = this.pos[3 * i], y = this.pos[3 * i + 1], z = this.pos[3 * i + 2];
      zmax = Math.max(zmax, z); zmin = Math.min(zmin, z);
      rmax = Math.max(rmax, Math.sqrt(x * x + y * y));
    }
    this.height = zmax; this.radius = rmax; this.zmin = this.n ? zmin : 0;
    this.spotSize = this._spotSize();
    this._buildGuides();
    if (this.gl) {
      var gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPos); gl.bufferData(gl.ARRAY_BUFFER, this.pos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufSize); gl.bufferData(gl.ARRAY_BUFFER, this.size, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufCol); gl.bufferData(gl.ARRAY_BUFFER, this.col, gl.DYNAMIC_DRAW);
    }
  };

  /* Glow size in world units: smaller when LEDs sit close together, so they stay separate dots. */
  TreeView.prototype._spotSize = function () {
    var n = this.n, p = this.pos, step = Math.max(1, Math.floor(n / 150)), d = [], i, j;
    for (i = 0; i < n; i += step) {
      var best = 1e9;
      for (j = 0; j < n; j++) {
        if (j === i) { continue; }
        var dx = p[3 * i] - p[3 * j], dy = p[3 * i + 1] - p[3 * j + 1], dz = p[3 * i + 2] - p[3 * j + 2];
        var q = dx * dx + dy * dy + dz * dz;
        if (q < best) { best = q; }
      }
      if (best < 1e9) { d.push(Math.sqrt(best)); }
    }
    if (!d.length) { return 0.16; }
    d.sort(function (a, b) { return a - b; });
    return Math.max(0.07, Math.min(0.16, d[Math.floor(d.length / 2)] * 1.9));
  };

  TreeView.prototype.setColors = function (rgb) {
    if (rgb.length !== this.n * 3) { return; }
    this.col = rgb;
    if (this.gl) {
      var gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufCol);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, rgb);
    }
  };

  /* Per-LED size multipliers (Float32Array), e.g. to make a selected LED stand out. */
  TreeView.prototype.setSizes = function (sizes) {
    if (sizes.length !== this.n) { return; }
    this.size = sizes;
    if (this.gl) {
      var gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufSize);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, sizes);
    }
  };

  /* Extra line segments: {pos: Float32Array [x,y,z, x,y,z, ...], col: Float32Array same length, 0..1}. */
  TreeView.prototype.setLines = function (lines) {
    this.extraLines = lines;
    this._buildGuides();
  };

  TreeView.prototype._buildGuides = function () {
    var pos = [], col = [], i, seg = 72, R = this.radius, g = 0.11;
    for (i = 0; i < seg; i++) {
      var a = (i / seg) * Math.PI * 2, b = ((i + 1) / seg) * Math.PI * 2;
      pos.push(R * Math.cos(a), R * Math.sin(a), 0, R * Math.cos(b), R * Math.sin(b), 0);
      col.push(g, g, g * 1.2, g, g, g * 1.2);
    }
    pos.push(0, 0, 0, 0, 0, this.height); col.push(g, g * 0.9, g * 0.8, g * 0.5, g * 0.45, g * 0.4);
    pos.push(0, -R, 0, 0, -R * 1.18, 0); col.push(0.3, 0.3, 0.34, 0.3, 0.3, 0.34);   // tick marks the viewer's side
    if (this.extraLines) {
      for (i = 0; i < this.extraLines.pos.length; i++) { pos.push(this.extraLines.pos[i]); col.push(this.extraLines.col[i]); }
    }
    this._linePos = new Float32Array(pos);
    this._lineCol = new Float32Array(col);
    this._lineCount = pos.length / 3;
    if (this.gl) {
      var gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufLinePos); gl.bufferData(gl.ARRAY_BUFFER, this._linePos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufLineCol); gl.bufferData(gl.ARRAY_BUFFER, this._lineCol, gl.STATIC_DRAW);
    }
  };

  TreeView.prototype.resetView = function () { this.yaw = 0; this.pitch = 0.1; this.zoom = 1.0; };

  TreeView.prototype._camera = function () {
    var w = this.canvas.width || 1, h = this.canvas.height || 1;
    var aspect = w / h, fov = 34 * Math.PI / 180, f = 1 / Math.tan(fov / 2);
    var cz = (this.height + (this.zmin || 0)) / 2;
    var extentV = this.height / 2 + 0.25, extentH = this.radius + 0.15;
    var dist = Math.max(extentV * f, (extentH * f) / aspect) * 1.12 / this.zoom + this.radius;
    var cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    var eye = [-sy * cp * dist, -cy * cp * dist, cz + sp * dist];
    var fx = -eye[0], fy = -eye[1], fz = cz - eye[2];
    var fl = Math.sqrt(fx * fx + fy * fy + fz * fz); fx /= fl; fy /= fl; fz /= fl;
    var rx = fy, ry = -fx, rz = 0;                      // forward x world-up
    var rl = Math.sqrt(rx * rx + ry * ry) || 1; rx /= rl; ry /= rl;
    var ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;   // right x forward
    var near = Math.max(0.05, dist - 8), far = dist + 8;
    var A = (far + near) / (near - far), B = (2 * far * near) / (near - far);
    var tx = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
    var ty = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    var tz = (fx * eye[0] + fy * eye[1] + fz * eye[2]);
    var m = this._mvp, sxp = f / aspect;
    // clip = P * V * world, column-major; view space looks down -z
    m[0] = sxp * rx; m[4] = sxp * ry; m[8] = sxp * rz; m[12] = sxp * tx;
    m[1] = f * ux;   m[5] = f * uy;   m[9] = f * uz;   m[13] = f * ty;
    m[2] = -A * fx;  m[6] = -A * fy;  m[10] = -A * fz; m[14] = A * tz + B;
    m[3] = fx;       m[7] = fy;       m[11] = fz;      m[15] = -tz;
    return { dist: dist, f: f, h: h, w: w };
  };

  TreeView.prototype.project = function (i) {
    var m = this._mvp, x = this.pos[3 * i], y = this.pos[3 * i + 1], z = this.pos[3 * i + 2];
    var cw = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (cw <= 0.01) { return null; }
    var cx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / cw, cy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / cw;
    return [(cx * 0.5 + 0.5) * this.canvas.clientWidth, (1 - (cy * 0.5 + 0.5)) * this.canvas.clientHeight, cw];
  };

  /* Index of the LED nearest to a point in CSS pixels, or -1. */
  TreeView.prototype.pick = function (px, py, maxDist) {
    var best = -1, bestD = (maxDist || 14) * (maxDist || 14), i;
    for (i = 0; i < this.n; i++) {
      var p = this.project(i);
      if (!p) { continue; }
      var d = (p[0] - px) * (p[0] - px) + (p[1] - py) * (p[1] - py);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  };

  TreeView.prototype._resize = function () {
    var dpr = Math.min(global.devicePixelRatio || 1, 2);
    var w = Math.max(1, Math.round(this.canvas.clientWidth * dpr)), h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    return dpr;
  };

  TreeView.prototype._draw = function (now) {
    var dt = this._lastTime ? Math.min((now - this._lastTime) / 1000, 0.1) : 0;
    this._lastTime = now;
    if (this.autoRotate && now - this._lastTouch > 2500 && !this._dragging) { this.yaw += this.rotateSpeed * dt; }
    var dpr = this._resize();
    var cam = this._camera();
    if (this.gl) { this._drawGL(cam, dpr); } else { this._draw2D(cam); }
  };

  TreeView.prototype._drawGL = function (cam, dpr) {
    var gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    var loc;
    if (this._lineCount) {
      gl.useProgram(this.lprog);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lprog, 'uMVP'), false, this._mvp);
      loc = gl.getAttribLocation(this.lprog, 'aPos');
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufLinePos); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      loc = gl.getAttribLocation(this.lprog, 'aCol');
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufLineCol); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, this._lineCount);
    }
    if (!this.n) { return; }
    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.prog, 'uMVP'), false, this._mvp);
    // a point this many world units across, in pixels at distance 1
    gl.uniform1f(gl.getUniformLocation(this.prog, 'uScale'), (this.spotSize || 0.16) * this.pointSize * cam.f * this.canvas.height / 2);
    gl.uniform1f(gl.getUniformLocation(this.prog, 'uDist'), cam.dist);
    gl.uniform1f(gl.getUniformLocation(this.prog, 'uRadius'), this.radius);
    loc = gl.getAttribLocation(this.prog, 'aPos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPos); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    loc = gl.getAttribLocation(this.prog, 'aCol');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufCol); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    loc = gl.getAttribLocation(this.prog, 'aSize');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bufSize); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 1, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.POINTS, 0, this.n);
  };

  TreeView.prototype._draw2D = function (cam) {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height, i;
    var sx = W / this.canvas.clientWidth, sy = H / this.canvas.clientHeight;
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#030406';
    ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = 'lighter';
    for (i = 0; i < this.n; i++) {
      var p = this.project(i);
      if (!p) { continue; }
      var r = Math.max(1.5, (0.45 * (this.spotSize || 0.16) * this.pointSize * this.size[i] * cam.f * H / 2) / p[2]);
      var cr = this.col[3 * i], cg = this.col[3 * i + 1], cb = this.col[3 * i + 2];
      ctx.fillStyle = 'rgba(' + cr + ',' + cg + ',' + cb + ',0.28)';
      ctx.beginPath(); ctx.arc(p[0] * sx, p[1] * sy, r, 0, 6.2832); ctx.fill();
      ctx.fillStyle = 'rgb(' + Math.max(cr, 20) + ',' + Math.max(cg, 20) + ',' + Math.max(cb, 20) + ')';
      ctx.beginPath(); ctx.arc(p[0] * sx, p[1] * sy, Math.max(1, r * 0.3), 0, 6.2832); ctx.fill();
    }
  };

  TreeView.prototype._bind = function () {
    var self = this, c = this.canvas;
    c.style.touchAction = 'none';
    function touch() { self._lastTouch = global.performance.now(); }
    c.addEventListener('pointerdown', function (e) {
      c.setPointerCapture(e.pointerId);
      self._pointers[e.pointerId] = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY };
      self._dragging = true; touch();
    });
    c.addEventListener('pointermove', function (e) {
      var p = self._pointers[e.pointerId];
      if (!p) { return; }
      var ids = Object.keys(self._pointers);
      if (ids.length === 1) {
        self.yaw += (e.clientX - p.x) * 0.008;      // drag right: the tree turns with the pointer
        self.pitch = Math.max(-1.2, Math.min(1.45, self.pitch + (e.clientY - p.y) * 0.006));
      } else if (ids.length === 2) {
        var o = self._pointers[ids[0] === String(e.pointerId) ? ids[1] : ids[0]];
        var before = Math.hypot(p.x - o.x, p.y - o.y), after = Math.hypot(e.clientX - o.x, e.clientY - o.y);
        if (before > 0) { self.zoom = Math.max(0.4, Math.min(6, self.zoom * after / before)); }
      }
      p.x = e.clientX; p.y = e.clientY; touch();
    });
    function up(e) {
      var p = self._pointers[e.pointerId];
      delete self._pointers[e.pointerId];
      self._dragging = Object.keys(self._pointers).length > 0;
      touch();
      if (p && self.onPick && Math.hypot(e.clientX - p.x0, e.clientY - p.y0) < 4) {
        var rect = c.getBoundingClientRect();
        self.onPick(self.pick(e.clientX - rect.left, e.clientY - rect.top), e);
      }
    }
    c.addEventListener('pointerup', up);
    c.addEventListener('pointercancel', up);
    c.addEventListener('wheel', function (e) {
      e.preventDefault();
      self.zoom = Math.max(0.4, Math.min(6, self.zoom * Math.exp(-e.deltaY * 0.0012)));
      touch();
    }, { passive: false });
    c.addEventListener('dblclick', function () { self.resetView(); touch(); });
  };

  global.TreeView = TreeView;
})(window);
