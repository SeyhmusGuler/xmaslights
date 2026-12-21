/* xmaslights app: talks to the Python server over one WebSocket. */
(function () {
  'use strict';

  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, text) {
    var e = document.createElement(tag), k;
    if (attrs) { for (k in attrs) { if (k === 'class') { e.className = attrs[k]; } else { e.setAttribute(k, attrs[k]); } } }
    if (text !== undefined && text !== null) { e.textContent = text; }
    return e;
  }

  var DOT = ' · ';
  var view = new TreeView($('view'));
  var ws = null;
  var project = {}, patterns = [], bySlug = {}, state = {}, layout = null, ctrl = {};
  var builtFor = null;          // slug the parameter controls were built for
  var handlers = {};            // message type -> [fn]
  var logCount = 0;
  var api = { override: null };

  function send(obj) { if (ws && ws.readyState === 1) { ws.send(JSON.stringify(obj)); } }
  function on(type, fn) { (handlers[type] = handlers[type] || []).push(fn); }
  function emit(type, msg) { (handlers[type] || []).forEach(function (fn) { fn(msg); }); }

  // ------------------------------------------------------------ connection
  function connect() {
    var proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    ws = new WebSocket(proto + location.host + '/ws');
    ws.binaryType = 'arraybuffer';
    ws.onopen = function () { setConn(true); };
    ws.onclose = function () { setConn(false); setTimeout(connect, 1000); };
    ws.onmessage = function (ev) {
      if (typeof ev.data !== 'string') {
        var u8 = new Uint8Array(ev.data);
        if (u8[0] === 1) { view.setColors(api.override || u8.subarray(1)); }
        return;
      }
      var m = JSON.parse(ev.data);
      if (m.type === 'hello') { onHello(m); }
      else if (m.type === 'patterns') { onPatterns(m); }
      else if (m.type === 'layout') { onLayout(m); }
      else if (m.type === 'state') { onState(m); }
      else if (m.type === 'status') { ctrl = m.controller || {}; renderController(); }
      else if (m.type === 'log') { addLog(m.text, m.level); }
      emit(m.type, m);
    };
  }

  function setConn(ok) {
    var c = $('conn');
    c.textContent = ok ? 'app connected' : 'app offline';
    c.className = 'chip ' + (ok ? 'ok' : 'off');
  }

  // --------------------------------------------------------------- messages
  function onHello(m) {
    project = m.project;
    $('title').textContent = project.name || 'xmaslights';
    document.title = (project.name || 'tree') + ' - xmaslights';
    renderController();
  }

  function onPatterns(m) {
    patterns = m.patterns;
    bySlug = {};
    patterns.forEach(function (p) { bySlug[p.slug] = p; });
    builtFor = null;
    renderPatterns();
    renderParams();
  }

  function onLayout(m) {
    layout = m;
    view.setLayout(new Float32Array(m.xyz));
    $('loc-slider').max = String(Math.max(m.n - 1, 0));
    $('loc-index').max = String(Math.max(m.n - 1, 0));
    var text = m.n + ' LEDs';
    if (m.kind === 'guess') {
      text += DOT + 'guessed layout (tree not mapped yet)';
    } else {
      var seen = 0, i;
      for (i = 0; i < m.status.length; i++) { if (m.status[i] === 1 || m.status[i] === 5) { seen++; } }
      text += DOT + 'mapped' + (seen < m.n ? ' (' + seen + ' measured, ' + (m.n - seen) + ' estimated)' : '');
    }
    if (m.problem) { text += DOT + m.problem; }
    $('hud-layout').textContent = text;
  }

  function onState(m) {
    state = m;
    var live = $('live');
    live.setAttribute('aria-pressed', m.live ? 'true' : 'false');
    live.textContent = m.live ? 'Sending to tree — stop' : 'Send to tree';
    setRange('bri', Math.round(m.brightness * 100));
    $('bri-out').textContent = Math.round(m.brightness * 100) + '%';
    setRange('spd', Math.round(m.speed * 100));
    $('spd-out').textContent = m.speed.toFixed(2) + '×';
    $('hud-fps').textContent = m.stats.fps + ' fps';
    var banner = $('banner');
    banner.hidden = !m.error;
    banner.textContent = m.error ? 'This pattern raised an error:\n' + m.error : '';
    var perr = $('pattern-errors'), names = Object.keys(m.pattern_errors || {});
    perr.hidden = names.length === 0;
    perr.textContent = names.map(function (n) { return n + ' could not be loaded:\n' + m.pattern_errors[n]; }).join('\n');
    renderPatterns();
    renderParams();
    renderController();
    var tool = m.tool;
    if (tool && tool.kind === 'locate') {
      if (document.activeElement !== $('loc-index')) { $('loc-index').value = tool.index; }
      setRange('loc-slider', tool.index);
    }
  }

  function setRange(id, value) {
    var r = $(id);
    if (document.activeElement !== r) { r.value = String(value); }
  }

  // --------------------------------------------------------------- patterns
  function renderPatterns() {
    var box = $('patterns'), group = null;
    box.textContent = '';
    patterns.forEach(function (p) {
      var g = p.source === 'builtin' ? 'Starter pack' : 'Yours';
      if (g !== group) { group = g; box.appendChild(el('div', { 'class': 'group' }, g)); }
      var b = el('button', { type: 'button', title: p.description || '' }, p.name);
      if (p.slug === state.pattern) { b.className = 'on'; }
      b.addEventListener('click', function () { send({ cmd: 'set_pattern', slug: p.slug }); });
      box.appendChild(b);
    });
  }

  function fmt(spec, v) {
    if (spec.kind === 'int') { return String(Math.round(v)); }
    var step = spec.step || 0.01;
    var digits = step >= 1 ? 0 : (step >= 0.1 ? 1 : (step >= 0.01 ? 2 : 3));
    return Number(v).toFixed(digits);
  }

  function describe(p) {
    var loop = '';
    if (state.loop_seconds) { loop = ' Repeats every ' + (Math.round(state.loop_seconds * 10) / 10) + ' s.'; }
    else if (!p.loops) { loop = ' Never repeats.'; }
    return (p.description || '') + loop;
  }

  function renderParams() {
    var p = bySlug[state.pattern], box = $('params');
    $('params-box').hidden = !p;
    if (!p) { builtFor = null; return; }
    if (builtFor !== p.slug) {
      builtFor = p.slug;
      $('pattern-name').textContent = p.name;
      box.textContent = '';
      p.params.forEach(function (spec) { box.appendChild(buildParam(spec)); });
      $('reset').hidden = p.params.length === 0;
    }
    $('pattern-desc').textContent = describe(p);
    p.params.forEach(function (spec) {
      var input = $('param-' + spec.name), v = (state.params || {})[spec.name];
      if (!input || v === undefined || document.activeElement === input) { return; }
      if (spec.kind === 'bool') { input.checked = !!v; }
      else { input.value = String(v); }
      var out = $('param-out-' + spec.name);
      if (out) { out.textContent = fmt(spec, v); }
    });
  }

  function buildParam(spec) {
    var wrap = el('label', { 'class': 'param', title: spec.help || '' });
    wrap.appendChild(el('span', null, spec.label));
    var input, out;
    function change(value) { send({ cmd: 'set_param', name: spec.name, value: value }); }
    if (spec.kind === 'float' || spec.kind === 'int') {
      out = el('output', { id: 'param-out-' + spec.name }, fmt(spec, spec['default']));
      wrap.appendChild(out);
      input = el('input', { type: 'range', min: spec.min, max: spec.max, step: spec.step, value: spec['default'] });
      input.addEventListener('input', function () { out.textContent = fmt(spec, Number(input.value)); change(Number(input.value)); });
    } else if (spec.kind === 'bool') {
      input = el('input', { type: 'checkbox' });
      input.addEventListener('change', function () { change(input.checked); });
    } else if (spec.kind === 'color') {
      input = el('input', { type: 'color', value: spec['default'] });
      input.addEventListener('input', function () { change(input.value); });
    } else if (spec.kind === 'choice') {
      input = el('select');
      spec.options.forEach(function (o) { input.appendChild(el('option', { value: o }, String(o))); });
      input.addEventListener('change', function () { change(input.value); });
    } else {
      input = el('input', { type: 'text', value: String(spec['default']) });
      input.addEventListener('change', function () { change(input.value); });
    }
    input.id = 'param-' + spec.name;
    wrap.appendChild(input);
    return wrap;
  }

  // ------------------------------------------------------------- controller
  function renderController() {
    var c = project.controller || {};
    var where = c.host ? c.host + (c.http_port && c.http_port !== 80 ? ':' + c.http_port : '') : 'no controller';
    var text;
    if (ctrl.reachable === true) {
      text = (ctrl.sim ? 'Simulated controller' : 'WLED ' + ctrl.version) + ' at ' + where + DOT + ctrl.leds + ' LEDs';
      if (layout && ctrl.leds !== layout.n) { text += ' (this project has ' + layout.n + ')'; }
      if (ctrl.live) { text += DOT + 'receiving ' + (ctrl.live_mode || 'realtime data'); }
    } else if (ctrl.reachable === false) {
      text = 'Controller at ' + where + ' is not answering.';
    } else {
      text = 'Checking controller at ' + where + '…';
    }
    if (state.stats && state.stats.send_failures) { text += DOT + state.stats.send_failures + ' frames failed to send'; }
    $('ctrl').textContent = text;
  }

  // -------------------------------------------------------------------- log
  function addLog(text, level) {
    var line = el('div', level === 'error' ? { 'class': 'err' } : null, text);
    var box = $('log');
    box.appendChild(line);
    while (box.childNodes.length > 200) { box.removeChild(box.firstChild); }
    box.scrollTop = box.scrollHeight;
    logCount++;
    $('log-count').textContent = '(' + logCount + ')';
    if (level === 'error') { $('log-box').open = true; }
  }

  // --------------------------------------------------------------- controls
  $('live').addEventListener('click', function () { send({ cmd: 'set', key: 'live', value: !state.live }); });
  $('bri').addEventListener('input', function () {
    $('bri-out').textContent = this.value + '%';
    send({ cmd: 'set', key: 'brightness', value: Number(this.value) / 100 });
  });
  $('spd').addEventListener('input', function () {
    $('spd-out').textContent = (Number(this.value) / 100).toFixed(2) + '×';
    send({ cmd: 'set', key: 'speed', value: Number(this.value) / 100 });
  });
  $('reset').addEventListener('click', function () { builtFor = null; send({ cmd: 'reset_params' }); });

  function locate(i) {
    if (!layout) { return; }
    i = Math.max(0, Math.min(layout.n - 1, Math.round(i)));
    $('loc-index').value = i;
    $('loc-slider').value = i;
    send({ cmd: 'locate', index: i });
  }
  $('loc-index').addEventListener('change', function () { locate(Number(this.value)); });
  $('loc-slider').addEventListener('input', function () { locate(Number(this.value)); });
  $('loc-prev').addEventListener('click', function () { locate(Number($('loc-index').value) - 1); });
  $('loc-next').addEventListener('click', function () { locate(Number($('loc-index').value) + 1); });
  $('loc-done').addEventListener('click', function () { send({ cmd: 'end_tool' }); $('tool-locate').open = false; });
  $('tool-locate').addEventListener('toggle', function () {
    if (this.open) { locate(Number($('loc-index').value)); }
    else if (state.tool) { send({ cmd: 'end_tool' }); }
  });

  view.onPick = function (i) {
    var bubble = $('picked');
    if (i < 0) { bubble.hidden = true; return; }
    var s = layout ? layout.strands : [], strand = 0, start = 0;
    while (strand < s.length - 1 && i >= start + s[strand]) { start += s[strand]; strand++; }
    bubble.textContent = 'LED ' + i + (s.length > 1 ? DOT + 'strand ' + (strand + 1) + ', position ' + (i - start) : '');
    bubble.hidden = false;
    if ($('tool-locate').open) { locate(i); }
    emit('pick', { index: i });
  };

  api = { send: send, on: on, el: el, $: $, view: view, log: addLog,
          override: null,   // set to a Uint8Array of colours to show those instead of the live frames
          get state() { return state; }, get layout() { return layout; }, get project() { return project; },
          get controller() { return ctrl; } };
  window.xl = api;
  connect();
})();
