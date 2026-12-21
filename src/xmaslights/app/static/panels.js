/* Two panels built on top of app.js: "Map the tree" and "Run without the computer". */
(function () {
  'use strict';
  var xl = window.xl, el = xl.el, $ = xl.$, extra = $('extra');

  function h(tag, attrs, children) {
    var e = el(tag, attrs);
    (children || []).forEach(function (c) { e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
    return e;
  }
  function field(label, input) { return h('label', { 'class': 'field' }, [el('span', null, label), input]); }
  function check(id, label) { return h('label', { 'class': 'check' }, [el('input', { type: 'checkbox', id: id }), el('span', null, label)]); }
  function button(id, label, cls) { var a = { type: 'button', id: id }; if (cls) { a['class'] = cls; } return el('button', a, label); }
  function jobText(m) {
    if (m.state === 'running') { return 'Working: ' + m.text; }
    if (m.state === 'failed') { return 'Failed: ' + m.text; }
    return m.text;
  }

  // =============================================================== mapping
  var STATUS = [
    { name: 'guessed', rgb: [110, 110, 120] },
    { name: 'measured from two or more spots', rgb: [60, 220, 120] },
    { name: 'seen from one spot, depth estimated', rgb: [240, 205, 60] },
    { name: 'not seen: placed between neighbours', rgb: [255, 125, 40] },
    { name: 'not seen: beyond the last mapped LED', rgb: [255, 55, 55] },
    { name: 'set by hand', rgb: [80, 160, 255] }
  ];
  var SLIDERS = [
    { key: 'lean_side', label: 'Lean left / right', min: -15, max: 15, step: 0.25, unit: '°' },
    { key: 'lean_front', label: 'Lean towards / away', min: -15, max: 15, step: 0.25, unit: '°' },
    { key: 'turn', label: 'Turn about the trunk', min: -180, max: 180, step: 1, unit: '°' },
    { key: 'shift_side', label: 'Trunk left / right', min: -0.5, max: 0.5, step: 0.01, unit: '' },
    { key: 'shift_front', label: 'Trunk nearer / further', min: -0.5, max: 0.5, step: 0.01, unit: '' }
  ];
  var mapping = null;

  var mapPanel = h('details', { 'class': 'card', id: 'panel-mapping' }, [
    el('summary', null, 'Map the tree'),
    el('p', { 'class': 'muted', id: 'map-summary' }),
    el('h3', null, '1. Film it'),
    h('div', { 'class': 'actions' }, [button('map-flash', 'Start the flashing')]),
    h('ol', { 'class': 'steps muted' }, [
      el('li', null, 'Dim the room. Use the phone\'s normal 1× camera and keep the zoom the same throughout.'),
      el('li', { id: 'map-hold' }, 'Fit the whole tree in the picture and start recording. Hold still, or rest the phone on something, until you have seen the full flash twice.'),
      el('li', null, 'Move a few steps round the tree and repeat. Four to six spots, as far apart as the room allows. You may keep recording while you walk.'),
      el('li', null, 'If the LEDs look like big blurry blobs, tap one on the screen and drag the brightness down.')
    ]),
    el('h3', null, '2. Process the videos'),
    h('p', { 'class': 'muted' }, ['Copy the recordings into ', el('code', { id: 'map-dir' })]),
    el('div', { id: 'map-videos', 'class': 'muted' }),
    check('map-force', 'Decode videos again even if they were done before'),
    h('div', { 'class': 'actions' }, [button('map-run', 'Work out the layout', 'primary'), button('map-refresh', 'Look again')]),
    el('p', { 'class': 'muted', id: 'map-job' }),
    el('div', { id: 'map-report' }),
    el('h3', null, '3. Check and adjust'),
    h('div', { 'class': 'actions' }, [button('map-axes', 'Show the Axes check pattern')]),
    check('map-colours', 'Colour LEDs by how they were mapped'),
    el('div', { id: 'map-legend', 'class': 'muted' }),
    el('div', { id: 'map-sliders' }),
    h('div', { 'class': 'actions' }, [button('align-save', 'Save alignment', 'primary'), button('align-reset', 'Reset')])
  ]);
  extra.appendChild(mapPanel);
  $('map-legend').hidden = true;

  STATUS.forEach(function (s) {
    var row = h('div', { 'class': 'legend' }, [el('i'), el('span', null, s.name)]);
    row.firstChild.style.background = 'rgb(' + s.rgb.join(',') + ')';
    $('map-legend').appendChild(row);
  });

  SLIDERS.forEach(function (s) {
    var out = el('output', { id: 'adj-out-' + s.key }, '0' + s.unit);
    var input = el('input', { type: 'range', id: 'adj-' + s.key, min: s.min, max: s.max, step: s.step, value: 0 });
    input.addEventListener('input', function () {
      out.textContent = Number(input.value) + s.unit;
      var msg = { cmd: 'align' };
      msg[s.key] = Number(input.value);
      xl.send(msg);
    });
    $('map-sliders').appendChild(h('label', { 'class': 'param' }, [el('span', null, s.label), out, input]));
  });

  function applyStatusColours() {
    var lay = xl.layout;
    if (!$('map-colours').checked || !lay) { xl.override = null; $('map-legend').hidden = true; return; }
    var buf = new Uint8Array(lay.n * 3), i;
    for (i = 0; i < lay.n; i++) {
      var c = (STATUS[lay.status[i]] || STATUS[0]).rgb;
      buf[3 * i] = c[0]; buf[3 * i + 1] = c[1]; buf[3 * i + 2] = c[2];
    }
    xl.override = buf;
    xl.view.setColors(buf);
    $('map-legend').hidden = false;
  }

  function renderMapping(m) {
    mapping = m;
    $('map-dir').textContent = m.captures_dir;
    $('map-flash').textContent = m.flashing ? 'Stop the flashing' : 'Start the flashing';
    $('map-flash').className = m.flashing ? 'primary' : '';
    $('map-hold').textContent = 'Fit the whole tree in the picture and start recording. Hold still, or rest the phone on something, until you have seen the full flash twice (about ' +
      Math.ceil(2 * m.sequence.cycle_s + 1) + ' seconds).';
    var vids = $('map-videos');
    vids.textContent = '';
    if (!m.videos.length) { vids.textContent = 'No videos there yet.'; }
    m.videos.forEach(function (v) {
      vids.appendChild(el('div', null, v.name + ' (' + v.mb + ' MB)' + (v.decoded ? ' · decoded' : ' · new')));
    });
    $('map-run').disabled = m.videos.length === 0 && m.views.length < 2;
    var rep = $('map-report');
    rep.textContent = '';
    var r = m.report;
    var summary = m.layout_kind === 'mapped' ? 'This tree has a mapped layout.' : 'Not mapped yet: patterns are using a guessed spiral.';
    if (r) {
      var c = r.counts, measured = c.triangulated || 0;
      summary = 'Last mapped ' + r.created + ': ' + measured + ' of ' + r.leds + ' LEDs measured, ' + (r.leds - measured) + ' estimated.';
      var dl = el('dl', { 'class': 'kv' });
      r.views.forEach(function (v) {
        dl.appendChild(el('dt', null, v.source + (v.stretch ? ' #' + (v.stretch + 1) : '')));
        dl.appendChild(el('dd', null, v.leds_identified + ' LEDs identified' + (v.used ? ', fit ' + v.fit_px + ' px' : ' (not used: ' + (v.problem || 'unknown') + ')')));
      });
      dl.appendChild(el('dt', null, 'Camera'));
      dl.appendChild(el('dd', null, 'field of view worked out as ' + r.fov_deg + '°'));
      rep.appendChild(dl);
      r.notes.forEach(function (n) { rep.appendChild(el('p', { 'class': 'muted' }, 'Note: ' + n)); });
    } else if (m.views.length) {
      m.views.forEach(function (v) {
        rep.appendChild(el('div', { 'class': 'muted' }, v.source + ': ' + v.leds + ' LEDs identified' + (v.problem ? ' (' + v.problem + ')' : '')));
      });
    }
    $('map-summary').textContent = summary + (m.saved ? '' : ' (This is a temporary project; run "xmaslights init" to keep results.)');
  }

  function renderAdjust(adjust) {
    SLIDERS.forEach(function (s) {
      var input = $('adj-' + s.key), v = adjust[s.key] || 0;
      if (document.activeElement !== input) { input.value = String(v); }
      $('adj-out-' + s.key).textContent = v + s.unit;
    });
  }

  xl.on('mapping', renderMapping);
  xl.on('adjust', function (m) { renderAdjust(m.adjust); });
  xl.on('layout', applyStatusColours);
  xl.on('job', function (m) {
    if (m.name === 'mapping') { $('map-job').textContent = jobText(m); $('map-run').disabled = m.state === 'running'; }
    if (m.name === 'install') { $('loop-job').textContent = jobText(m); $('loop-install').disabled = m.state === 'running'; }
  });
  $('map-flash').addEventListener('click', function () { xl.send({ cmd: 'flash', on: !(mapping && mapping.flashing) }); });
  $('map-run').addEventListener('click', function () { xl.send({ cmd: 'map_run', force: $('map-force').checked }); });
  $('map-refresh').addEventListener('click', function () { xl.send({ cmd: 'mapping' }); });
  $('map-axes').addEventListener('click', function () { xl.send({ cmd: 'set_pattern', slug: 'axes-check' }); });
  $('map-colours').addEventListener('change', applyStatusColours);
  $('align-save').addEventListener('click', function () { xl.send({ cmd: 'align_save' }); });
  $('align-reset').addEventListener('click', function () { xl.send({ cmd: 'align_reset' }); });
  mapPanel.addEventListener('toggle', function () { if (mapPanel.open) { xl.send({ cmd: 'mapping' }); } });

  // ================================================================= loops
  var fps = el('select', { id: 'loop-fps' });
  [['25', '25 (smooth)'], ['20', '20'], ['12.5', '12.5 (small file)']].forEach(function (o) { fps.appendChild(el('option', { value: o[0] }, o[1])); });
  var loopPanel = h('details', { 'class': 'card', id: 'panel-loops' }, [
    el('summary', null, 'Run without the computer'),
    el('p', { 'class': 'muted' }, 'Bake the current pattern into a loop stored on the controller. It then plays by itself: this app, and this computer, can be switched off.'),
    el('p', { 'class': 'muted', id: 'loops-status' }),
    el('div', { id: 'loops-list' }),
    el('h3', null, 'Install the current pattern'),
    el('p', { 'class': 'muted', id: 'loop-hint' }),
    field('Loop length (seconds)', el('input', { type: 'number', id: 'loop-seconds', min: 1, max: 90, step: 1, placeholder: 'auto' })),
    field('Frames per second', fps),
    check('loop-boot', 'Start it whenever the controller powers up'),
    h('div', { 'class': 'actions' }, [button('loop-install', 'Bake and install', 'primary')]),
    el('p', { 'class': 'muted', id: 'loop-job' }),
    el('h3', null, 'Rotate'),
    field('Change loop every (minutes)', el('input', { type: 'number', id: 'loop-minutes', min: 0.5, max: 600, step: 0.5, value: 5 })),
    h('div', { 'class': 'actions' }, [button('loop-cycle-on', 'Rotate through all loops'), button('loop-cycle-off', 'Stop rotating')])
  ]);
  extra.appendChild(loopPanel);

  function renderLoops(m) {
    var status = $('loops-status'), list = $('loops-list');
    list.textContent = '';
    if (m.error) { status.textContent = 'Cannot read the controller: ' + m.error; }
    else if (!m.image) { status.textContent = 'This controller has no "Image" effect, so it cannot replay loops. It needs a standard WLED 16 build.'; }
    else {
      status.textContent = 'Controller storage: ' + m.used_kb + ' of ' + m.total_kb + ' kB used.' +
        (m.cycle_seconds ? ' A rotation through all loops is set up (' + (m.cycle_seconds / 60).toFixed(1).replace('.0', '') + ' min each)' +
          (m.cycle_boot ? ' and starts at power-up.' : '; press "Rotate through all loops" to run it.') : '');
    }
    $('loop-install').disabled = !!m.error || !m.image;
    m.items.forEach(function (it) {
      var play = el('button', { type: 'button' }, 'Play');
      var remove = el('button', { type: 'button' }, 'Remove');
      play.addEventListener('click', function () { xl.send({ cmd: 'loop_play', preset: it.preset }); });
      remove.addEventListener('click', function () { xl.send({ cmd: 'loop_remove', file: it.file }); });
      var name = (it.name || it.file).replace(/^xl: /, '');
      list.appendChild(h('div', { 'class': 'looprow' }, [
        el('span', null, name + ' · ' + Math.round(it.size / 1000) + ' kB' + (it.boot ? ' · starts at power-up' : '')), play, remove
      ]));
    });
    if (!m.items.length && !m.error && m.image) { list.appendChild(el('div', { 'class': 'muted' }, 'No loops installed yet.')); }
  }

  function renderHint() {
    var s = xl.state, hint = $('loop-hint');
    if (!s || !s.pattern) { hint.textContent = ''; return; }
    if (s.loop_seconds) {
      hint.textContent = 'This pattern repeats every ' + (Math.round(s.loop_seconds * 10) / 10) + ' s, so the loop is exact. Leave the length on auto for one repeat.';
    } else {
      hint.textContent = 'This pattern never repeats, so the end of the loop is blended into its start. 20 seconds if left on auto.';
    }
  }

  xl.on('loops', renderLoops);
  xl.on('state', renderHint);
  $('loop-install').addEventListener('click', function () {
    var secs = $('loop-seconds').value;
    xl.send({ cmd: 'loop_install', seconds: secs ? Number(secs) : null, fps: Number($('loop-fps').value), boot: $('loop-boot').checked });
  });
  $('loop-cycle-on').addEventListener('click', function () { xl.send({ cmd: 'loop_cycle', seconds: Number($('loop-minutes').value) * 60 }); });
  $('loop-cycle-off').addEventListener('click', function () { xl.send({ cmd: 'loop_cycle', seconds: 0 }); });
  loopPanel.addEventListener('toggle', function () { if (loopPanel.open) { xl.send({ cmd: 'loops' }); renderHint(); } });
})();
