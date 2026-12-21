# xmaslights

Map where every LED on a tree is, preview light patterns in 3D, run them on the
tree through a WLED controller, and leave a pattern running on the controller
with the computer switched off.

Everything here has so far been run against a **simulated controller and
simulated camera footage**, not real hardware. See
[What is and is not verified](#what-is-and-is-not-verified).

## Try it without any hardware

    uv sync
    uv run xmaslights init demo --sim --leds 250
    uv run xmaslights -C demo app --sim

Open http://127.0.0.1:8765/. The app prints a second address: the *virtual
tree*, which shows what the simulated controller is displaying. Press **Send to
tree** in the app and the virtual tree follows.

## Using the real controller

    uv run xmaslights init mytree --host 192.168.1.50   # your controller's address
    uv run xmaslights -C mytree doctor                  # read-only check of its settings
    uv run xmaslights -C mytree app

`init` reads the LED count and outputs from the controller. `doctor` changes
nothing; it reports settings that would get in the way (realtime input off,
live override on, a low brightness cap, and so on).

Two quick wiring checks once it answers:

* The **Strands** pattern shows each output in its own colour, dim at its
  first LED and bright at its last.
* **Find an LED** in the app (or `xmaslights locate 17`) lights one LED white,
  with red neighbours towards LED 0 and blue ones towards the last LED.

Add `--lan` to `app` to open it from a phone on the same network.

When the second strand is connected, edit `leds` and `strands` in
`tree.toml` (for example `leds = 500`, `strands = [250, 250]`).

## Mapping the tree

Nothing but a phone is needed: no tripod, no marker.

1. **Flash.** `xmaslights map play --on-controller` stores the flashing on the
   controller, which then keeps exact time by itself. (Plain `map play`, or
   *Map the tree → Start the flashing* in the app, streams it from the computer
   instead; that only works over a steady Wi-Fi link, and a controller that
   stalls for a few seconds drops back to its own effect.) The tree repeats a
   full flash, a dark gap, then a series of quick half-lit patterns. Each LED
   blinks its own code.
2. **Film.** With the phone's normal 1× camera in ordinary video mode (not a
   night mode, which washes the colour out of the LEDs). A lit room works; a
   dim one is a little easier:
   * fit the whole tree in the picture (portrait usually works best);
   * hold still, or rest the phone on something, until you have seen the full
     flash **twice** (10 seconds or more; a clip shorter than one cycle is no use);
   * move a few steps round the tree and repeat. Four to six spots, as far
     apart as the room allows. One long recording or several clips both work;
   * keep the zoom the same throughout. If the LEDs are big blurry blobs, tap
     one on screen and drag the brightness down.
3. **Process.** Copy the videos into the project's `captures/` folder, then
   `xmaslights map run` (or *Work out the layout* in the app). This writes
   `layout.json`.
4. **Check.** Select the **Axes check** pattern: red should grow to your right,
   green away from you, blue upward, and the white line should rise level. If
   not, use the sliders under *Map the tree → Check and adjust* and save.

An LED has to be seen from two spots to be measured. LEDs seen from one spot
get their depth from their neighbours on the wire. LEDs never seen are placed
along the wire between the mapped ones (round the back of the tree when the
wire is long enough to have gone there) and never across two strands. The
report after `map run` says how many fell into each group.

To film without the computer nearby, `xmaslights map play --on-controller`
stores the flashing on the controller itself.

To rehearse the whole procedure in simulation:

    uv run xmaslights -C demo map sim-videos     # "films" the virtual tree from 5 spots
    uv run xmaslights -C demo map run

Decoding takes roughly twice as long as the footage lasts.

## Running without the computer

    uv run xmaslights -C mytree install "Candy cane" --boot
    uv run xmaslights -C mytree install Fire --seconds 15
    uv run xmaslights -C mytree loops --cycle 300      # rotate through them, 5 minutes each
    uv run xmaslights -C mytree loops                  # list what is installed

or *Run without the computer* in the app. A pattern is rendered into a loop,
stored on the controller as a GIF, and replayed by WLED's own "Image" effect.
A pattern that repeats by itself becomes an exact loop; one that never repeats
(Fire) has its end blended into its start.

Limits: this needs WLED 16.0 or newer, and the controller has about 960 kB of
storage. Measured file sizes for 250 LEDs: a 2.8 s Candy cane loop is 19 kB, a
12 s Fire loop at 20 frames per second is 136 kB, a 24 s Aurora loop at 12.5
frames per second is 181 kB. If a loop does not fit
it is re-encoded with fewer colours, then fewer frames per second.

While this computer is streaming (**Send to tree** on), the stream covers the
loop. Switch it off, or close the app, and the controller carries on alone.

## Writing your own patterns

Put a `.py` file in the project's `patterns/` folder. The app picks up
changes within a second; no restart.

    import numpy as np
    from xmaslights import pattern, Float, Color, fx

    @pattern(
        "My wave",
        speed=Float(0.3, 0.0, 2.0),            # becomes a slider
        colour=Color("#ff3fa4"),               # becomes a colour picker
        period=lambda p: 1 / max(p["speed"], 1e-3),   # seconds until it repeats
    )
    def my_wave(tree, t, speed, colour):
        wave = 0.5 + 0.5 * np.sin(fx.TAU * (tree.h * 2 - t * speed))
        return colour * wave[:, None]          # one colour per LED, numbers 0..1

`tree` has one number per LED: `x, y, z` (z is up, the viewer stands at
−y, the widest radius is 1), `r` and `angle` (distance from the trunk,
turns around it), `h` (height from 0 to 1), `i` and `u` (wiring order).
`period` is optional; declaring it lets the pattern be installed as an exact
loop. Patterns that need memory between frames subclass `Pattern`.
`src/xmaslights/patterns/builtin.py` has 21 examples.

## Commands

| Command | What it does |
| --- | --- |
| `init [dir] --host IP` / `--sim` | create a project (`tree.toml`) |
| `app [--sim] [--lan]` | the web app |
| `sim` | a simulated controller on its own, with the virtual tree page |
| `doctor` | read-only check of the controller |
| `patterns` | list patterns and their parameters |
| `play NAME [-p k=v]` | run one pattern from the terminal |
| `locate N` | light one LED |
| `map play / run / decode / solve / status / export` | mapping steps |
| `map flat [video]` | quick map from ONE viewpoint, no depth (lights on a floor or wall) |
| `bake NAME` | render a loop to a GIF file |
| `install NAME [--boot]` | put a loop on the controller |
| `loops [--remove NAME] [--cycle S]` | manage loops on the controller |

Add `-C folder` before the command to work on a project elsewhere.

## What is and is not verified

Verified here, by `uv run pytest` (about 250 tests, two minutes):

* the client code against a fake controller that listens on real sockets and
  follows the WLED 16.0.1 source for DDP, the JSON API, presets, playlists, file
  uploads and GIF playback;
* the mapping pipeline on synthetic video written to and read back from real
  video files, with hand shake, clipped and merging LEDs, a cluttered
  background, exposure drift, a slow controller clock and a window reflection;
* the app, driven over its WebSocket and looked at in a headless browser.

Tried on the real controller (WLED 16.0.1, 500 LEDs) on 2026-12-21:

* `doctor`, live streaming, the mapping flash stored on the controller, and a
  baked loop (Heartbeat) installed and playing by itself all worked.
* Two short Pixel 9 Pro clips of the LEDs lying on a floor decoded: 360 of 500
  LEDs from a lit-room clip, 309 from a night-mode clip, with wire neighbours
  landing next to each other in the picture.
* The controller's Wi-Fi link was lossy and at times stalled for seconds. A
  live stream breaks up when that happens; stored loops are unaffected.

Still not verified:

* **3D on real footage.** Only two viewpoints of a flat heap have been solved,
  which is the wrong shape for the steps that find "up" and fill gaps: they
  assume a tree. A real tree filmed from four or more spots is untested.
* **macOS.** Developed on Linux. The dependencies have macOS wheels for
  Python 3.15, but nothing has been run there.

Known weak spots:

* The trunk position is estimated from the tree's outline and can be off by
  about a tenth of the radius. Rotating patterns then wobble slightly; the
  *Trunk left / right* and *nearer / further* sliders fix it.
* LEDs hidden behind the tree but visible in a window or mirror are decoded at
  the reflection. The wire check removes them when their neighbours are mapped
  correctly. Avoid filming towards glass if you can.
* With fewer than three viewpoints the camera's field of view cannot be
  measured well; pass `--fov` if you know it.

## How the code is laid out

    src/xmaslights/
      layout.py, config.py     LED positions; the project folder
      controller/              DDP sender, WLED JSON client
      engine.py                render loop: pattern -> brightness -> gamma -> controller
      patterns/                pattern API and the starter pack
      mapping/                 flash code, video decoding, 3D solve, orientation, gap filling
      bake/                    loop rendering, GIF writer, installing on the controller
      app/                     web app (Python server, static page)
      sim/                     fake controller and synthetic camera
