"""Finding LED-sized bright spots in one frame."""

from __future__ import annotations

import numpy as np

__all__ = ["led_image", "detect_peaks"]


def led_image(frame: np.ndarray, color=None) -> np.ndarray:
    """One number per pixel that is high where an LED is lit.

    Without 'color' this is the brightest channel, which works for any LED colour but also for every white
    wall and lamp in a lit room.  With the (r, g, b) the LEDs are known to flash in, it is how far the
    channels the LEDs light stand above the ones they leave dark: white, grey and black things all come
    out near zero, so a lit room stops looking like a room full of LEDs.  Only the darkest unlit channel
    is compared, because cameras render a pure green LED as teal (plenty of blue, hardly any red).

    The very middle of a bright LED clips to white in every channel and would read as zero; those pixels
    take the value of the coloured rim around them.
    """
    if frame.ndim == 2:
        return frame
    if color is None:
        return frame.max(axis=2)
    rgb = np.asarray(color, np.float32).reshape(3)
    lit = rgb >= 0.5 * float(rgb.max()) if rgb.max() > 0 else np.ones(3, bool)
    if lit.all() or not lit.any():
        return frame.max(axis=2)  # white flashes: colour tells nothing
    import cv2

    bgr_lit = lit[::-1]
    f = frame.astype(np.int16)
    on = f[..., bgr_lit].max(axis=2)
    off = f[..., ~bgr_lit].min(axis=2)
    chroma = np.clip(on - off, 0, 255).astype(np.uint8)
    white = frame.min(axis=2) >= 235
    if white.any():
        rim = cv2.dilate(chroma, np.ones((7, 7), np.uint8))
        chroma = np.where(white, rim, chroma)
    return chroma


def detect_peaks(
    img: np.ndarray,
    *,
    sigma: float = 1.6,
    background_sigma: float = 12.0,
    min_amp: float = 14.0,
    noise_factor: float = 6.0,
    max_peaks: int = 1500,
    window: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (xy (K, 2) float32, amplitude (K,) float32) of point-like bright spots.

    A spot must rise at least min_amp (8-bit counts) and noise_factor times the
    measured noise above its surroundings; wide glows do not count because the
    comparison is against a local background.

    LEDs usually clip the sensor, leaving a flat-topped disc with no single
    brightest pixel.  Inside clipped areas the distance to the area's edge is
    used instead, which peaks at the middle of each disc and still separates
    two discs that touch.

    Positions are sub-pixel, in the pixel coordinates of 'img'.
    """
    import cv2

    h, w = img.shape[:2]
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    small = cv2.resize(g, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), background_sigma / 4.0), (w, h), interpolation=cv2.INTER_LINEAR)
    hp = g - bg
    sample = hp[::4, ::4]
    noise = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
    thr = max(float(min_amp), noise_factor * noise)

    top = float(g.max())
    clipped = g >= min(245.0, 0.96 * top) if top > 200.0 else np.zeros_like(g, bool)
    if clipped.mean() > 0.35:
        # more than a third of the picture is blown out: nothing can be located in it
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    depth = None
    score = hp
    ok = hp > thr
    if clipped.any():
        # Inside a clipped area brightness says nothing; rank by distance from the edge instead, and rank
        # every clipped pixel above every unclipped one so the slope around a big disc yields no spots.
        depth = cv2.GaussianBlur(cv2.distanceTransform(clipped.astype(np.uint8), cv2.DIST_L2, 5), (0, 0), 1.0)
        score = np.where(clipped, 1000.0 + depth, hp).astype(np.float32)
        ok = ok | clipped

    k = 2 * 2 + 1
    peak = (score >= cv2.dilate(score, np.ones((k, k), np.uint8))) & ok
    peak[:window, :] = peak[-window:, :] = False
    peak[:, :window] = peak[:, -window:] = False
    ys, xs = np.nonzero(peak)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    rank = score[ys, xs]
    if len(xs) > max_peaks * 3:
        keep = np.argsort(-rank)[: max_peaks * 3]
        ys, xs, rank = ys[keep], xs[keep], rank[keep]
    is_clipped = clipped[ys, xs]
    floor = float(np.median(sample + bg[::4, ::4]))  # typical brightness of the scene
    reach = depth[ys, xs] if depth is not None else np.zeros(len(xs), np.float32)
    # A clipped spot's brightness is capped, but a brighter light clips a wider disc: let size count too,
    # so that an LED outranks its own (dimmer, smaller) reflection.
    amp = np.where(is_clipped, np.maximum(g[ys, xs] - floor, hp[ys, xs]) + 12.0 * reach, hp[ys, xs])

    # centre of mass of the top of each spot (of the edge distance for clipped spots)
    off = np.arange(-window, window + 1)
    wy = ys[:, None, None] + off[None, :, None]
    wx = xs[:, None, None] + off[None, None, :]
    if depth is not None:
        height = np.where(is_clipped[:, None, None], depth[wy, wx] * 40.0, hp[wy, wx])
        tip = np.where(is_clipped, reach * 40.0, hp[ys, xs])
    else:
        height = hp[wy, wx]
        tip = hp[ys, xs]
    weight = np.clip(height - 0.4 * tip[:, None, None], 0.0, None)
    total = np.maximum(weight.sum(axis=(1, 2)), 1e-9)
    cx = xs + (weight * off[None, None, :]).sum(axis=(1, 2)) / total
    cy = ys + (weight * off[None, :, None]).sum(axis=(1, 2)) / total
    xy = np.column_stack([cx, cy]).astype(np.float32)

    # one spot per disc: a stronger spot silences weaker ones inside its own clipped radius (at least 2.5 px)
    order = np.argsort(-rank)
    xy, amp, reach = xy[order], amp[order], reach[order]
    if len(xy) > 1:
        from scipy.spatial import cKDTree

        tree = cKDTree(xy)
        drop = np.zeros(len(xy), bool)
        for a in range(len(xy)):
            if drop[a]:
                continue
            for b in tree.query_ball_point(xy[a], max(2.5, 0.9 * float(reach[a]))):
                if b > a:
                    drop[b] = True
        xy, amp = xy[~drop], amp[~drop]
    return xy[:max_peaks], amp[:max_peaks].astype(np.float32)
