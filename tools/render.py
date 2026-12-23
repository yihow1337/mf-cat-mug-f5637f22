#!/usr/bin/env python3
"""Painterly renderer for "The Cat Clearly Did Not Knock Over That Mug".

The scene: a tuxedo cat sits with theatrical calm on a sunlit oak kitchen
table.  Beside it a ceramic mug lies on its side, still pouring a dark
ribbon of coffee into a glossy puddle that spreads toward the viewer and
drips off the near edge.  A trail of coffee pawprints walks out of the
puddle and ends at the cat's planted paw, while the cat's other front paw
hovers in mid-air above the spill, held daintily, as if it had never
touched anything in its life.

Rendering approach
------------------
* Everything is laid out in normalised 0..1 coordinates on a 2048px
  supersampled canvas, then downsampled to 1024x1024 with LANCZOS.
* The canvas is a float32 numpy RGB buffer.  Shapes are rasterised with
  Pillow into 'L' masks, lightly blurred for anti-aliasing, and composited
  with ``over()``.
* Volume comes from a cheap 2.5D bevel: blur a shape mask into a height
  field, take its gradient as a pseudo-normal, then evaluate Lambert +
  specular + rim terms against it.  Fur is a few thousand tapered strokes
  aimed along that same gradient so they feather past the silhouette.
* Fully deterministic: fixed seeds, no time, locale or environment input.

Usage:  python3 tools/render.py [--out DIR]
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------

SS = 2048          # supersampled working resolution
OUT = 1024         # final edge length
SEED = 20261223    # master seed; every rng is derived from it

# scene geometry (normalised, y grows downward)
TABLE_BACK = 0.515   # where the table meets the wall
TABLE_EDGE = 0.862   # the near edge of the table top
TABLE_LIP = 0.900    # bottom of the table's visible thickness

# key palette
WALL_TOP = (0.404, 0.400, 0.439)
WALL_BOT = (0.741, 0.639, 0.537)
WOOD_FAR = (0.565, 0.376, 0.231)
WOOD_NEAR = (0.812, 0.588, 0.361)
SUN = (1.000, 0.902, 0.729)
COFFEE_DARK = (0.106, 0.055, 0.035)
COFFEE_MID = (0.231, 0.125, 0.071)
CERAMIC = (0.961, 0.941, 0.910)
FUR_DARK = (0.082, 0.082, 0.098)
FUR_WHITE = (0.945, 0.933, 0.914)

LIGHT = (-0.56, -0.70, 0.44)    # key light, from the upper-left window
RIMDIR = (-0.93, -0.28)         # direction the rim light wraps from


# --------------------------------------------------------------------------
# tiny helpers
# --------------------------------------------------------------------------

def P(v: float) -> float:
    """normalised -> pixel on the supersampled canvas"""
    return v * SS


def pt(x: float, y: float):
    return (x * SS, y * SS)


def scale(points):
    return [(x * SS, y * SS) for (x, y) in points]


def mask_img() -> Image.Image:
    return Image.new("L", (SS, SS), 0)


def to_f(img: Image.Image) -> np.ndarray:
    return np.asarray(img, dtype=np.float32) / 255.0


def blur(img: Image.Image, r: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(r)) if r > 0 else img


def _box1(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """exact box blur of radius r along one axis, via a prefix sum"""
    if r < 1:
        return a
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    s = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float32)
    zshape = list(s.shape)
    zshape[axis] = 1
    s = np.concatenate([np.zeros(zshape, dtype=np.float32), s], axis=axis)
    n = a.shape[axis]
    hi = [slice(None), slice(None)]
    lo = [slice(None), slice(None)]
    hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
    lo[axis] = slice(0, n)
    return (s[tuple(hi)] - s[tuple(lo)]) * np.float32(1.0 / (2 * r + 1))


def blur_f(a: np.ndarray, sigma: float, passes: int = 3) -> np.ndarray:
    """float32 gaussian blur approximated by successive box passes.

    Pillow's GaussianBlur refuses float images, and going through uint8
    would quantise the height fields that ``normals()`` differentiates -- a
    1/255 step amplified by k=1.7*radius speckles the shading badly.
    """
    if sigma <= 0.3:
        return a
    r = int(round((math.sqrt(1.0 + 4.0 * sigma * sigma) - 1.0) / 2.0))
    r = max(1, r)
    out = a.astype(np.float32, copy=False)
    for _ in range(passes):
        out = _box1(out, r, 1)
        out = _box1(out, r, 0)
    return out


def over(scene: np.ndarray, color, alpha: np.ndarray) -> None:
    """src-over composite, in place.  ``color`` is an RGB triple or (H,W,3)."""
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    if isinstance(color, tuple):
        col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    else:
        col = color
    scene *= (1.0 - a)
    scene += col * a


def multiply(scene: np.ndarray, color, alpha: np.ndarray) -> None:
    """multiply blend, in place -- used for shadows"""
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    scene *= (1.0 - a) + col * a


def screen(scene: np.ndarray, color, alpha: np.ndarray) -> None:
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    scene += (1.0 - scene) * col * a


def lerp3(c0, c1, t: float):
    return tuple(c0[i] + (c1[i] - c0[i]) * t for i in range(3))


def fbm(seed: int, octaves: int = 5, base: int = 4,
        persistence: float = 0.55, size: int = SS) -> np.ndarray:
    """fractal value noise, 0..1, built from upsampled random grids"""
    rng = np.random.default_rng(seed)
    total = np.zeros((size, size), dtype=np.float32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        n = base * (2 ** o)
        g = (rng.random((n + 1, n + 1)) * 255.0).astype(np.uint8)
        im = Image.fromarray(g, "L").resize((size, size), Image.Resampling.BICUBIC)
        total += amp * to_f(im)
        norm += amp
        amp *= persistence
    return total / norm


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def catmull(points, closed: bool = True, samples: int = 26):
    """Catmull-Rom spline through ``points`` -> dense polygon"""
    p = list(points)
    n = len(p)
    out = []
    span = range(n) if closed else range(n - 1)
    for i in span:
        if closed:
            p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        else:
            p0 = p[max(i - 1, 0)]
            p1 = p[i]
            p2 = p[min(i + 1, n - 1)]
            p3 = p[min(i + 2, n - 1)]
        for s in range(samples):
            t = s / samples
            t2, t3 = t * t, t * t * t
            x = 0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t
                       + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t
                       + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    if closed:
        out.append(out[0])
    return out


def taper(centerline, widths):
    """centerline + per-point half-widths -> closed polygon of a tapered limb"""
    n = len(centerline)
    left, right = [], []
    for i, (x, y) in enumerate(centerline):
        if i == 0:
            dx = centerline[1][0] - x
            dy = centerline[1][1] - y
        elif i == n - 1:
            dx = x - centerline[-2][0]
            dy = y - centerline[-2][1]
        else:
            dx = centerline[i + 1][0] - centerline[i - 1][0]
            dy = centerline[i + 1][1] - centerline[i - 1][1]
        m = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / m, dx / m
        w = widths[i]
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    return left + right[::-1]


def wobble_blob(cx, cy, r, squash, harmonics, seed, steps=320):
    """closed organic blob: radius modulated by a few sine harmonics"""
    rng = np.random.default_rng(seed)
    phases = rng.random(len(harmonics)) * math.tau
    pts = []
    for s in range(steps):
        th = s / steps * math.tau
        k = 1.0
        for (freq, amp), ph in zip(harmonics, phases):
            k += amp * math.sin(freq * th + ph)
        pts.append((cx + math.cos(th) * r * k,
                    cy + math.sin(th) * r * k * squash))
    return pts


def ellipse_mask(cx, cy, rx, ry, smooth=1.2) -> np.ndarray:
    im = mask_img()
    ImageDraw.Draw(im).ellipse(
        [P(cx - rx), P(cy - ry), P(cx + rx), P(cy + ry)], fill=255)
    return to_f(blur(im, smooth))


def poly_mask(points, smooth=1.2, normalised=True) -> np.ndarray:
    im = mask_img()
    pts = scale(points) if normalised else points
    ImageDraw.Draw(im).polygon(pts, fill=255)
    return to_f(blur(im, smooth))


def soft_ellipse(cx, cy, rx, ry, soft) -> np.ndarray:
    return ellipse_mask(cx, cy, rx, ry, smooth=soft)


# --------------------------------------------------------------------------
# form shading: blur a mask into a height field, light the pseudo-normals
# --------------------------------------------------------------------------

def normals(mask: np.ndarray, radius: float):
    h = blur_f(mask, radius)
    gy, gx = np.gradient(h)
    k = 1.7 * radius
    nx, ny = -gx * k, -gy * k
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    return nx * inv, ny * inv, nz * inv, h


def paint_form(mask: np.ndarray, base, *, radius=34.0, ambient=0.34,
               diffuse=0.70, diff_color=(1.0, 0.92, 0.78),
               spec=0.0, spec_pow=14.0, spec_color=(1.0, 0.97, 0.90),
               rim=0.0, rim_color=(1.0, 0.82, 0.55), rim_pow=2.2,
               occl=0.0, texture=None, tex_amt=0.0):
    """Return an (H,W,3) float32 colour field for a lit, rounded form."""
    nx, ny, nz, h = normals(mask, radius)
    lam = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0.0, 1.0)

    base_a = np.asarray(base, dtype=np.float32).reshape(1, 1, 3)
    dif_a = np.asarray(diff_color, dtype=np.float32).reshape(1, 1, 3)
    col = base_a * (ambient + diffuse * lam[..., None] * dif_a)

    if occl:
        col *= (1.0 - occl * (1.0 - h[..., None]))
    if spec:
        s = np.power(lam, spec_pow) * spec
        col += np.asarray(spec_color, dtype=np.float32).reshape(1, 1, 3) * s[..., None]
    if rim:
        edge = np.clip((1.0 - h) * 1.75, 0.0, 1.0)
        facing = np.clip(nx * RIMDIR[0] + ny * RIMDIR[1], 0.0, 1.0)
        r = np.power(facing, rim_pow) * edge * rim
        col += np.asarray(rim_color, dtype=np.float32).reshape(1, 1, 3) * r[..., None]
    if texture is not None and tex_amt:
        col *= (1.0 + tex_amt * (texture[..., None] - 0.5))
    return np.clip(col, 0.0, 2.2).astype(np.float32)


# --------------------------------------------------------------------------
# fur
# --------------------------------------------------------------------------

def fur_pass(mask: np.ndarray, *, count, length, width, seed,
             band=(0.22, 0.95), reach=0.44, jitter=0.34,
             grad_radius=16.0, weight=None):
    """Draw tapered hairs aimed outward along the mask gradient.

    Returns an 'L'-style float mask of the strokes (they deliberately spill
    past the silhouette so the edge reads as fur rather than vector art).
    """
    h = blur_f(mask, grad_radius)
    gy, gx = np.gradient(h)
    mag = np.sqrt(gx * gx + gy * gy) + 1e-7
    ox, oy = -gx / mag, -gy / mag          # outward unit vector

    sel = (h > band[0]) & (h < band[1])
    if weight is not None:
        sel &= (weight > 0.5)
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        return np.zeros_like(mask)
    rng = np.random.default_rng(seed)
    take = min(count, idx.size)
    pick = rng.choice(idx, size=take, replace=False)
    ys, xs = np.unravel_index(pick, mask.shape)

    lay = mask_img()
    d = ImageDraw.Draw(lay)
    jit = rng.normal(0.0, jitter, size=(take, 2))
    lens = length * (0.55 + 0.9 * rng.random(take))
    wid = np.maximum(1, (width * (0.6 + 0.8 * rng.random(take))).astype(np.int32))
    for i in range(take):
        x, y = float(xs[i]), float(ys[i])
        dx = ox[ys[i], xs[i]] + jit[i, 0]
        dy = oy[ys[i], xs[i]] + jit[i, 1]
        m = math.hypot(dx, dy) or 1.0
        dx, dy = dx / m, dy / m
        L = lens[i]
        d.line([(x - dx * L * (1.0 - reach), y - dy * L * (1.0 - reach)),
                (x + dx * L * reach, y + dy * L * reach)],
               fill=255, width=int(wid[i]))
    return to_f(blur(lay, 1.4))


# --------------------------------------------------------------------------
# background: wall, window, light
# --------------------------------------------------------------------------

def paint_background(scene, noise):
    ys = np.linspace(0.0, 1.0, SS, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, SS, dtype=np.float32)[None, :]

    t = np.clip(ys / TABLE_BACK, 0.0, 1.0)
    t = t ** 1.15
    wall = np.empty((SS, SS, 3), dtype=np.float32)
    for c in range(3):
        wall[..., c] = WALL_TOP[c] + (WALL_BOT[c] - WALL_TOP[c]) * t[..., 0][:, None]

    # the wall falls off to the right, away from the window
    falloff = np.clip((xs - 0.34) / 0.80, 0.0, 1.0) ** 1.25
    wall *= (1.0 - 0.21 * falloff)[..., None]
    # bounced warm light pooling near the table
    glow = np.clip(1.0 - np.abs(ys - TABLE_BACK) / 0.30, 0.0, 1.0) ** 2
    wall += np.asarray((0.19, 0.13, 0.07), np.float32) * glow[..., None]
    wall *= (0.90 + 0.20 * noise[..., None])
    scene[...] = wall


def paint_window(scene, noise):
    wx0, wx1 = 0.035, 0.515
    wy0, wy1 = 0.055, 0.498

    # outer casing
    case = poly_mask([(wx0 - 0.028, wy0 - 0.026), (wx1 + 0.028, wy0 - 0.026),
                      (wx1 + 0.028, wy1 + 0.030), (wx0 - 0.028, wy1 + 0.030)])
    case_col = paint_form(case, (0.72, 0.68, 0.63), radius=14.0,
                          ambient=0.52, diffuse=0.55, spec=0.10, rim=0.0)
    over(scene, case_col, case * 0.98)

    # glazing: a hot sky with soft foliage behind it
    pane = poly_mask([(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)], smooth=1.0)
    ys = np.linspace(0.0, 1.0, SS, dtype=np.float32)[:, None]
    sky = np.empty((SS, SS, 3), dtype=np.float32)
    tt = np.clip((ys - wy0) / (wy1 - wy0), 0.0, 1.0)
    top = (1.000, 0.973, 0.878)
    bot = (1.000, 0.886, 0.620)
    for c in range(3):
        sky[..., c] = top[c] + (bot[c] - top[c]) * tt
    over(scene, sky, pane)

    # blurred garden shapes
    leaf = mask_img()
    dl = ImageDraw.Draw(leaf)
    rng = np.random.default_rng(SEED + 11)
    for _ in range(26):
        cx = wx0 + rng.random() * (wx1 - wx0)
        cy = wy0 + 0.30 + rng.random() * (wy1 - wy0 - 0.30)
        r = 0.018 + rng.random() * 0.055
        dl.ellipse([P(cx - r), P(cy - r * 0.8), P(cx + r), P(cy + r * 0.8)], fill=255)
    leaves = to_f(blur(leaf, 26.0)) * pane
    over(scene, (0.631, 0.690, 0.455), leaves * 0.26)

    hedge = poly_mask([(wx0, wy1 - 0.075), (wx1, wy1 - 0.105),
                       (wx1, wy1), (wx0, wy1)], smooth=18.0)
    over(scene, (0.506, 0.541, 0.361), hedge * pane * 0.30)

    # muntins
    bars = mask_img()
    db = ImageDraw.Draw(bars)
    midx, midy = (wx0 + wx1) / 2.0, wy0 + (wy1 - wy0) * 0.44
    bw = 0.0085
    db.rectangle([P(midx - bw), P(wy0), P(midx + bw), P(wy1)], fill=255)
    db.rectangle([P(wx0), P(midy - bw), P(wx1), P(midy + bw)], fill=255)
    bars_f = to_f(blur(bars, 1.4)) * pane
    bar_col = paint_form(bars_f, (0.78, 0.74, 0.68), radius=8.0,
                         ambient=0.58, diffuse=0.50, spec=0.14)
    over(scene, bar_col, bars_f)

    # bloom: the window spills light into the room
    pane_u8 = Image.fromarray((np.clip(pane, 0, 1) * 255).astype(np.uint8), "L")
    screen(scene, SUN, to_f(blur(pane_u8, 110.0)) * 0.52)
    screen(scene, (1.0, 0.96, 0.86), to_f(blur(pane_u8, 24.0)) * 0.34)

    # sill
    sill = poly_mask([(wx0 - 0.055, wy1 + 0.028), (wx1 + 0.055, wy1 + 0.028),
                      (wx1 + 0.040, wy1 + 0.060), (wx0 - 0.040, wy1 + 0.060)])
    sill_col = paint_form(sill, (0.76, 0.71, 0.64), radius=10.0,
                          ambient=0.55, diffuse=0.55, spec=0.18)
    over(scene, sill_col, sill)


def paint_shafts(scene):
    """hazy god rays spilling down-right out of the glass"""
    shaft = mask_img()
    dsh = ImageDraw.Draw(shaft)
    for (sx0, sx1, sw) in ((0.10, 0.30, 0.055), (0.26, 0.52, 0.075),
                           (0.40, 0.70, 0.050)):
        dsh.polygon(scale([(sx0, 0.055), (sx0 + sw, 0.055),
                           (sx1 + sw * 2.4, TABLE_EDGE), (sx1, TABLE_EDGE)]),
                    fill=255)
    screen(scene, (1.0, 0.94, 0.80), to_f(blur(shaft, 58.0)) * 0.16)


def paint_table(scene, noise, grain):
    ys = np.linspace(0.0, 1.0, SS, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, SS, dtype=np.float32)[None, :]

    top = poly_mask([(-0.05, TABLE_BACK), (1.05, TABLE_BACK),
                     (1.05, TABLE_EDGE), (-0.05, TABLE_EDGE)], smooth=1.0)
    depth = np.clip((ys - TABLE_BACK) / (TABLE_EDGE - TABLE_BACK), 0.0, 1.0)
    wood = np.empty((SS, SS, 3), dtype=np.float32)
    for c in range(3):
        wood[..., c] = WOOD_FAR[c] + (WOOD_NEAR[c] - WOOD_FAR[c]) * (depth ** 0.8)

    # plank seams converge slightly with depth
    plank = np.zeros((SS, SS), dtype=np.float32)
    for i in range(7):
        base_x = -0.10 + i * 0.185
        sx = base_x + (0.5 - base_x) * (1.0 - depth) * 0.22
        plank += np.exp(-((xs - sx) ** 2) / (2 * 0.0022 ** 2))
    wood *= (1.0 - 0.30 * np.clip(plank, 0, 1)[..., None])

    # grain: stretched noise
    wood *= (0.86 + 0.28 * grain[..., None])
    wood *= (0.94 + 0.12 * noise[..., None])
    over(scene, wood, top)

    # sunbeam raking across the surface from the window
    beam = mask_img()
    ImageDraw.Draw(beam).polygon(
        scale([(0.01, TABLE_BACK), (0.56, TABLE_BACK),
               (0.86, TABLE_EDGE), (0.17, TABLE_EDGE)]), fill=255)
    beam_f = to_f(blur(beam, 46.0)) * top
    screen(scene, SUN, beam_f * 0.58)

    # the window's muntin shadow crossing the beam
    bshadow = mask_img()
    dbs = ImageDraw.Draw(bshadow)
    dbs.polygon(scale([(0.275, TABLE_BACK), (0.305, TABLE_BACK),
                       (0.545, TABLE_EDGE), (0.495, TABLE_EDGE)]), fill=255)
    bsf = to_f(blur(bshadow, 16.0)) * beam_f
    multiply(scene, (0.74, 0.66, 0.58), bsf * 0.55)

    # table edge (thickness) and the floor below
    edge = poly_mask([(-0.05, TABLE_EDGE), (1.05, TABLE_EDGE),
                      (1.05, TABLE_LIP), (-0.05, TABLE_LIP)], smooth=1.0)
    eys = np.clip((ys - TABLE_EDGE) / (TABLE_LIP - TABLE_EDGE), 0.0, 1.0)
    ecol = np.empty((SS, SS, 3), dtype=np.float32)
    e0, e1 = (0.541, 0.361, 0.212), (0.278, 0.173, 0.098)
    for c in range(3):
        ecol[..., c] = e0[c] + (e1[c] - e0[c]) * (eys ** 0.7)
    ecol *= (0.90 + 0.20 * grain[..., None])
    over(scene, ecol, edge)
    # bright chamfer catching the light
    cham = poly_mask([(-0.05, TABLE_EDGE - 0.004), (1.05, TABLE_EDGE - 0.004),
                      (1.05, TABLE_EDGE + 0.006), (-0.05, TABLE_EDGE + 0.006)],
                     smooth=2.4)
    screen(scene, SUN, cham * 0.45)

    floor = poly_mask([(-0.05, TABLE_LIP), (1.05, TABLE_LIP),
                      (1.05, 1.05), (-0.05, 1.05)], smooth=1.0)
    fys = np.clip((ys - TABLE_LIP) / 0.12, 0.0, 1.0)
    fcol = np.empty((SS, SS, 3), dtype=np.float32)
    f0, f1 = (0.153, 0.106, 0.075), (0.235, 0.161, 0.106)
    for c in range(3):
        fcol[..., c] = f0[c] + (f1[c] - f0[c]) * fys
    fcol *= (0.88 + 0.24 * noise[..., None])
    over(scene, fcol, floor)


# --------------------------------------------------------------------------
# shadows cast onto the table
# --------------------------------------------------------------------------

def cast_shadow(scene, cx, cy, rx, ry, soft, strength, color=(0.42, 0.30, 0.24)):
    m = soft_ellipse(cx, cy, rx, ry, soft)
    multiply(scene, color, np.clip(m, 0, 1) * strength)


# --------------------------------------------------------------------------
# the mug, rendered in its own layer and rotated into place
# --------------------------------------------------------------------------

def build_mug(angle_deg: float, size: int = 900):
    """Mug lying on its side, opening to the right, handle up.

    Returns (rgba_float (size,size,4)) already rotated by ``angle_deg``.
    """
    lay = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(lay)
    cy = size * 0.50
    x0, x1 = size * 0.17, size * 0.72    # base end .. rim end
    r = size * 0.155

    # handle first (behind the body)
    hand = Image.new("L", (size, size), 0)
    dh = ImageDraw.Draw(hand)
    hcx, hcy = size * 0.39, cy - r * 0.78
    hr = size * 0.150
    dh.ellipse([hcx - hr, hcy - hr * 1.02, hcx + hr, hcy + hr * 1.02],
               outline=255, width=int(size * 0.052))
    dh.rectangle([hcx - hr * 1.3, hcy + hr * 0.42,
                  hcx + hr * 1.3, hcy + hr * 1.6], fill=0)
    hand_f = to_f(blur(hand, 1.6))

    # body: capsule between the two ends
    d.rectangle([x0, cy - r, x1, cy + r], fill=255)
    d.ellipse([x0 - size * 0.055, cy - r, x0 + size * 0.055, cy + r], fill=255)
    d.ellipse([x1 - size * 0.062, cy - r, x1 + size * 0.062, cy + r], fill=255)
    body_f = to_f(blur(lay, 1.6))

    full = np.clip(body_f + hand_f, 0.0, 1.0)

    # shade: handle + body as one ceramic form
    col = paint_form(full, CERAMIC, radius=26.0, ambient=0.46, diffuse=0.62,
                     diff_color=(1.0, 0.95, 0.86), spec=0.30, spec_pow=10.0,
                     rim=0.30, rim_color=(1.0, 0.86, 0.62), occl=0.22)

    # cool shadow under the belly of the cylinder
    belly = np.zeros((size, size), dtype=np.float32)
    yy = np.linspace(0, size, size, dtype=np.float32)[:, None]
    belly += np.clip((yy - (cy + r * 0.05)) / (r * 1.0), 0.0, 1.0)
    col *= (1.0 - 0.34 * (belly * body_f)[..., None] *
            np.asarray((0.55, 0.72, 1.0), np.float32).reshape(1, 1, 3))

    # two glazed bands near the rim
    band = Image.new("L", (size, size), 0)
    dbd = ImageDraw.Draw(band)
    for bx, bw in ((size * 0.575, size * 0.030), (size * 0.635, size * 0.018)):
        dbd.ellipse([bx - size * 0.060, cy - r, bx + size * 0.060, cy + r],
                    outline=255, width=int(bw))
    band_f = to_f(blur(band, 1.8)) * body_f
    bandcol = np.asarray((0.286, 0.400, 0.510), np.float32).reshape(1, 1, 3)
    shade = np.clip(0.55 + 0.75 * (1.0 - belly), 0.4, 1.35)[..., None]
    col = col * (1.0 - band_f[..., None]) + bandcol * shade * band_f[..., None]

    # rim: outer lip, dark interior, coffee film
    rim = Image.new("L", (size, size), 0)
    dr_ = ImageDraw.Draw(rim)
    dr_.ellipse([x1 - size * 0.062, cy - r, x1 + size * 0.062, cy + r], fill=255)
    rim_f = to_f(blur(rim, 1.4))
    inner = Image.new("L", (size, size), 0)
    di = ImageDraw.Draw(inner)
    ir = r * 0.80
    di.ellipse([x1 - size * 0.048, cy - ir, x1 + size * 0.048, cy + ir], fill=255)
    inner_f = to_f(blur(inner, 1.6))

    lipcol = paint_form(rim_f, (1.0, 0.98, 0.95), radius=6.0, ambient=0.62,
                        diffuse=0.55, spec=0.35, spec_pow=8.0)
    col = col * (1.0 - rim_f[..., None]) + lipcol * rim_f[..., None]

    incol = paint_form(inner_f, (0.33, 0.25, 0.22), radius=18.0, ambient=0.40,
                       diffuse=0.45, occl=0.45)
    col = col * (1.0 - inner_f[..., None]) + incol * inner_f[..., None]

    # the dregs still clinging inside, pooled at the low side
    dreg = Image.new("L", (size, size), 0)
    dd = ImageDraw.Draw(dreg)
    dd.ellipse([x1 - size * 0.050, cy - ir * 0.25, x1 + size * 0.050, cy + ir * 1.05],
               fill=255)
    dreg_f = to_f(blur(dreg, 3.0)) * inner_f
    col = col * (1.0 - 0.92 * dreg_f[..., None]) + \
        np.asarray(COFFEE_DARK, np.float32).reshape(1, 1, 3) * 1.25 * 0.92 * dreg_f[..., None]

    # specular streak along the top of the cylinder
    spec = Image.new("L", (size, size), 0)
    ds = ImageDraw.Draw(spec)
    ds.line([(x0 + size * 0.02, cy - r * 0.60), (x1 - size * 0.02, cy - r * 0.66)],
            fill=255, width=int(size * 0.030))
    spec_f = to_f(blur(spec, 10.0)) * body_f
    col += np.asarray((1.0, 0.97, 0.88), np.float32).reshape(1, 1, 3) * spec_f[..., None] * 0.55

    alpha = np.clip(full + rim_f, 0.0, 1.0)
    rgba = np.concatenate([np.clip(col, 0, 1.6), alpha[..., None]], axis=2)
    img = Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    img = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC,
                     center=(size / 2, size / 2))
    return np.asarray(img, dtype=np.float32) / 255.0


MUG_SIZE = 760
MUG_CX, MUG_CY = 0.282, 0.678


def place_mug(scene):
    size = MUG_SIZE
    rgba = build_mug(-14.0, size)
    cx, cy = int(P(MUG_CX)), int(P(MUG_CY))
    x0, y0 = cx - size // 2, cy - size // 2
    sub = scene[y0:y0 + size, x0:x0 + size]
    a = rgba[..., 3:4]
    sub *= (1.0 - a)
    sub += rgba[..., :3] * a


# --------------------------------------------------------------------------
# the spill
# --------------------------------------------------------------------------

def paint_spill(scene, noise):
    # ---- main puddle -----------------------------------------------------
    pts = wobble_blob(0.448, 0.776, 0.160, 0.46,
                      [(3, 0.17), (5, 0.10), (7, 0.055), (11, 0.03)], SEED + 3)
    # a tongue reaching the near edge, and a lobe toward the cat
    tongue = catmull([(0.402, 0.772), (0.452, 0.808), (0.468, 0.848),
                      (0.524, 0.864), (0.566, 0.834), (0.542, 0.794)],
                     closed=True, samples=20)
    lobe = catmull([(0.528, 0.752), (0.608, 0.762), (0.650, 0.790),
                    (0.606, 0.814), (0.528, 0.804)], closed=True, samples=20)

    pm = mask_img()
    dp = ImageDraw.Draw(pm)
    dp.polygon(scale(pts), fill=255)
    dp.polygon(scale(tongue), fill=255)
    dp.polygon(scale(lobe), fill=255)
    puddle = to_f(blur(pm, 2.6))
    table_clip = poly_mask([(-0.05, TABLE_BACK), (1.05, TABLE_BACK),
                            (1.05, TABLE_EDGE), (-0.05, TABLE_EDGE)], smooth=1.0)
    puddle = puddle * table_clip

    # darken the wood right under the spill (soaked wood + contact shadow)
    halo = to_f(blur(pm, 22.0)) * table_clip
    multiply(scene, (0.45, 0.33, 0.26), np.clip(halo - puddle, 0, 1) * 0.75)

    ys = np.linspace(0.0, 1.0, SS, dtype=np.float32)[:, None]
    depth = np.clip((ys - 0.70) / 0.17, 0.0, 1.0)
    cof = np.empty((SS, SS, 3), dtype=np.float32)
    for c in range(3):
        cof[..., c] = COFFEE_DARK[c] + (COFFEE_MID[c] - COFFEE_DARK[c]) * depth
    cof *= (0.92 + 0.16 * noise[..., None])
    over(scene, cof, puddle)

    # thin edge where the film is shallow -> warmer, lighter
    shallow = np.clip(to_f(blur(pm, 7.0)) - to_f(blur(pm, 2.0)), 0, 1) * table_clip
    over(scene, (0.365, 0.208, 0.114), shallow * 0.55)

    # ---- reflections -----------------------------------------------------
    refl = mask_img()
    dr_ = ImageDraw.Draw(refl)
    # mirrored window: a bright warm quad with a muntin gap
    dr_.polygon(scale([(0.335, 0.705), (0.455, 0.700), (0.480, 0.812),
                       (0.330, 0.820)]), fill=255)
    dr_.polygon(scale([(0.545, 0.760), (0.610, 0.768), (0.600, 0.792),
                       (0.540, 0.784)]), fill=150)
    refl_f = to_f(blur(refl, 11.0)) * puddle
    gap = mask_img()
    ImageDraw.Draw(gap).polygon(scale([(0.392, 0.700), (0.410, 0.700),
                                       (0.420, 0.822), (0.398, 0.822)]), fill=255)
    refl_f *= (1.0 - to_f(blur(gap, 7.0)) * 0.85)
    screen(scene, (1.0, 0.94, 0.80), refl_f * 0.82)

    # a sliver of the cat reflected at the far side of the puddle
    catref = mask_img()
    ImageDraw.Draw(catref).polygon(
        scale([(0.560, 0.735), (0.640, 0.745), (0.628, 0.790), (0.556, 0.776)]),
        fill=255)
    multiply(scene, (0.35, 0.30, 0.32), to_f(blur(catref, 14.0)) * puddle * 0.55)

    # specular rim around the meniscus
    menis = np.clip(to_f(blur(pm, 3.2)) - to_f(blur(pm, 1.0)), 0, 1) * table_clip
    screen(scene, (1.0, 0.95, 0.84), menis * 0.80)

    # a broad glossy sheen streak across the front of the puddle -- sells
    # the wet, liquid surface at a glance
    glint = mask_img()
    dgl = ImageDraw.Draw(glint)
    dgl.ellipse([P(0.350), P(0.792), P(0.476), P(0.812)], fill=255)
    dgl.ellipse([P(0.432), P(0.772), P(0.500), P(0.786)], fill=180)
    screen(scene, (1.0, 0.98, 0.92), to_f(blur(glint, 7.0)) * puddle * 0.75)

    # concentric ripples where the stream is still landing
    rip = mask_img()
    drp = ImageDraw.Draw(rip)
    for i, rr in enumerate((0.030, 0.050, 0.072)):
        drp.ellipse([P(0.396 - rr), P(0.754 - rr * 0.42),
                     P(0.396 + rr), P(0.754 + rr * 0.42)],
                    outline=255, width=int(P(0.0035 - i * 0.0008)))
    screen(scene, (1.0, 0.92, 0.76), to_f(blur(rip, 4.0)) * puddle * 0.45)

    # ---- pour stream from the mug ---------------------------------------
    stream_c = [(0.356, 0.698), (0.378, 0.716), (0.390, 0.734), (0.396, 0.752)]
    sw = [P(0.0145), P(0.0150), P(0.0160), P(0.0215)]
    smask = poly_mask(
        [(x / SS, y / SS) for (x, y) in taper(scale(stream_c), sw)], smooth=2.0)
    scol = paint_form(smask, (0.165, 0.086, 0.051), radius=12.0, ambient=0.55,
                      diffuse=0.70, spec=0.45, spec_pow=6.0,
                      spec_color=(1.0, 0.88, 0.70))
    over(scene, scol, smask)

    # ---- airborne droplets ----------------------------------------------
    rng = np.random.default_rng(SEED + 7)
    drops = mask_img()
    dd = ImageDraw.Draw(drops)
    spots = [(0.352, 0.648, 0.0075), (0.332, 0.620, 0.0052), (0.300, 0.612, 0.0040),
             (0.398, 0.666, 0.0060), (0.430, 0.700, 0.0046), (0.262, 0.636, 0.0036),
             (0.628, 0.742, 0.0042), (0.660, 0.760, 0.0034), (0.205, 0.690, 0.0040),
             (0.520, 0.722, 0.0038), (0.580, 0.726, 0.0030)]
    for (sx, sy, sr) in spots:
        dd.ellipse([P(sx - sr), P(sy - sr * 1.15), P(sx + sr), P(sy + sr * 1.15)],
                   fill=255)
    dm = to_f(blur(drops, 1.8))
    dcol = paint_form(dm, (0.200, 0.106, 0.063), radius=7.0, ambient=0.55,
                      diffuse=0.75, spec=0.65, spec_pow=5.0,
                      spec_color=(1.0, 0.92, 0.76))
    over(scene, dcol, dm)

    # small splats sitting on the wood
    splat = mask_img()
    dsp = ImageDraw.Draw(splat)
    for _ in range(16):
        sx = 0.20 + rng.random() * 0.46
        sy = 0.70 + rng.random() * 0.14
        sr = (0.0022 + rng.random() * 0.0055)
        dsp.ellipse([P(sx - sr), P(sy - sr * 0.5), P(sx + sr), P(sy + sr * 0.5)],
                    fill=255)
    sp = to_f(blur(splat, 2.0)) * table_clip * (1.0 - puddle)
    over(scene, (0.216, 0.118, 0.071), sp * 0.85)

    # ---- drip over the near edge ----------------------------------------
    drip = mask_img()
    ddp = ImageDraw.Draw(drip)
    ddp.polygon(scale([(0.470, 0.855), (0.552, 0.855), (0.546, 0.893),
                       (0.512, 0.906), (0.482, 0.890)]), fill=255)
    ddp.ellipse([P(0.498), P(0.896), P(0.528), P(0.926)], fill=255)
    ddp.ellipse([P(0.468), P(0.882), P(0.486), P(0.902)], fill=255)
    ddp.ellipse([P(0.506), P(0.948), P(0.526), P(0.974)], fill=255)
    dripm = to_f(blur(drip, 2.2))
    dripcol = paint_form(dripm, (0.173, 0.090, 0.055), radius=13.0, ambient=0.50,
                         diffuse=0.70, spec=0.55, spec_pow=6.0,
                         spec_color=(1.0, 0.88, 0.70), rim=0.22)
    over(scene, dripcol, dripm)

    # a faint pool forming on the floor
    cast_shadow(scene, 0.512, 0.986, 0.055, 0.016, 10.0, 0.60, (0.30, 0.20, 0.15))


def paint_pawprints(scene):
    """coffee pawprints walking out of the puddle toward the cat"""
    table_clip = poly_mask([(-0.05, TABLE_BACK), (1.05, TABLE_BACK),
                            (1.05, TABLE_EDGE), (-0.05, TABLE_EDGE)], smooth=1.0)
    # a short trail stepping out of the puddle toward the cat's near paw,
    # the stain fading as the coffee wears off with each step
    prints = [(0.586, 0.796, 1.00, -7.0), (0.612, 0.806, 0.72, 5.0),
              (0.636, 0.812, 0.48, -4.0)]
    acc = np.zeros((SS, SS), dtype=np.float32)
    for (cx, cy, strength, rot) in prints:
        im = mask_img()
        d = ImageDraw.Draw(im)
        s = 0.0210
        rad = math.radians(rot)
        ca, sa = math.cos(rad), math.sin(rad)

        def put(ox, oy, rx, ry):
            x = cx + (ox * ca - oy * sa) * s
            y = cy + (ox * sa + oy * ca) * s * 0.52
            d.ellipse([P(x - rx * s), P(y - ry * s * 0.52),
                       P(x + rx * s), P(y + ry * s * 0.52)], fill=255)

        put(0.0, 0.42, 0.62, 0.46)                 # main pad
        for ox, oy, rr in ((-0.74, -0.34, 0.26), (-0.27, -0.58, 0.27),
                           (0.27, -0.58, 0.27), (0.74, -0.34, 0.26)):
            put(ox, oy, rr, rr * 0.92)
        acc = np.maximum(acc, to_f(blur(im, 2.2)) * strength)
    acc *= table_clip
    # soaked-in halo first, then the darker stain on top
    multiply(scene, (0.52, 0.36, 0.26), np.clip(to_f(blur(
        Image.fromarray((np.clip(acc, 0, 1) * 255).astype(np.uint8), "L"), 7.0))
        - acc, 0, 1) * 0.6)
    over(scene, (0.173, 0.086, 0.047), acc * 0.92)
    # a damp sheen on the freshest prints
    screen(scene, (1.0, 0.90, 0.72), np.clip(acc - 0.55, 0, 1) * 0.30)


# --------------------------------------------------------------------------
# the cat
# --------------------------------------------------------------------------

CAT = {
    "body": [(0.715, 0.452), (0.800, 0.487), (0.856, 0.606), (0.874, 0.730),
             (0.862, 0.800), (0.715, 0.820), (0.572, 0.800), (0.558, 0.700),
             (0.592, 0.560), (0.640, 0.478)],
    "head": [(0.715, 0.286), (0.792, 0.300), (0.824, 0.360), (0.818, 0.422),
             (0.776, 0.462), (0.715, 0.478), (0.654, 0.462), (0.612, 0.422),
             (0.606, 0.360), (0.638, 0.300)],
    "ear_l": [(0.628, 0.316), (0.688, 0.288), (0.648, 0.236), (0.606, 0.206)],
    "ear_r": [(0.802, 0.316), (0.742, 0.288), (0.782, 0.236), (0.824, 0.206)],
    "tail": [(0.846, 0.780), (0.906, 0.768), (0.948, 0.794), (0.922, 0.828),
             (0.858, 0.830)],
}


def paint_cat(scene, noise):
    # ---------------- cast shadow on the table ---------------------------
    cast_shadow(scene, 0.760, 0.818, 0.205, 0.050, 30.0, 0.62)
    cast_shadow(scene, 0.740, 0.814, 0.140, 0.028, 11.0, 0.55)
    # tight contact shadows ground each planted forepaw
    cast_shadow(scene, 0.660, 0.823, 0.050, 0.014, 6.0, 0.52)
    cast_shadow(scene, 0.763, 0.823, 0.050, 0.014, 6.0, 0.52)

    # ---------------- tail (behind the body) -----------------------------
    tail_c = catmull(scale(CAT["tail"]), closed=False, samples=22)
    tw = [P(0.040 * (1.0 - 0.60 * (i / (len(tail_c) - 1)))) for i in range(len(tail_c))]
    tailm = poly_mask([(x / SS, y / SS) for (x, y) in taper(tail_c, tw)], smooth=2.2)
    tailcol = paint_form(tailm, FUR_DARK, radius=30.0, ambient=0.52, diffuse=0.95,
                         diff_color=(1.0, 0.86, 0.66), rim=0.52, occl=0.25,
                         texture=noise, tex_amt=0.10)
    over(scene, tailcol, tailm)
    # white tail tip
    tipm = ellipse_mask(0.868, 0.828, 0.030, 0.017, 2.4) * tailm
    tipcol = paint_form(tipm, FUR_WHITE, radius=14.0, ambient=0.56, diffuse=0.60,
                        occl=0.30)
    over(scene, tipcol, tipm)
    f = fur_pass(tailm, count=900, length=12.0, width=3, seed=SEED + 31)
    over(scene, (0.145, 0.137, 0.149), f * 0.36)

    # ---------------- body ------------------------------------------------
    bodym = poly_mask([(x / SS, y / SS) for (x, y) in
                       catmull(scale(CAT["body"]), samples=26)], smooth=2.2)
    bodycol = paint_form(bodym, FUR_DARK, radius=78.0, ambient=0.46, diffuse=1.05,
                         diff_color=(1.0, 0.84, 0.63), spec=0.08, spec_pow=18.0,
                         rim=0.78, rim_color=(1.0, 0.80, 0.52), rim_pow=2.0,
                         occl=0.18, texture=noise, tex_amt=0.12)
    over(scene, bodycol, bodym)

    # chest bib
    bib_pts = catmull(scale([(0.715, 0.452), (0.772, 0.540), (0.782, 0.660),
                             (0.760, 0.780), (0.715, 0.806), (0.668, 0.780),
                             (0.648, 0.660), (0.658, 0.540)]), samples=24)
    bibm = poly_mask([(x / SS, y / SS) for (x, y) in bib_pts], smooth=3.0) * bodym
    bibcol = paint_form(bibm, FUR_WHITE, radius=46.0, ambient=0.50, diffuse=0.70,
                        diff_color=(1.0, 0.94, 0.84), rim=0.25, occl=0.34,
                        texture=noise, tex_amt=0.10)
    over(scene, bibcol, bibm)

    # ---------------- planted front leg ----------------------------------
    legm = poly_mask([(0.736, 0.636), (0.784, 0.636), (0.792, 0.790),
                      (0.796, 0.812), (0.730, 0.814), (0.728, 0.788)], smooth=2.4)
    pawm = ellipse_mask(0.762, 0.804, 0.042, 0.022, 2.4)
    plant = np.clip(legm + pawm, 0, 1)
    plantcol = paint_form(plant, FUR_WHITE, radius=26.0, ambient=0.50,
                          diffuse=0.72, diff_color=(1.0, 0.94, 0.84),
                          spec=0.05, rim=0.30, occl=0.30,
                          texture=noise, tex_amt=0.10)
    over(scene, plantcol, plant)
    # toe separations
    toes = mask_img()
    dt = ImageDraw.Draw(toes)
    for tx in (0.748, 0.762, 0.776):
        dt.line([pt(tx, 0.792), pt(tx, 0.806)], fill=255, width=int(P(0.0028)))
    multiply(scene, (0.72, 0.66, 0.62), to_f(blur(toes, 3.0)) * pawm * 0.8)

    # ---------------- second (left) front leg, planted neatly -----------
    # both forepaws set down together -> a prim, composed "I have simply
    # been sitting here" pose, nowhere near the mug
    leg2m = poly_mask([(0.636, 0.648), (0.684, 0.648), (0.690, 0.792),
                       (0.692, 0.812), (0.628, 0.814), (0.626, 0.790)], smooth=2.4)
    paw2m = ellipse_mask(0.658, 0.804, 0.042, 0.022, 2.4)
    plant2 = np.clip(leg2m + paw2m, 0, 1)
    # a soft valley shadow between the two forelegs
    multiply(scene, (0.55, 0.50, 0.52),
             ellipse_mask(0.712, 0.770, 0.028, 0.10, 12.0) * bodym * 0.30)
    plant2col = paint_form(plant2, FUR_WHITE, radius=26.0, ambient=0.50,
                           diffuse=0.72, diff_color=(1.0, 0.94, 0.84),
                           spec=0.05, rim=0.30, occl=0.30,
                           texture=noise, tex_amt=0.10)
    over(scene, plant2col, plant2)
    toes2 = mask_img()
    dt2 = ImageDraw.Draw(toes2)
    for tx in (0.644, 0.658, 0.672):
        dt2.line([pt(tx, 0.792), pt(tx, 0.806)], fill=255, width=int(P(0.0028)))
    multiply(scene, (0.72, 0.66, 0.62), to_f(blur(toes2, 3.0)) * paw2m * 0.8)

    # fur fringe over the whole dark silhouette
    silh = np.clip(bodym + plant2 + plant, 0, 1)
    f1 = fur_pass(bodym, count=2400, length=15.0, width=3, seed=SEED + 41)
    over(scene, (0.110, 0.106, 0.122), f1 * 0.34)
    lit = (np.linspace(0, 1, SS, dtype=np.float32)[None, :] < 0.655).astype(np.float32)
    f2 = fur_pass(bodym, count=1100, length=14.0, width=2, seed=SEED + 43,
                  weight=lit)
    over(scene, (0.80, 0.58, 0.33), f2 * 0.24)
    f3 = fur_pass(plant, count=520, length=10.0, width=2, seed=SEED + 45)
    over(scene, (0.90, 0.88, 0.85), f3 * 0.30)

    # ---------------- ears ------------------------------------------------
    ear_specs = (("ear_l", [(0.634, 0.312), (0.682, 0.292), (0.650, 0.252)], 61),
                 ("ear_r", [(0.796, 0.312), (0.748, 0.292), (0.780, 0.252)], 67))
    for key, inner, esd in ear_specs:
        em = poly_mask([(x / SS, y / SS) for (x, y) in
                        catmull(scale(CAT[key]), samples=22)], smooth=2.2)
        ecol = paint_form(em, FUR_DARK, radius=26.0, ambient=0.44, diffuse=1.00,
                          diff_color=(1.0, 0.84, 0.62), rim=0.85,
                          rim_color=(1.0, 0.76, 0.46), occl=0.20)
        over(scene, ecol, em)
        im = poly_mask([(x / SS, y / SS) for (x, y) in
                        catmull(scale(inner), samples=20)], smooth=3.2) * em
        icol = paint_form(im, (0.600, 0.361, 0.345), radius=14.0, ambient=0.50,
                          diffuse=0.70, occl=0.40)
        over(scene, icol, im)
        ef = fur_pass(em, count=320, length=10.0, width=2, seed=SEED + esd)
        over(scene, (0.78, 0.60, 0.40), ef * 0.22)

    # ---------------- head ------------------------------------------------
    headm = poly_mask([(x / SS, y / SS) for (x, y) in
                       catmull(scale(CAT["head"]), samples=26)], smooth=2.2)
    headcol = paint_form(headm, FUR_DARK, radius=56.0, ambient=0.48, diffuse=1.10,
                         diff_color=(1.0, 0.85, 0.64), spec=0.10, spec_pow=16.0,
                         rim=0.82, rim_color=(1.0, 0.80, 0.52), rim_pow=1.9,
                         occl=0.16, texture=noise, tex_amt=0.12)
    over(scene, headcol, headm)
    hf = fur_pass(headm, count=1400, length=12.0, width=3, seed=SEED + 51)
    over(scene, (0.118, 0.114, 0.129), hf * 0.32)
    hf2 = fur_pass(headm, count=700, length=12.0, width=2, seed=SEED + 53,
                   weight=(np.linspace(0, 1, SS, dtype=np.float32)[None, :]
                           < 0.665).astype(np.float32))
    over(scene, (0.88, 0.66, 0.39), hf2 * 0.24)

    # white blaze + muzzle
    blaze = poly_mask([(x / SS, y / SS) for (x, y) in
                       catmull(scale([(0.715, 0.300), (0.740, 0.350),
                                      (0.736, 0.400), (0.715, 0.420),
                                      (0.694, 0.400), (0.690, 0.350)]),
                               samples=20)], smooth=3.4) * headm
    bcol = paint_form(blaze, FUR_WHITE, radius=22.0, ambient=0.54, diffuse=0.68,
                      occl=0.30, texture=noise, tex_amt=0.10)
    over(scene, bcol, blaze * 0.92)

    muz = np.clip(ellipse_mask(0.692, 0.436, 0.040, 0.030, 2.6)
                  + ellipse_mask(0.738, 0.436, 0.040, 0.030, 2.6)
                  + ellipse_mask(0.715, 0.462, 0.042, 0.026, 2.6), 0, 1) * headm
    mcol = paint_form(muz, FUR_WHITE, radius=20.0, ambient=0.56, diffuse=0.70,
                      diff_color=(1.0, 0.95, 0.86), occl=0.26,
                      texture=noise, tex_amt=0.08)
    over(scene, mcol, muz)
    mf = fur_pass(muz, count=700, length=11.0, width=2, seed=SEED + 57)
    over(scene, (0.97, 0.95, 0.92), mf * 0.40)

    # ---------------- eyes ------------------------------------------------
    # a slight up-and-away glance -- the "I was looking at the ceiling,
    # officer, I never saw the mug" innocent aversion
    for ex in (0.671, 0.759):
        draw_eye(scene, ex, 0.374, gaze=(0.30, -0.34))

    # brow tufts: a worried little arch over each eye
    brow = mask_img()
    dbw = ImageDraw.Draw(brow)
    dbw.arc([P(0.646), P(0.318), P(0.700), P(0.352)], 190, 350,
            fill=255, width=int(P(0.0042)))
    dbw.arc([P(0.730), P(0.318), P(0.784), P(0.352)], 190, 350,
            fill=255, width=int(P(0.0042)))
    over(scene, (0.72, 0.68, 0.64), to_f(blur(brow, 2.6)) * headm * 0.40)

    # ---------------- nose, mouth, whiskers -------------------------------
    nose = poly_mask([(0.715, 0.4295), (0.7005, 0.4155), (0.7295, 0.4155)],
                     smooth=2.0)
    ncol = paint_form(nose, (0.773, 0.447, 0.439), radius=9.0, ambient=0.52,
                      diffuse=0.70, spec=0.50, spec_pow=7.0)
    over(scene, ncol, nose)

    mouth = mask_img()
    dm = ImageDraw.Draw(mouth)
    w = int(P(0.0034))
    dm.line([pt(0.715, 0.4295), pt(0.715, 0.4425)], fill=255, width=w)
    dm.arc([P(0.6975), P(0.4345), P(0.7155), P(0.4525)], 290, 30, fill=255, width=w)
    dm.arc([P(0.7145), P(0.4345), P(0.7325), P(0.4525)], 150, 250, fill=255, width=w)
    over(scene, (0.235, 0.200, 0.204), to_f(blur(mouth, 1.8)) * 0.80)

    whisk = mask_img()
    dw = ImageDraw.Draw(whisk)
    for side in (-1, 1):
        for i, (dy0, dy1, length) in enumerate(((-0.004, -0.018, 0.115),
                                                (0.004, 0.000, 0.125),
                                                (0.012, 0.020, 0.108))):
            x0 = 0.715 + side * 0.030
            y0 = 0.438 + dy0
            x1 = x0 + side * length
            y1 = y0 + dy1 + 0.018
            xm = x0 + side * length * 0.5
            ym = y0 + dy1 * 0.4 - 0.006
            dw.line([pt(x0, y0), pt(xm, ym), pt(x1, y1)], fill=255,
                    width=int(P(0.0022)), joint="curve")
    over(scene, (0.97, 0.96, 0.93), to_f(blur(whisk, 1.6)) * 0.55)

    # a couple of long guard hairs off the ears
    tufts = mask_img()
    dtf = ImageDraw.Draw(tufts)
    for (x0, y0, x1, y1) in ((0.624, 0.258, 0.596, 0.226),
                             (0.636, 0.246, 0.614, 0.212),
                             (0.794, 0.258, 0.822, 0.226),
                             (0.782, 0.246, 0.804, 0.212)):
        dtf.line([pt(x0, y0), pt(x1, y1)], fill=255, width=int(P(0.0020)))
    over(scene, (0.90, 0.78, 0.60), to_f(blur(tufts, 1.8)) * 0.40)


def draw_eye(scene, cx, cy, gaze=(0.0, 0.0)):
    rx, ry = 0.0375, 0.0405
    # where the iris/pupil sit inside the eye-white (in iris-radius units)
    gx = gaze[0] * rx * 0.46
    gy = gaze[1] * ry * 0.46

    socket = ellipse_mask(cx, cy, rx * 1.22, ry * 1.18, 10.0)
    multiply(scene, (0.62, 0.58, 0.60), socket * 0.35)

    sclera = ellipse_mask(cx, cy, rx, ry, 1.8)
    scol = paint_form(sclera, (0.957, 0.941, 0.918), radius=16.0, ambient=0.60,
                      diffuse=0.48, occl=0.46)
    over(scene, scol, sclera)
    # faint pink inner-corner and a cool upper shadow for roundness
    multiply(scene, (0.84, 0.70, 0.66),
             ellipse_mask(cx - rx * 0.78, cy + ry * 0.12, rx * 0.26, ry * 0.26, 5.0)
             * sclera * 0.5)

    # iris, nearly filling the eye -> wide-eyed innocence
    ir = rx * 0.92
    icx, icy = cx + gx, cy + 0.0012 + gy
    iris = ellipse_mask(icx, icy, ir, ir * 1.03, 1.6)
    nx, ny, nz, h = normals(iris, 14.0)
    rad = np.clip(1.0 - h, 0, 1)
    icol = np.empty((SS, SS, 3), dtype=np.float32)
    # amber-green: luminous gold-green centre into a deep amber rim
    c_in, c_out = (0.706, 0.639, 0.278), (0.286, 0.329, 0.133)
    for c in range(3):
        icol[..., c] = c_in[c] + (c_out[c] - c_in[c]) * np.clip(rad * 1.45, 0, 1)
    # a warm lower rim where light bounces through
    bounce = np.clip((np.linspace(0, 1, SS, dtype=np.float32)[:, None] - (icy + ir * 0.25))
                     / (ir * 0.9), 0, 1)
    icol += np.asarray((0.33, 0.27, 0.06), np.float32).reshape(1, 1, 3) * bounce
    over(scene, np.clip(icol, 0, 1), iris)

    # striations
    stri = mask_img()
    ds = ImageDraw.Draw(stri)
    rng = np.random.default_rng(SEED + int(cx * 10000))
    for i in range(36):
        a = i / 36 * math.tau + rng.random() * 0.06
        ds.line([(P(icx + math.cos(a) * ir * 0.34), P(icy + math.sin(a) * ir * 0.34)),
                 (P(icx + math.cos(a) * ir * 0.98), P(icy + math.sin(a) * ir * 0.98))],
                fill=255, width=int(P(0.0016)))
    multiply(scene, (0.64, 0.56, 0.34), to_f(blur(stri, 2.0)) * iris * 0.50)

    # dark limbal ring -- the key to not looking like a flat sticker
    iris_u8 = Image.fromarray((iris * 255).astype(np.uint8), "L")
    ring = np.clip(to_f(blur(iris_u8, 3.4)) - to_f(blur(iris_u8, 0.8)), 0, 1)
    multiply(scene, (0.16, 0.14, 0.09), np.clip(ring * 3.4, 0, 1) * 0.85)

    # big dilated pupil
    pr = ir * 0.60
    pupil = ellipse_mask(icx, icy + 0.0004, pr * 0.92, pr * 1.06, 1.6)
    over(scene, (0.047, 0.039, 0.051), pupil * 0.98)

    # catchlights: a crisp key highlight upper-left, a dim fill lower-right
    cl = mask_img()
    dc = ImageDraw.Draw(cl)
    r1 = rx * 0.24
    dc.ellipse([P(icx - rx * 0.40 - r1), P(icy - ry * 0.42 - r1),
                P(icx - rx * 0.40 + r1), P(icy - ry * 0.42 + r1)], fill=255)
    r2 = rx * 0.10
    dc.ellipse([P(icx + rx * 0.30 - r2), P(icy + ry * 0.32 - r2),
                P(icx + rx * 0.30 + r2), P(icy + ry * 0.32 + r2)], fill=200)
    over(scene, (1.0, 0.99, 0.96), to_f(blur(cl, 1.8)) * 0.98)

    # lid line + lash, heavier on top
    lid = mask_img()
    dl = ImageDraw.Draw(lid)
    dl.arc([P(cx - rx * 1.04), P(cy - ry * 1.06), P(cx + rx * 1.04), P(cy + ry * 1.06)],
           0, 360, fill=255, width=int(P(0.0042)))
    over(scene, (0.090, 0.078, 0.090), to_f(blur(lid, 2.0)) * 0.80)
    upper = mask_img()
    du = ImageDraw.Draw(upper)
    du.arc([P(cx - rx * 1.06), P(cy - ry * 1.12), P(cx + rx * 1.06), P(cy + ry * 1.00)],
           196, 344, fill=255, width=int(P(0.0062)))
    over(scene, (0.063, 0.055, 0.063), to_f(blur(upper, 2.4)) * 0.85)


# --------------------------------------------------------------------------
# final grade
# --------------------------------------------------------------------------

def grade(scene, noise):
    ys = np.linspace(-1.0, 1.0, SS, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, SS, dtype=np.float32)[None, :]
    r2 = xs * xs + ys * ys

    # bloom
    lum = scene.max(axis=2)
    hot = np.clip((lum - 0.74) / 0.26, 0, 1)
    glow = blur_f(hot, 34.0)
    screen(scene, (1.0, 0.95, 0.86), glow * 0.30)

    # warm/cool split toning
    shadows = np.clip(1.0 - lum * 1.6, 0, 1)
    scene[..., 2] += shadows * 0.045
    scene[..., 0] += np.clip(lum - 0.4, 0, 1) * 0.035

    # vignette
    vig = 1.0 - 0.22 * np.clip(r2 * 0.78 - 0.12, 0, 1)
    scene *= vig[..., None]

    # canvas tooth
    scene *= (0.97 + 0.06 * noise[..., None])

    np.clip(scene, 0.0, 1.0, out=scene)
    # filmic S-curve, blended back so the midtones keep their light
    tone = np.clip(scene * (scene * (2.46 * scene + 0.56) + 0.03) /
                   (scene * (2.40 * scene + 0.80) + 0.22), 0.0, 1.0)
    scene[...] = np.clip(scene * 0.38 + tone * 0.62, 0.0, 1.0)


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def render() -> Image.Image:
    noise = fbm(SEED + 1, octaves=6, base=5, persistence=0.52)
    grain = fbm(SEED + 2, octaves=4, base=3, persistence=0.60)
    grain = np.asarray(
        Image.fromarray((grain * 255).astype(np.uint8), "L")
        .resize((SS // 7, SS), Image.Resampling.BILINEAR)
        .resize((SS, SS), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    scene = np.zeros((SS, SS, 3), dtype=np.float32)
    paint_background(scene, noise)
    paint_window(scene, noise)
    paint_table(scene, noise, grain)
    paint_shafts(scene)

    # the mug's shadow: a wide soft one thrown to the right, plus a tight
    # contact band directly beneath the cylinder so it sits on the wood
    cast_shadow(scene, 0.318, 0.748, 0.175, 0.032, 28.0, 0.42)
    cast_shadow(scene, 0.285, 0.738, 0.118, 0.015, 9.0, 0.62)
    place_mug(scene)
    paint_spill(scene, noise)
    paint_pawprints(scene)
    paint_cat(scene, noise)
    grade(scene, noise)

    img = Image.fromarray((scene * 255.0 + 0.5).astype(np.uint8), "RGB")
    img = img.resize((OUT, OUT), Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.9, percent=58, threshold=3))
    return img


def save_entry(img: Image.Image, path: str) -> int:
    """Write a PNG <= 1 MiB, stepping down the palette only if needed."""
    limit = 1024 * 1024
    img.save(path, "PNG", optimize=True, compress_level=9)
    size = os.path.getsize(path)
    if size <= limit:
        return size
    for colors in (256, 224, 192, 160, 128, 96):
        q = img.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors,
                        dither=Image.Dither.FLOYDSTEINBERG)
        q.save(path, "PNG", optimize=True, compress_level=9)
        size = os.path.getsize(path)
        if size <= limit:
            return size
    return size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    args = ap.parse_args()

    img = render()
    entry = os.path.join(args.out, "entry.png")
    size = save_entry(img, entry)
    img.resize((300, 300), Image.Resampling.LANCZOS).save(
        os.path.join(args.out, "preview_300.png"), "PNG", optimize=True)
    print(f"{entry}  {img.size[0]}x{img.size[1]}  {size} bytes")


if __name__ == "__main__":
    main()
