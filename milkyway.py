#!/usr/bin/env python3
"""
milkyway.py -- the Milky Way as seen from inside, built from scratch.

We build a galaxy (logarithmic spiral arms, a tilted bar/bulge, thin + thick
disk, young blue arm population, HII regions), build a 3D dust field, then put
an observer at the Sun's position (8.2 kpc from the centre) and render the whole
sky: every star is projected, reddened by the dust along its line of sight
(Beer-Lambert ray-marching), and splatted into an all-sky image.

Dependencies: numpy + Pillow. No network, no data files.

    python milkyway.py                    # 4096x2048 equirectangular panorama
    python milkyway.py --proj hammer      # classic all-sky oval
    python milkyway.py --quick            # fast preview (~1 min)
    python milkyway.py --stars 6000000 --width 6144 --seed 7
"""
import argparse
import math
import time

import numpy as np
from PIL import Image

T0 = time.time()
R0 = 8.2                                   # Sun-galactic centre distance [kpc]
OBS = np.array([R0, 0.0, 0.02], np.float64)  # observer (x toward Sun, z = north)
NARMS = 4
TANP = math.tan(math.radians(12.5))        # spiral pitch angle
BAR_ANGLE = math.radians(27.0)
EXT = np.array([0.83, 1.0, 1.28], np.float32)  # A_lambda / A_V for R, G, B
LUMW = np.array([0.3, 0.59, 0.11], np.float32)


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------
# Galaxy structure
# --------------------------------------------------------------------------
def arm_profile(x, y, kappa, base):
    """Spiral-arm density modulation in [base, 1]; kappa = arm sharpness."""
    r = np.sqrt(x * x + y * y) + 1e-6
    th = np.arctan2(y, x)
    ph = NARMS * (th - np.log(r / 3.0) / TANP)
    return base + (1.0 - base) * np.exp(kappa * (np.cos(ph) - 1.0))


def kroupa(n, rng, mlo, mhi, extra=0.0):
    """Kroupa-like IMF on [mlo, mhi] Msun. `extra` steepens the slope above
    1 Msun to mimic lifetimes (massive stars are rarer among survivors)."""
    g = np.logspace(math.log10(mlo), math.log10(mhi), 4000)
    pdf = np.where(g < 0.5, 2.0 * g ** -1.3, g ** -2.3) * np.where(g > 1, g ** -extra, 1.0)
    cdf = np.cumsum(pdf * np.gradient(g))
    cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, g)


def star_props(m, rng, giant_p):
    """Visual luminosity (arbitrary units) and temperature from mass."""
    L = np.where(m < 0.43, 0.23 * m ** 2.3, m ** 3.5)
    T = np.clip(5772.0 * m ** 0.55, 2600, 40000)
    g = (rng.random(m.size) < giant_p) & (m > 0.7)       # red giants
    L = np.where(g, L * 70.0, L)
    T = np.where(g, rng.uniform(3700, 5000, m.size), T)
    Lv = L / (1.0 + (T / 8000.0) ** 3)                    # crude bolometric corr.
    return Lv.astype(np.float32), T.astype(np.float32)


def bb_rgb(T):
    """Blackbody colour (Tanner Helland fit), normalised to unit luminance."""
    t = np.clip(T, 1000, 40000).astype(np.float64) / 100.0
    tm = np.maximum(t - 60, 1e-3)
    r = np.where(t <= 66, 255.0, 329.698727446 * tm ** -0.1332047592)
    g = np.where(t <= 66, 99.4708025861 * np.log(t) - 161.1195681661,
                 288.1221695283 * tm ** -0.0755148492)
    b = np.where(t >= 66, 255.0,
                 np.where(t <= 19, 0.0,
                          138.5177312231 * np.log(np.maximum(t - 10, 1e-3)) - 305.0447927307))
    c = np.clip(np.stack([r, g, b], 1) / 255.0, 0.02, 1.0).astype(np.float32)
    return c / (c @ LUMW)[:, None]


def disk_positions(n, rng, Rd, h, kappa, base, rin, thick=0.0):
    xs, ys, got = [], [], 0
    while got < n:
        m = int((n - got) * 2.5) + 2000
        r = rng.gamma(2.0, Rd, m)
        th = rng.random(m) * 2 * np.pi
        x, y = r * np.cos(th), r * np.sin(th)
        p = arm_profile(x, y, kappa, base) * (1 - np.exp(-r / rin)) * (r < 16.0)
        k = rng.random(m) < p
        xs.append(x[k]); ys.append(y[k]); got += int(k.sum())
    x = np.concatenate(xs)[:n]
    y = np.concatenate(ys)[:n]
    hh = np.full(n, h)
    if thick:
        hh = np.where(rng.random(n) < thick, 0.9, h)
    z = rng.laplace(0, 1, n) * hh
    return np.stack([x, y, z], 1).astype(np.float32)


def bulge_positions(n, rng):
    nb = int(n * 0.7)
    x = np.concatenate([rng.normal(0, 1.3, nb), rng.normal(0, 0.6, n - nb)])
    y = np.concatenate([rng.normal(0, 0.5, nb), rng.normal(0, 0.6, n - nb)])
    z = np.concatenate([rng.normal(0, 0.35, nb), rng.normal(0, 0.6, n - nb)])
    c, s = math.cos(BAR_ANGLE), math.sin(BAR_ANGLE)      # tilted bar
    return np.stack([x * c - y * s, x * s + y * c, z], 1).astype(np.float32)


def build_stars(N, rng):
    n_bulge, n_young = int(0.15 * N), int(0.03 * N)
    n_old = N - n_bulge - n_young
    n_fg = 60000
    parts = []

    def add(pos, m, giant_p):
        Lv, T = star_props(m, rng, giant_p)
        parts.append((pos, Lv, bb_rgb(T), m))

    log("sampling old disk / bulge / young arm population")
    add(disk_positions(n_old, rng, 2.6, 0.30, 1.4, 0.65, 1.0, thick=0.12),
        kroupa(n_old, rng, 0.4, 2.0, 2.5), 0.12)
    add(bulge_positions(n_bulge, rng), kroupa(n_bulge, rng, 0.4, 1.0), 0.25)
    add(disk_positions(n_young, rng, 2.8, 0.07, 6.0, 0.03, 1.5),
        kroupa(n_young, rng, 2.0, 35.0, 1.0), 0.0)
    parts[-1] = (parts[-1][0], parts[-1][1] * 0.25, parts[-1][2], parts[-1][3])

    # solar neighbourhood: brings out the individual naked-eye stars
    fgp = (OBS + rng.normal(0, 1, (n_fg, 3)) * [0.45, 0.45, 0.15]).astype(np.float32)
    mfg = np.where(rng.random(n_fg) < 0.92, kroupa(n_fg, rng, 0.3, 2.0, 2.5),
                   kroupa(n_fg, rng, 2.0, 25.0))
    add(fgp, mfg, 0.05)

    # HII regions: pink glowing clumps around the massive young stars
    pos_y, Lv_y, _, m_y = parts[2]
    hot = np.where(m_y > 10)[0]
    hot = rng.choice(hot, size=min(2500, hot.size), replace=False)
    per = 80
    cen = np.repeat(pos_y[hot], per, axis=0)
    sig = np.repeat(rng.uniform(0.04, 0.14, hot.size), per)[:, None]
    npos = (cen + rng.normal(0, 1, cen.shape) * sig).astype(np.float32)
    nL = (np.repeat(Lv_y[hot], per) * 0.5 / per).astype(np.float32)
    pink = np.array([[1.0, 0.18, 0.30]], np.float32)
    ncol = np.repeat(pink / (pink @ LUMW), npos.shape[0], axis=0)
    parts.append((npos, nL, ncol, np.zeros(npos.shape[0], np.float32)))

    pos = np.concatenate([p[0] for p in parts])
    Lv = np.concatenate([p[1] for p in parts])
    col = np.concatenate([p[2] for p in parts])
    return pos, Lv, col, npos.shape[0]


# --------------------------------------------------------------------------
# Dust: analytic density baked to a 3D grid, then ray-marched per star
# --------------------------------------------------------------------------
GXY, GZ, DX, NZ = 16.5, 1.2, 0.08, 65
NXY = int(2 * GXY / DX) + 1
DZ = 2 * GZ / (NZ - 1)


def make_waves(rng, nw=14):
    waves = []
    for i in range(nw):
        lam = 2.6 * (0.3 / 2.6) ** (i / (nw - 1))        # 2.6 kpc .. 0.3 kpc
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        k = 2 * np.pi / lam * d * np.array([1, 1, 3.0])    # finer vertically
        waves.append((k, rng.random() * 2 * np.pi, lam ** 0.35))
    norm = math.sqrt(sum(a * a for _, _, a in waves) / 2)
    return [(k, ph, a / norm) for k, ph, a in waves]


def build_dust(rng, rho0, waves):
    log("baking dust grid")
    grid = np.zeros((NXY, NXY, NZ), np.float32)
    xs = np.linspace(-GXY, GXY, NXY, dtype=np.float32)
    zs = np.linspace(-GZ, GZ, NZ, dtype=np.float32)
    RD, HZ = 4.0, 0.10
    rho_sun = 0.9
    scale = rho0 * rho_sun * math.exp(R0 / RD)
    for i0 in range(0, NXY, 32):
        X, Y, Z = np.meshgrid(xs[i0:i0 + 32], xs, zs, indexing="ij")
        r = np.sqrt(X * X + Y * Y)
        base = scale * np.exp(-r / RD) * np.exp(-np.abs(Z) / HZ)
        base *= arm_profile(X, Y, 2.5, 0.3)
        n = np.zeros_like(X)
        for k, ph, a in waves:
            n += a * np.sin(X * k[0] + Y * k[1] + Z * k[2] + ph)
        base *= np.exp(1.25 * n - 0.78)
        d2 = (X - R0) ** 2 + Y ** 2 + (Z - OBS[2]) ** 2
        base *= 1.0 - 0.8 * np.exp(-d2 / (2 * 0.25 ** 2))   # local bubble
        grid[i0:i0 + 32] = base
    return grid.ravel()


def sample_grid(g, x, y, z):
    fx, fy, fz = (x + GXY) / DX, (y + GXY) / DX, (z + GZ) / DZ
    inside = (fx >= 0) & (fx < NXY - 1) & (fy >= 0) & (fy < NXY - 1) & (fz >= 0) & (fz < NZ - 1)
    fx = np.clip(fx, 0, NXY - 1.001); fy = np.clip(fy, 0, NXY - 1.001); fz = np.clip(fz, 0, NZ - 1.001)
    i, j, k = fx.astype(np.int32), fy.astype(np.int32), fz.astype(np.int32)
    tx, ty, tz = fx - i, fy - j, fz - k
    f = (i * NXY + j) * NZ + k
    sx = NXY * NZ
    c00 = g[f] * (1 - tz) + g[f + 1] * tz
    c01 = g[f + NZ] * (1 - tz) + g[f + NZ + 1] * tz
    c10 = g[f + sx] * (1 - tz) + g[f + sx + 1] * tz
    c11 = g[f + sx + NZ] * (1 - tz) + g[f + sx + NZ + 1] * tz
    v = (c00 * (1 - ty) + c01 * ty) * (1 - tx) + (c10 * (1 - ty) + c11 * ty) * tx
    return v * inside


def optical_depth(g, pos, rng, nsteps, power=1.7):
    """V-band optical depth from the observer to each star (jittered march)."""
    d = pos - OBS.astype(np.float32)
    dist = np.sqrt((d * d).sum(1))
    edges = (np.arange(nsteps + 1) / nsteps) ** power
    tau = np.zeros(len(pos), np.float32)
    ob = OBS.astype(np.float32)
    for i in range(nsteps):
        s0, s1 = edges[i], edges[i + 1]
        s = (s0 + (s1 - s0) * rng.random(len(pos))).astype(np.float32)
        p = ob + d * s[:, None]
        tau += sample_grid(g, p[:, 0], p[:, 1], p[:, 2]) * np.float32(s1 - s0)
    return tau * dist, dist


# --------------------------------------------------------------------------
# Projection + splatting
# --------------------------------------------------------------------------
def project_lb(l, b, proj):
    """Galactic (l, b) [rad] -> image (u, v) in [0,1]; l=0 at centre, east left."""
    lam = -l
    lam = (lam + np.pi) % (2 * np.pi) - np.pi
    if proj == "equirect":
        return 0.5 + lam / (2 * np.pi), 0.5 - b / np.pi
    den = np.sqrt(1 + np.cos(b) * np.cos(lam / 2))
    X = 2 * math.sqrt(2) * np.cos(b) * np.sin(lam / 2) / den
    Y = math.sqrt(2) * np.sin(b) / den
    return X / (4 * math.sqrt(2)) + 0.5, 0.5 - Y / (2 * math.sqrt(2))


def project_vec(v, proj):
    r = np.sqrt((v * v).sum(1)) + 1e-9
    l = np.arctan2(v[:, 1], -v[:, 0])
    b = np.arcsin(np.clip(v[:, 2] / r, -1, 1))
    return project_lb(l, b, proj)


def splat(img, u, w, rgb, W, H):
    """Bilinear point splat into img (3, H*W) using bincount."""
    px, py = u * W - 0.5, w * H - 0.5
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = (px - x0).astype(np.float32), (py - y0).astype(np.float32)
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                       (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        idx = yi[ok] * W + xi[ok]
        for c in range(3):
            img[c] += np.bincount(idx, weights=rgb[ok, c] * wt[ok],
                                  minlength=W * H).astype(np.float32)


def gauss_blur(a, sigma):
    fy = np.fft.fftfreq(a.shape[0])[:, None]
    fx = np.fft.rfftfreq(a.shape[1])[None, :]
    k = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * k, s=a.shape).astype(np.float32)


def draw_psf(img, cx, cy, rgb, sig, amp):
    r = int(math.ceil(4 * sig))
    x0, y0 = int(round(cx)), int(round(cy))
    H, W, _ = img.shape
    xa, xb, ya, yb = max(x0 - r, 0), min(x0 + r + 1, W), max(y0 - r, 0), min(y0 + r + 1, H)
    if xa >= xb or ya >= yb:
        return
    dx = (np.arange(xa, xb) - cx)[None, :]
    dy = (np.arange(ya, yb) - cy)[:, None]
    g = np.exp(-(dx * dx + dy * dy) / (2 * sig * sig)) * (amp / (2 * math.pi * sig * sig))
    img[ya:yb, xa:xb] += g[:, :, None] * rgb[None, None, :]


def draw_spikes(img, cx, cy, rgb, amp, length):
    H, W, _ = img.shape
    x0, y0 = int(round(cx)), int(round(cy))
    for n in range(1, length):
        f = amp * 0.35 / (1.0 + n) ** 1.25
        for sx, sy in ((n, 0), (-n, 0), (0, n), (0, -n)):
            xx, yy = x0 + sx, y0 + sy
            if 0 <= xx < W and 0 <= yy < H:
                img[yy, xx] += f * rgb


def add_blob(img, white, proj, W, H, l_deg, b_deg, sx, sy, ang_deg, peak, color, rng, n=40000):
    """Diffuse Gaussian object (Magellanic clouds, M31) in sky coordinates."""
    a = rng.normal(0, 1, n) * sx
    c = rng.normal(0, 1, n) * sy
    ca, sa = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    dl, db = a * ca - c * sa, a * sa + c * ca
    b = np.radians(b_deg + db)
    l = np.radians(l_deg) + np.radians(dl) / max(math.cos(math.radians(b_deg)), 0.05)
    u, w = project_lb(l, b, proj)
    spx, spy = sx * W / 360.0, sy * W / 360.0
    total = peak * white * 2 * math.pi * spx * spy
    rgb = np.tile((np.array(color, np.float32) * total / n)[None, :], (n, 1))
    tmp = np.zeros((3, W * H), np.float32)
    splat(tmp, u, w, rgb, W, H)
    img += tmp.reshape(3, H, W).transpose(1, 2, 0)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Render the Milky Way from inside.")
    ap.add_argument("--stars", type=int, default=3_000_000)
    ap.add_argument("--width", type=int, default=4096)
    ap.add_argument("--proj", choices=["equirect", "hammer"], default="equirect")
    ap.add_argument("--steps", type=int, default=24, help="dust ray-march steps")
    ap.add_argument("--dust", type=float, default=1.0, help="dust density scale")
    ap.add_argument("--gain", type=float, default=0.18, help="brightness of resolved stars")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="milkyway_sky.png")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.stars, a.width, a.steps = 600_000, 1600, 16
    W = a.width
    H = W // 2
    rng = np.random.default_rng(a.seed)

    pos, Lv, col0, n_neb = build_stars(a.stars, rng)
    N = len(pos)
    log(f"{N:,} light sources")

    grid = build_dust(rng, a.dust, make_waves(rng))

    rgb = np.empty((N, 3), np.float32)
    U = np.empty(N, np.float32)
    V = np.empty(N, np.float32)
    CH = 250_000
    for s in range(0, N, CH):
        p = pos[s:s + CH]
        tau, dist = optical_depth(grid, p, rng, a.steps)
        flux = Lv[s:s + CH] / (dist ** 2 + 4e-4)
        rgb[s:s + CH] = col0[s:s + CH] * flux[:, None] * np.exp(-tau[:, None] * EXT[None, :])
        U[s:s + CH], V[s:s + CH] = project_vec(p - OBS.astype(np.float32), a.proj)
        if (s // CH) % 4 == 0:
            log(f"  extinction {min(s + CH, N):,}/{N:,}")
    del grid

    # brightest stars get real PSFs; everything else builds the unresolved glow
    lumf = rgb @ LUMW
    K = max(200, int(0.0004 * W * H))
    sel = lumf.copy()
    sel[N - n_neb:] = 0                      # HII clumps stay diffuse
    bright = np.argpartition(sel, -K)[-K:]
    bright = bright[np.argsort(-lumf[bright])]
    keep = np.ones(N, bool)
    keep[bright] = False
    # tame outliers so a few luminous stars can't speckle the unresolved glow
    cap = float(np.percentile(lumf[keep][::5], 97.0))
    over = lumf > cap
    over &= keep
    rgb[over] *= (cap / lumf[over])[:, None]

    log("splatting glow")
    acc = np.zeros((3, W * H), np.float32)
    cnt = np.zeros((3, W * H), np.float32)
    for s in range(0, N, 1_000_000):
        sl = slice(s, s + 1_000_000)
        m = keep[sl]
        splat(acc, U[sl][m], V[sl][m], rgb[sl][m], W, H)
        splat(cnt, U[sl][m], V[sl][m], np.ones((int(m.sum()), 3), np.float32), W, H)
    hdr = acc.reshape(3, H, W).transpose(1, 2, 0).copy()
    del acc
    # adaptive smoothing: sparse sky -> wide kernel, dense band -> narrow kernel
    dens = gauss_blur(cnt[0].reshape(H, W), 6.0)
    del cnt
    t = np.clip(dens / 0.35, 0, 1)
    for c in range(3):
        ch = hdr[:, :, c]
        hdr[:, :, c] = t * gauss_blur(ch, 1.2) + (1 - t) * gauss_blur(ch, 9.0)

    # image-plane mask (hammer oval)
    yy, xx = np.mgrid[0:H, 0:W]
    if a.proj == "hammer":
        X = (xx / W - 0.5) * 4 * math.sqrt(2)
        Y = (0.5 - yy / H) * 2 * math.sqrt(2)
        mask = (X / (2 * math.sqrt(2))) ** 2 + (Y / math.sqrt(2)) ** 2 <= 1.0
    else:
        mask = np.ones((H, W), bool)
    lum = hdr @ LUMW
    white = float(np.percentile(lum[mask][::7], 99.6))
    log(f"white level {white:.3g}")

    # satellites and neighbours
    log("Magellanic clouds + Andromeda")
    add_blob(hdr, white, a.proj, W, H, 280.5, -32.9, 3.2, 2.6, 20, 0.22, (0.85, 0.9, 1.0), rng)
    add_blob(hdr, white, a.proj, W, H, 302.8, -44.3, 1.3, 1.0, 40, 0.18, (0.85, 0.9, 1.0), rng, 15000)
    add_blob(hdr, white, a.proj, W, H, 121.2, -21.6, 2.6, 0.7, 35, 0.14, (1.0, 0.92, 0.8), rng)

    # bright stars as PSFs with soft spikes
    log("bright stars")
    fthr = float(lumf[bright[-1]])
    gain = a.gain * white * 2 * math.pi * 0.9 ** 2 / fthr
    star_layer = np.zeros_like(hdr)
    for rank, i in enumerate(bright):
        ratio = max(lumf[i] / fthr, 1.0)
        sig = min(0.8 + 0.6 * math.log10(ratio), 3.4)
        feff = fthr * ratio ** 0.5 * gain
        col = rgb[i] / max(lumf[i], 1e-30)
        col = 0.6 * col + 0.4     # keep star colours subtle
        cx, cy = U[i] * W - 0.5, V[i] * H - 0.5
        draw_psf(star_layer, cx, cy, col, sig, feff)
        if rank < 50:
            draw_spikes(star_layer, cx, cy, col, feff / (2 * math.pi * sig * sig), int(10 + 14 * math.log10(ratio)))
    hdr += star_layer

    # bloom
    log("bloom + tone mapping")
    for c in range(3):
        ch = hdr[:, :, c]
        hdr[:, :, c] = ch + 0.10 * gauss_blur(ch, 3.0) + 0.16 * gauss_blur(ch, 14.0)

    lum = hdr @ LUMW
    white2 = float(np.percentile(lum[mask][::7], 99.6))
    x = np.maximum(hdr / white2 - 0.012, 0)      # black-level pedestal
    lx = np.maximum(x @ LUMW, 1e-9)
    S = 22.0
    Y = np.arcsinh(S * lx) / math.asinh(S)
    out = x * (Y / lx)[:, :, None]
    out = out / (1.0 + 0.25 * out)
    out += np.array([0.010, 0.014, 0.026], np.float32)            # night-sky floor
    gray = (out @ LUMW)[:, :, None]
    out = gray + (out - gray) * 1.30                              # saturation
    out = np.clip(out, 0, 1) ** 0.95
    out += rng.normal(0, 0.6 / 255, out.shape)                    # dither
    out[~mask] = 0
    img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    img.save(a.out)
    log(f"saved {a.out} ({W}x{H})")


if __name__ == "__main__":
    main()
