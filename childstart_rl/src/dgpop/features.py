"""Per-task kinematic / pressure / regularity features from one handwriting recording.

All features are computed from the pen-down samples (pen_status == pen_down_value) unless noted.
Spacing and baseline features are PROXIES (self-referential regularity measures): the printed
templates are not available as coordinates, so no template DTW is computed here. The `report`
step checks every proxy against the dataset's own expert ratings.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter

NAN = float("nan")


def _odd_le(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n - 1


def clean_signal(a: dict) -> dict | None:
    """Drop non-finite rows, sort by time, remove non-increasing timestamps."""
    t = np.asarray(a["time"], float)
    ok = np.isfinite(t) & np.isfinite(a["x"]) & np.isfinite(a["y"]) & np.isfinite(a["pen_status"])
    if ok.sum() < 3:
        return None
    out = {k: np.asarray(v, float)[ok] for k, v in a.items()}
    order = np.argsort(out["time"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    keep = np.concatenate([[True], np.diff(out["time"]) > 0])
    out = {k: v[keep] for k, v in out.items()}
    out["pressure"] = np.nan_to_num(out["pressure"], nan=0.0)
    return out if len(out["time"]) >= 3 else None


def split_strokes(t: np.ndarray, pen: np.ndarray, down_value: float, gap_s: float) -> list[np.ndarray]:
    """Index arrays of maximal pen-down runs; a time gap > gap_s inside a run also starts a new stroke."""
    down = np.flatnonzero(np.isclose(pen, down_value))
    if down.size == 0:
        return []
    brk = np.flatnonzero((np.diff(down) > 1) | (np.diff(t[down]) > gap_s)) + 1
    return [s for s in np.split(down, brk) if s.size >= 1]


def _smooth_kin(x, y, t, cfg_f, deriv: int):
    n = len(t)
    w = min(cfg_f["sg_window"], _odd_le(n))
    po = cfg_f["sg_polyorder"]
    if w <= po:
        return None
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return None
    dx = savgol_filter(x, w, po, deriv=deriv, delta=dt, mode="interp")
    dy = savgol_filter(y, w, po, deriv=deriv, delta=dt, mode="interp")
    return dx, dy, dt


def circ_sd_deg(angles_deg: np.ndarray) -> float:
    a = np.deg2rad(angles_deg[np.isfinite(angles_deg)])
    if a.size < 3:
        return NAN
    R = np.hypot(np.mean(np.cos(a)), np.mean(np.sin(a)))
    R = min(max(R, 1e-12), 1.0)
    return float(np.rad2deg(np.sqrt(-2.0 * np.log(R))))


def _cv(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    return float(np.std(v, ddof=1) / abs(np.mean(v))) if v.size >= 3 and np.mean(v) != 0 else NAN


def oscillation_features(x, y, cfg_f) -> dict:
    """Regularity of repeated up/down patterns (saw, loops, rainbow): amplitude CV, spacing CV,
    and deviation of the upper/lower envelopes from a straight line. Orientation-free: uses both
    the maxima and the minima of y, so it does not depend on the tablet's y-axis direction."""
    out = {"peak_height_cv": NAN, "peak_spacing_cv": NAN, "line_dev_norm": NAN, "n_osc_peaks": 0}
    if len(y) < 40:
        return out
    w = min(9, _odd_le(len(y)))
    ys = savgol_filter(y, w, 3, mode="interp")
    rng = float(ys.max() - ys.min())
    if rng <= 0:
        return out
    prom = cfg_f["osc_prominence_frac"] * rng
    dist = cfg_f["osc_min_distance_samples"]
    pk, _ = find_peaks(ys, prominence=prom, distance=dist)
    tr, _ = find_peaks(-ys, prominence=prom, distance=dist)
    out["n_osc_peaks"] = int(len(pk))
    m = cfg_f["osc_min_extrema"]
    if len(pk) < m or len(tr) < m:
        return out
    # amplitude of each maximum relative to the mean of the minima on either side (or the nearest one)
    amps = []
    for p in pk:
        left = tr[tr < p]
        right = tr[tr > p]
        nbrs = list(left[-1:]) + list(right[:1])      # nearest minimum on each side (lists, not array addition)
        base = [ys[i] for i in nbrs]
        if base:
            amps.append(abs(ys[p] - float(np.mean(base))))
    out["peak_height_cv"] = _cv(np.array(amps))
    out["peak_spacing_cv"] = _cv(np.diff(x[pk]))
    amp_mean = float(np.mean(amps)) if amps else NAN
    devs = []
    for idx in (pk, tr):
        if len(idx) >= m and np.ptp(x[idx]) > 0:
            coef = np.polyfit(x[idx], ys[idx], 1)
            devs.append(np.std(ys[idx] - np.polyval(coef, x[idx]), ddof=2 if len(idx) > 2 else 0))
    if devs and np.isfinite(amp_mean) and amp_mean > 0:
        out["line_dev_norm"] = float(np.mean(devs) / amp_mean)
    return out


def text_features(x, y, t, strokes, cfg_f) -> dict:
    """Spacing / baseline proxies for multi-stroke text tasks (dictation, copy).
    Lines are found with a left-return rule; baseline = scatter of stroke centroids around a
    per-line regression, normalised by the median stroke height; spacing = robust CV (IQR/1.349/median) of positive
    horizontal gaps between consecutive strokes."""
    out = {"baseline_dev_norm": NAN, "gap_rcv": NAN, "gap_median_over_height": NAN, "n_text_lines": 0}
    st = []
    for s in strokes:
        if len(s) >= cfg_f["text_min_stroke_samples"]:
            xs, ys = x[s], y[s]
            st.append((xs.min(), xs.max(), ys.min(), ys.max(), xs[0], float(np.mean(xs)), float(np.mean(ys))))
    if len(st) < cfg_f["text_min_strokes_per_line"]:
        return out
    st = np.array(st)
    heights = st[:, 3] - st[:, 2]
    med_h = float(np.median(heights[heights > 0])) if np.any(heights > 0) else NAN
    # split into lines by a large leftward return of the stroke start
    line_id = np.zeros(len(st), int)
    cur = 0
    for i in range(1, len(st)):
        if st[i, 4] < st[i - 1, 4] - cfg_f["text_line_return_dx_mm"]:
            cur += 1
        line_id[i] = cur
    resid, gaps = [], []
    n_lines = 0
    for L in np.unique(line_id):
        m = line_id == L
        if m.sum() < cfg_f["text_min_strokes_per_line"]:
            continue
        n_lines += 1
        xc, yc = st[m, 5], st[m, 6]
        if np.ptp(xc) > 0:
            coef = np.polyfit(xc, yc, 1)
            resid.extend(yc - np.polyval(coef, xc))
        g = st[m, 0][1:] - st[m, 1][:-1]          # xmin(next) - xmax(prev)
        gaps.extend(g[g > 0.1])
    out["n_text_lines"] = n_lines
    if len(resid) >= 5 and np.isfinite(med_h) and med_h > 0:
        out["baseline_dev_norm"] = float(np.std(resid, ddof=1) / med_h)
    if len(gaps) >= 5:
        gaps = np.asarray(gaps)
        med = float(np.median(gaps))
        q75, q25 = np.percentile(gaps, [75, 25])
        out["gap_rcv"] = float((q75 - q25) / 1.349 / med) if med > 0 else NAN   # robust CV: IQR-based (word-gap outliers)
        if np.isfinite(med_h) and med_h > 0:
            out["gap_median_over_height"] = float(np.median(gaps) / med_h)
    return out


def task_features(a: dict, family: str, cfg: dict) -> dict:
    """Features for one task recording. `a` holds arrays x,y,time,pen_status,azimuth,tilt,pressure."""
    cf = cfg["features"]
    down_value = cfg["signal"]["pen_down_value"]
    s = clean_signal(a)
    base = {"n_samples": int(len(a["time"]))}
    if s is None:
        return base
    t, x, y, pen, p = s["time"], s["x"], s["y"], s["pen_status"], s["pressure"]
    dur = float(t[-1] - t[0])
    strokes = split_strokes(t, pen, down_value, cfg["signal"]["stroke_gap_s"])
    feat = dict(base, duration_s=dur, n_strokes=len(strokes))
    if dur <= 0 or not strokes:
        return feat

    step_len, step_dt, step_t, step_speed = [], [], [], []
    on_time = 0.0
    kept = []                                   # strokes long enough for smoothing-based measures
    for sidx in strokes:
        if len(sidx) < 2:
            continue
        ts, xs, ys = t[sidx], x[sidx], y[sidx]
        on_time += float(ts[-1] - ts[0])
        d = np.hypot(np.diff(xs), np.diff(ys))
        step_len.append(d)
        step_dt.append(np.diff(ts))
        step_t.append(ts[1:])
        if len(sidx) >= cf["min_stroke_samples"]:
            kept.append(sidx)
    if not step_len:
        return feat
    step_len, step_dt, step_t = np.concatenate(step_len), np.concatenate(step_dt), np.concatenate(step_t)
    path = float(step_len.sum())
    feat.update(
        on_surface_time_s=on_time,
        path_length_mm=path,
        speed_mean_mm_s=path / on_time if on_time > 0 else NAN,
        pause_ratio_air=max(0.0, (dur - on_time) / dur),
        n_pen_lifts=max(0, len(strokes) - 1),
    )
    n_gaps = max(0, len(strokes) - 1)
    feat["air_pause_mean_s"] = (dur - on_time) / n_gaps if n_gaps > 0 else NAN

    # smoothed speed for dwell, NCV and jerk (per long-enough stroke)
    dwell_t = 0.0
    nj_list, ncv_total, ncv_path = [], 0, 0.0
    sp_all = []
    for sidx in kept:
        ts, xs, ys = t[sidx], x[sidx], y[sidx]
        k1 = _smooth_kin(xs, ys, ts, cf, 1)
        if k1 is None:
            continue
        vx, vy, dt = k1
        sp = np.hypot(vx, vy)
        sp_all.append(sp)
        dwell_t += float(np.sum(sp < cf["dwell_speed_mm_s"]) * dt)
        pk, _ = find_peaks(sp, prominence=cf["ncv_prominence_frac"] * max(float(sp.max()), 1e-9))
        L = float(np.hypot(np.diff(xs), np.diff(ys)).sum())
        if L >= cf["min_stroke_len_mm"]:
            ncv_total += len(pk)
            ncv_path += L
            k3 = _smooth_kin(xs, ys, ts, cf, 3)
            if k3 is not None:
                jx, jy, dt3 = k3
                T = float(ts[-1] - ts[0])
                int_j2 = float(np.sum(jx ** 2 + jy ** 2) * dt3)
                nj_list.append(np.sqrt(0.5 * int_j2 * T ** 5 / L ** 2))
    feat["pause_ratio_total"] = min(1.0, feat["pause_ratio_air"] + dwell_t / dur)
    feat["njerk"] = float(np.median(nj_list)) if nj_list else NAN
    feat["ncv_per_cm"] = ncv_total / (ncv_path / 10.0) if ncv_path > 0 else NAN
    if sp_all:
        spc = np.concatenate(sp_all)
        feat["speed_cv"] = float(np.std(spc) / np.mean(spc)) if np.mean(spc) > 0 else NAN

    # pressure / tilt / azimuth on pen-down samples
    down = np.isclose(pen, down_value)
    pp = p[down & (p > 0)]
    if pp.size >= 3:
        feat.update(pressure_mean=float(pp.mean()), pressure_sd=float(pp.std(ddof=1)),
                    pressure_cv=float(pp.std(ddof=1) / pp.mean()) if pp.mean() > 0 else NAN,
                    pressure_max=float(pp.max()))
    tl = np.asarray(s["tilt"], float)[down]
    az = np.asarray(s["azimuth"], float)[down]
    if np.isfinite(tl).sum() >= 3:
        feat.update(tilt_mean=float(np.nanmean(tl)), tilt_sd=float(np.nanstd(tl, ddof=1)))
    feat["azimuth_circsd"] = circ_sd_deg(az)

    if family in cfg["task_sets"]["osc"]:
        yy = np.concatenate([y[sidx] for sidx in strokes]) if strokes else y
        xx = np.concatenate([x[sidx] for sidx in strokes]) if strokes else x
        feat.update(oscillation_features(xx, yy, cf))
    if family in cfg["task_sets"]["text"]:
        feat.update(text_features(x, y, t, strokes, cf))
        # first-half vs second-half drift (weak proxy for fatigue capacity; ASSUMPTION)
        mid = t[0] + dur / 2.0
        h1 = step_t <= mid
        on1, on2 = step_dt[h1].sum(), step_dt[~h1].sum()
        if on1 > 0 and on2 > 0:
            v1, v2 = step_len[h1].sum() / on1, step_len[~h1].sum() / on2
            feat["speed_drift"] = float((v2 - v1) / v1) if v1 > 0 else NAN
            half = dur / 2.0
            feat["pause_drift"] = float((1 - on2 / half) - (1 - on1 / half))
    return feat
