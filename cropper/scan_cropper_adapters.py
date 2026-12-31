"""Optional physical edge refinements, independent of scanner model.

sheet_edges looks for a narrow dark margin or a smooth backing with a cast
shadow. Both use the same four-side traversal and geometric checks. If the
observations are inconclusive, the core uses its general paper mask.

Other hooks handle a bed rim, a ruler in a fixed-width scan, and print
that merges with the backing. The last check requires agreement with
the height of the other pages in the batch.
"""
from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np
from PIL import Image

from cropper.auto import SIDES, SIDE_LABELS, _robust_line, check_cancel

# Adapted and generic per-page analyses of one file are cached separately.
# Change this when a per-page step here changes its results.
CACHE_KEY = '|adapters:7'


# --- Physical edge selection ------------------------------------------------

def _inward_strips(gray):
    """Each row runs from the outside towards the centre of the scan."""
    return dict(left=gray, right=gray[:, ::-1], top=gray.T, bottom=gray.T[:, ::-1])


def _dark_ceiling(strips):
    """Estimate the upper tone of a dark backing from exposed sides.

    Use the second darkest stable margin. A single black ink strip cannot
    select this detector, and up to two edges may already have been cut off.
    A minimum noise allowance accommodates near-black JPEG ringing.
    """
    levels = []
    for strip in strips.values():
        pad = len(strip)//12
        low, mid, high = np.percentile(strip[pad:-pad:8, :3], [10, 50, 90])
        if mid <= 72 and high-low <= 16:
            levels.append((mid, (high-low)/2.56))
    if len(levels) < 2:
        return None
    level, noise = sorted(levels)[1]
    return max(16, round(level + max(2, noise)))


def _edge_trace(stations, depths, vertical, reverse, extent, slope, confidence, rough):
    if reverse:
        depths = extent-depths
        slope = -slope
    points = np.column_stack((depths, stations) if vertical else (stations, depths))
    angle = float(np.degrees(np.arctan(slope))) * (1 if vertical else -1)
    return points, float(confidence), angle, rough


def _deepest_samples(stations, depths):
    """Decimate dense traces without losing narrow binding notches."""
    block = math.ceil(len(depths)/480)
    groups = np.arange(0, len(depths), block)
    return (stations[np.minimum(groups+block//2, len(stations)-1)],
            np.maximum.reduceat(depths, groups))


def sheet_edges(gray, backing):
    """Return four validated contours and whether the backing is dark."""
    short = min(gray.shape)
    strips = _inward_strips(gray)
    # A fitted light plane alone is insufficient. Check for a real shadow
    # outside the paper, relative to the measured backing noise.
    # Saturated white margins can be part of the paper. A dark printed
    # frame just inside them would otherwise masquerade as a shadow.
    smooth = backing is not None and 110 <= backing[2] < 250 and backing[1] <= 7
    ceiling = None if smooth or short < 800 else _dark_ceiling(strips)
    if not smooth and ceiling is None:
        return None
    scale = max(1., short/1600) if smooth else short/4400
    inset = (6 if smooth else 12)*scale
    traces, shadows = {}, {}
    for side in ('top', 'bottom', 'left', 'right'):
        strip = strips[side]
        vertical = side in ('left', 'right')
        reverse = side in ('right', 'bottom')
        pad = round(135*scale)
        span = pad, len(strip)-pad
        if vertical:
            # Once the feed edges are known, sample up to both corners.
            idx = -1 if reverse else 0
            span = (round(traces['top'][0][idx,1] + inset),
                    round(traces['bottom'][0][idx,1] - inset))
            if span[1]-span[0] < len(strip)*.6:
                return None
        if smooth:
            result = _shadow_edge(strip, vertical, reverse, scale, span, backing[1])
            if result is None:
                return None
            traces[side], shadows[side] = result
        else:
            trace = _contrast_edge(strip, vertical, reverse, scale, span, ceiling)
            if trace is None:
                return None
            traces[side] = trace

    if smooth:
        noise = backing[1]
        if (max(shadows['top'], shadows['bottom']) < max(35, 8*noise) or
                min(shadows['left'], shadows['right']) < max(10, 3*noise)):
            return None
        for side in ('left', 'right'):
            _rounded_corners(gray, traces, side, scale)
    else:
        if sum(c >= .4 for _,c,_,_ in traces.values()) < 2:
            return None
        if sum(c == 0 for _,c,_,_ in traces.values()) >= 2:
            raise ValueError('原图至少两侧缺少纸边，请手动调整或保留四周黑底重扫')
    return {s: traces[s] for s in SIDES}, not smooth


# --- Cast shadows ------------------------------------------------------------

def _paper_start(delta, first):
    """Locate the paper end of a blurred step, measured from the backing.

    A sharp step already lands on paper. For a blurred step follow the
    gradient through its peak and strong trailing flank. Search only the
    first few pixels so a nearby ink stroke cannot move the boundary.
    """
    rows = np.arange(len(first))
    cols = first[:, None] + np.arange(4)
    steps = delta[rows[:, None], np.minimum(cols, delta.shape[1]-1)]
    peak = np.argmax(np.abs(steps[:, :3]), axis=1)
    strength = steps[rows, peak]
    tail = steps[rows, peak+1] * np.sign(strength)
    end = peak + (tail >= np.maximum(5, .35*np.abs(strength)))
    return np.minimum(delta.shape[1], first+1+np.where(np.abs(strength) >= 7, end, 0))


def _notch_depths(strip, stations, traced, scale):
    """Follow smooth backing into narrow V-shaped gaps in a torn side.

    A wide sample across a gap includes paper on its flanks and stops too
    early. Inspect the rows separately near the coarse trace, stopping at
    texture, a sharp step, or a tone no longer consistent with gray backing.
    """
    rows = np.arange(stations[0],stations[-1]+1)
    guide = np.interp(rows,stations,traced)
    lo = max(0, int(guide.min()-12*scale))
    hi = min(strip.shape[1], int(guide.max()+12*scale))
    band = strip[rows[0]:rows[-1]+1,lo:hi].astype(np.float32)
    # Measure tone in each row separately. Averaging across rows would
    # blend the paper on both flanks into the tip.
    delta = np.diff(band)
    grain = cv2.blur(np.minimum(np.abs(delta),12.),(5,3))
    level = float(np.median(strip[rows,0]))
    rise = band[:,1:] - np.minimum.accumulate(band[:,:-1],axis=1)
    stop = ((grain>3.8) | (np.abs(delta)>10) | (rise>13) |
            (band[:,1:]<level-65) | (band[:,1:]>level+12))
    first = stop.argmax(axis=1)
    # Torn fibres can spread the transition across several pixels. Follow
    # the first change to the paper tone without crossing a contrast reversal.
    indices = first[:,None]+np.arange(1, max(4,round(3*scale))+1)
    window = band[np.arange(len(rows))[:,None],np.minimum(indices,band.shape[1]-1)]
    change = window-band[np.arange(len(rows)),first,None]
    sign = np.sign(change[np.arange(len(rows)),np.argmax(np.abs(change)>10,axis=1)])
    progress = change*sign[:,None]
    peak = np.maximum.accumulate(progress,axis=1)
    peak = np.where(np.maximum.accumulate(peak-progress,axis=1)>8,0,peak).max(axis=1)
    depth = lo+first+1+np.argmax(progress>=.85*peak[:,None],axis=1)
    depth = np.where(stop.any(axis=1) & (depth<guide+11*scale),depth,guide)
    depth = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(depth,1,mode='edge'),3),axis=1)
    return np.maximum(traced,np.maximum.reduceat(depth,stations-rows[0]))


def _shadow_edge(strip, vertical, reverse, scale, span, noise):
    """Sample from the exposed backing inward, in original pixel units."""
    length, depth = strip.shape
    # Locate the feed edges first. On the sides scan all the way up to
    # those edges, with narrow strips so a notch can't hide between samples.
    if vertical:
        start, end = span
        half = max(2,round(1.4*scale))
        step = max(1,round(scale))
        stations = np.arange(max(half,start), min(length-half,end), step)
        if len(stations) < 32:
            return None
    else:
        stations = np.linspace(.05*length,.95*length,240).round().astype(int)
        half = min(round(4*scale), int(.025*length))
    reach = round(.09*depth)
    band = strip[stations[:, None] + np.arange(-half, half+1), :reach].astype(np.float32)
    tone = band.mean(axis=1)
    # The shadow can be darker than the ink. It falls off smoothly and
    # retains the backing's low grain. Look for the first sharp step OR
    # sustained paper grain, even where print has the same tone as the bed.
    texture = band.std(axis=1)
    grain = cv2.blur(np.minimum(texture, 4.), (7, 1))
    delta = np.diff(tone)
    # On a dark, full-bleed page the falling flank of the shadow can
    # be steeper than the transition from its trough to the paper.
    backing = tone[:, :4].mean(axis=1)
    if vertical:
        hits = (np.abs(delta)>6) | (grain[:, 1:]>2.85)
    else:
        dark_step = (delta < -15) & (tone[:, :-1] > backing[:, None]-50)
        hits = (delta > 9) | dark_step | (grain[:, 1:] > 3)
        # The trailing edge may have no shadow and very little contrast.
        # Only retry when the ordinary step/texture test lacks support.
        # The opposite edge and both sides still have to show real shadows.
        if hits.any(axis=1).mean() < .65:
            weak = delta > max(3., 5*noise)
            sustained = cv2.blur(tone, (4, 1), anchor=(0, 0))[:, 1:] - tone[:, :-1]
            hits |= weak & (sustained > max(4., 6*noise))
    first = hits.argmax(axis=1)
    distance = _paper_start(delta, first)
    # A moving average confirms texture only after several paper pixels.
    # Walk back to its onset where the tones themselves have no clear step.
    rows = np.arange(len(first))
    near = np.maximum(0, first[:,None]+np.arange(-2,2))
    onset = texture[rows[:,None],near] > 2.8
    weak = np.abs(delta[rows,first]) < 6
    distance = np.where(weak & onset.any(axis=1), near[rows,onset.argmax(axis=1)], distance)
    found = hits.any(axis=1) & (distance > half)
    if found.mean() < .65:
        return None
    # Require exposed backing, then measure the shadow *outside* the edge.
    before = np.arange(reach) < distance[:, None]
    drop = backing - np.where(before, tone, 255).min(axis=1)
    shadow = float(np.median(drop[found]))
    points = np.column_stack((stations, distance))
    slope, intercept, confidence, residual = _robust_line(points[found], False, max(3, 2*scale))
    expected = stations*slope + intercept
    # A torn binding can vary by several times the line-fit tolerance.
    # Retain its contour, rejecting isolated detections well inside the art.
    good = found & (np.abs(distance-expected) <= (16 if vertical else 5)*scale)
    if good.mean() < .6:
        return None
    traced = np.interp(stations, stations[good], distance[good])
    traced = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(traced, 2, mode='edge'), 5), axis=1)
    if vertical:
        # A straight cut can disappear into same-tone ink for a few rows.
        # Smooth it over a wider interval. For a torn side retain the deepest
        # supported notch in each interval instead of averaging it away.
        lag = min(len(traced)//4, round(14*scale/step))
        rough_side = np.percentile(np.abs(traced[lag:]-traced[:-lag]),90) >= 1.3*scale
        if rough_side:
            traced = _notch_depths(strip,stations,traced,scale)
        else:
            radius = max(2,round(len(traced)*.012))
            traced = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(traced,radius,mode='edge'), 2*radius+1), axis=1)
        stations, traced = _deepest_samples(stations, traced)
    rough = float(np.percentile(residual, 90)-np.percentile(residual, 10))
    return _edge_trace(stations, traced, vertical, reverse, depth, slope,
                       confidence*found.mean(), rough), shadow


def _rounded_corners(gray, traces, side, scale):
    """Check the ends of a long edge for exposed backing.

    The main line fits deliberately omit the corners. Probe diagonally
    where their extensions meet, accepting a delayed paper step only if
    smooth backing continues inside that intersection.
    """
    vertical = traces[side][0]
    dx = 1 if side == 'left' else -1
    for feed,dy in [('top',1),('bottom',-1)]:
        horizontal = traces[feed][0]
        # A torn flap well outside the local crop cannot constrain this
        # corner. Start the diagonal on the supported side of nearby cuts.
        local = vertical[:30] if dy>0 else vertical[-30:]
        start = local[0 if dy>0 else -1]
        x = start[0]
        if traces[side][3] > traces['left' if side=='right' else 'right'][3]:
            x = dx*np.max(dx*local[:,0])
            if np.max(dx*(vertical[:,0]-x)-.005*np.abs(vertical[:,1]-start[1]))>4*scale:
                continue
        near = horizontal[:15] if dx>0 else horizontal[-15:]
        y = np.polyval(np.polyfit(near[:,0],near[:,1],1),x)
        steps = np.arange(-2,round(4*scale)+1)
        cross = np.arange(-1,2)[:,None]
        u = round(x)-(dx<0)+dx*(steps+cross)
        v = round(y)-(dy<0)+dy*(steps-cross)
        if u.min()<0 or v.min()<0 or u.max()>=gray.shape[1] or v.max()>=gray.shape[0]:
            continue
        profile = np.median(gray[v,u],axis=0)
        if np.ptp(profile[:4])>15:
            continue
        delta = np.diff(profile)
        hits = np.flatnonzero(np.abs(delta)>=12)
        if not len(hits) or hits[0]<3:
            continue
        # On white corners there may be a second step from the shadow
        # to the gray backing before the probe finally reaches the paper.
        end = _paper_start(delta[None,:], hits[:1])[0]
        backing = float(np.median(gray[:4,round(x)]))
        white = np.flatnonzero(profile>backing+18)
        if len(white) and white[0]>end and profile[end]<=backing+5:
            end = white[0]
        elif abs(profile[end]-profile[2]) < 28:
            continue
        corner = [[round(x)+dx*steps[end], round(y)+dy*steps[end]]]
        for key,sign in [(side,dy),(feed,dx)]:
            points,*stats = traces[key]
            points = np.vstack([corner,points] if sign>0 else [points,corner])
            traces[key] = (points,*stats)


# --- Narrow dark margins -----------------------------------------------------

def _contrast_edge(strip, vertical, reverse, scale, span, ceiling):
    """Follow the first rise off the black backing, even on full-bleed ink."""
    depth = strip.shape[1]
    reach = round(160*scale)
    start, stop = span
    step = max(1, round(2*scale))
    stations = np.arange(start, stop, step)
    # Average along the edge only. The reflection at the front of a black
    # printed region can be just one pixel wide.
    tone = cv2.blur(strip[:, :reach], (1, max(3, round(7*scale))))[stations]
    hits = tone >= ceiling + 13
    first = hits.argmax(axis=1)
    rows = np.arange(len(stations))
    # A small halo can precede the actual step by a pixel or two.
    delta = np.diff(tone.astype(np.float32),axis=1)
    near = np.clip(first[:,None]+np.arange(-1,2),0,reach-2)
    slopes = delta[rows[:,None],near]
    best = slopes.argmax(axis=1)
    distance = np.where((first>0) & (slopes.max(axis=1)>16),
                        near[rows,best]+1, first).astype(float)
    found = hits.any(axis=1)
    # Dark print can already be present at the canvas edge. Do not
    # mistake a later change within the artwork for the start of paper.
    if np.mean(tone[:,0] >= ceiling + 6) > .9:
        distance.fill(0)
        found[:] = True
    if found.mean() < .65:
        return None
    slope, intercept, confidence, residual = _robust_line(
        np.column_stack((stations[found],distance[found])), False, max(2.,4*scale))
    expected = slope*stations+intercept
    # Solid black art can hide the first reflection. Interpolate such gaps
    # along a straight edge, without erasing real tears on a ragged edge.
    rough = float(np.percentile(residual,90)-np.percentile(residual,10))
    # A bowed outer edge can have the same line-fit error as a punched
    # binding. Only the latter changes abruptly over short distances.
    lag = max(1, round(25*scale/step))
    jumps = np.abs(distance[lag:] - distance[:-lag])
    torn = vertical and np.percentile(jumps, 85) >= max(2., 3*scale)
    if vertical:
        # Look through loose flaps at binding holes. A second transition
        # only counts after a sustained return to the black backing.
        width = max(3,round(6*scale))
        dark = cv2.blur(tone,(width,1)) <= ceiling
        depth_index = np.arange(reach)
        behind = dark & (depth_index > first[:,None]) & (
            depth_index < first[:,None]+round(42*scale))
        last = np.where(behind,depth_index,-1).max(axis=1)
        rise = (tone >= ceiling + 19) & (depth_index > last[:,None])
        next_edge = rise.argmax(axis=1)
        hole = (last >= 0) & (next_edge > first) & (next_edge-last < 16*scale)
        if torn or hole.mean() > .08:
            torn = True
            distance[hole] = next_edge[hole]
    tolerance = max(3., (70 if torn else 6)*scale)
    good = found & (np.abs(distance-expected) <= tolerance)
    if good.mean() < .65 or np.median(distance[good]) > 110*scale or abs(slope) > .035:
        return None
    traced = np.interp(stations,stations[good],distance[good])
    # Suppress JPEG specks and loose fibres. Retain the deepest supported
    # point in each interval so narrow binding notches survive decimation.
    traced = cv2.medianBlur(traced.astype(np.float32)[:,None], 5).ravel()
    stations, traced = _deepest_samples(stations, traced)
    if np.mean(traced == 0) > .1:
        confidence = 0.
    elif torn:
        confidence = min(confidence, .55)
    return _edge_trace(stations, traced, vertical, reverse, depth, slope,
                       confidence*found.mean(), rough)


# --- top rim ---------------------------------------------------------------

def top_rows(blur, left, right, threshold, level, noise, factor):
    """Hook before thresholding a dark-backed scan: (blur, rim, scan_start)."""
    return _top_rim_correction(blur, left, right, threshold, level, noise, factor)


# --- ruler -----------------------------------------------------------------

def fixed_width_top_band(smoothed, background, noise, factor):
    """Hook for fixed-width scans on a light backing: (smoothed, rim).

    Remove scanner-wide ruler/groove illumination from the coarse copy. A
    narrow outer-background band distinguishes it from real page ink.
    """
    rim = 1
    sh, sw = smoothed.shape
    band = max(12, round(sh*.035)); outer = max(3, sw//100)
    outside = np.median(smoothed[:band, -outer:], axis=1)
    expected = np.median(background[:band, -outer:], axis=1)
    ruler = outside-expected > max(30., noise*8)
    changes = np.diff(np.r_[False, ruler, False].astype(np.int8))
    runs = [(a, b) for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
            if a < band and b-a < sh*.02]
    if runs:
        smoothed[:band] -= (outside-expected)[:, None]
        rim = max(1, round(max(b for a, b in runs)*factor)+8)
    return smoothed, rim


def fixed_width_frame(gray, region, right, margin, left, x0, level, bg):
    """Hook for fixed-width scans on a dark backing: (region, frame_end).

    A scanner ruler can touch the tilted page, so row components alone do not
    separate it. Identify it in the exposed bed to the right of the page.
    """
    h, w = gray.shape
    outside_x = min(w-3, right+max(12, margin//3))
    band_height = max(24, round(h*.035))
    outside_rows = np.median(gray[:band_height, outside_x:], axis=1)
    ruler = outside_rows > level+max(30., 8*float(np.median(np.abs(bg-level))))
    changes = np.diff(np.r_[False, ruler, False].astype(np.int8))
    runs = [(start, end) for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
            if start < h*.02 and end-start < h*.02]
    frame_end = 0
    if runs:
        # Cancel the shared scanner-row brightness pattern, including the dark
        # groove beneath the bright ruler. Blanking a horizontal band would
        # erase real paper corners where a tilted page overlaps that band.
        region[:band_height] = np.clip(region[:band_height].astype(np.float32)
                                       - outside_rows[:, None]+level, 0, 255).astype(np.uint8)
        for start, end in runs:
            region[max(0, start-4):min(h, end+4)] = round(level)
            frame_end = max(frame_end, end+8)
        region[:, :max(0, left-x0)] = round(level)
    return region, frame_end


# --- hidden print ----------------------------------------------------------

def after_batch(paths, pages, cancel=None):
    """Hook after a whole batch has been analyzed."""
    expected = typical_height(pages)
    return [recover_hidden_print(path, page, expected, cancel) for path, page in zip(paths, pages)]


def after_single_page(path, page, batch_pages):
    """Hook after one page is re-analyzed, checked against the rest of its batch."""
    return recover_hidden_print(path, page, typical_height(batch_pages))


TEXTURE_WINDOW=15


def _bed_texture(gray, page):
    """Typical row-wise grain of the exposed backing beside the page.

    Only sides with a reliable edge are used (in fixed-width mode the inner
    side is the neighbouring page, not backing). Returns None when there is
    no usable strip or the backing is too smooth to tell apart from ink.
    """
    h,w=gray.shape
    y0,y1=int(h*.25),int(h*.75)
    strips=[]
    if page.confidence['left']>=.6:
        left=int(np.median(np.asarray(page.edges['left'])[:,0]))-30
        if left>=2*TEXTURE_WINDOW+10:
            strips.append(gray[y0:y1,left-2*TEXTURE_WINDOW:left])
    if page.confidence['right']>=.6:
        right=int(np.median(np.asarray(page.edges['right'])[:,0]))+30
        if w-right>=2*TEXTURE_WINDOW+10:
            strips.append(gray[y0:y1,right:right+2*TEXTURE_WINDOW])
    if not strips:
        return None
    grain=float(np.median([np.median(s.astype(np.float32).std(axis=1)) for s in strips]))
    return grain if grain>=4 else None


def _extend_hidden_edge(gray, side, points, bed_grain, limit=1):
    """Move an edge outward across dark print that matches the bed's tone.

    Brightness cannot separate a dark printed band at the page edge from the
    scanner bed, but texture can: flat ink is smooth, the bed is grainy. If
    the strip just outside the traced edge is clearly smoother than the bed
    at most stations, and the bed's grain starts at a consistent distance,
    the real paper edge is there. Returns (points, shift) or None.
    """
    h,w=gray.shape
    vertical=side in ('left','right')
    outward=-1 if side in ('left','top') else 1
    length=w if vertical else h
    reach=max(60,int((h if not vertical else w)*.04))
    half=TEXTURE_WINDOW
    shifts=[]; inner=[]
    for x,y in np.asarray(points)[::3]:
        along=int(round(y if vertical else x)); edge=int(round(x if vertical else y))
        if along-half<0 or along+half>(h if vertical else w):
            continue
        start=edge+outward*2
        stop=start+outward*reach
        stop=min(max(stop,max(limit,0)),length-1) if outward<0 else min(stop,length-1)
        if (stop-start)*outward<2*half:
            continue
        positions=np.arange(start,stop,outward)
        block=(gray[along-half:along+half,positions] if vertical
               else gray[positions,along-half:along+half])
        grain=block.astype(np.float32).std(axis=0 if vertical else 1)
        # Median over ~15 px rejects single lines of print or bed specks.
        grain=np.median(np.lib.stride_tricks.sliding_window_view(
            np.pad(grain,7,mode='edge'),15),axis=1)
        inner.append(float(np.median(grain[:12])))
        found=np.flatnonzero(grain>=.7*bed_grain)
        shifts.append(int(found[0])+2 if len(found) else -1)
    if len(shifts)<8:
        return None
    shifts=np.asarray(shifts); inner=np.asarray(inner)
    hidden=(shifts>8)&(inner<.6*bed_grain)
    if hidden.mean()<.6:
        return None
    shift=float(np.median(shifts[hidden]))
    spread=float(np.percentile(shifts[hidden],75)-np.percentile(shifts[hidden],25))
    if spread>max(10.,shift*.25):
        return None
    moved=np.asarray(points,dtype=float).copy()
    moved[:,0 if vertical else 1]+=outward*shift
    return moved,shift


HIDDEN_PRINT_TOLERANCE=12


def page_height(page):
    return (float(np.median(np.asarray(page.edges['bottom'])[:,1]))
            -float(np.median(np.asarray(page.edges['top'])[:,1])))


def typical_height(pages):
    """Robust typical paper height of a batch, or None if too few pages."""
    heights=np.array([page_height(p) for p in pages
                      if min(p.confidence['top'],p.confidence['bottom'])>=.6])
    if len(heights)<4:
        return None
    center=float(np.median(heights))
    spread=max(4.,1.4826*float(np.median(np.abs(heights-center))))
    inliers=heights[np.abs(heights-center)<=3*spread]
    return float(np.median(inliers)) if len(inliers)>=3 else None


def recover_hidden_print(path, page, expected_height, cancel=None):
    """Hidden print, verified against the batch.

    Only a page clearly shorter than the batch's typical height is examined.
    A texture-based extension of its top, bottom or both is accepted only if
    it brings the page to the typical height, so a smooth pressure board or
    other non-print region beside the page cannot pull an edge outward.
    """
    if expected_height is None or page.feeder:
        return page
    height=page_height(page)
    if height>=expected_height-HIDDEN_PRINT_TOLERANCE:
        return page
    check_cancel(cancel)
    with Image.open(path) as image:
        gray=np.asarray(image.convert('L'))
    if gray.shape!=(page.height,page.width):
        return page
    grain=_bed_texture(gray,page)
    if grain is None:
        return page
    found={}
    for side in ('top','bottom'):
        extended=_extend_hidden_edge(gray,side,page.edges[side],grain)
        if extended is not None:
            found[side]=extended
    best=None
    for sides in (('top',),('bottom',),('top','bottom')):
        if not all(side in found for side in sides):
            continue
        gained=sum(found[side][1] for side in sides)
        error=abs(height+gained-expected_height)
        if error<=HIDDEN_PRINT_TOLERANCE and (best is None or error<best[0]):
            best=(error,sides)
    if best is None:
        return page
    edges=dict(page.edges)
    warnings=list(page.warnings)
    for side in best[1]:
        points,shift=found[side]
        edges[side]=points.tolist()
        warnings.append(f"{SIDE_LABELS[side]}边外侧为与背景同色的深色印刷，已按纹理外推约 {shift:.0f}px（与整批高度一致）")
    return replace(page,edges=edges,warnings=warnings)


# --- top rim helpers -------------------------------------------------------

def _top_rim_correction(blur, left, right, threshold, level, noise, factor):
    """Top rim: a bright rim along the top of the scanner bed,
    often followed by a dark groove.

    The rim's row-wise excess, measured on the exposed bed beside the page,
    is removed before thresholding so neither it nor its blurred tail becomes
    the top edge (paper overlapping the rim stays brighter than the bed).
    Returns the corrected blur, the lowest row the top trace may use, and the
    row from which the first-step top search starts (below any groove).
    """
    sh,sw=blur.shape
    left_space=max(2,left//2)
    right_space=min(sw-2,right+(sw-right)//2)
    band=max(12,sh//40)
    outside=np.median(np.column_stack((blur[:band,:left_space],
                                     blur[:band,right_space:])),axis=1)
    bright=outside>threshold
    rim_rows=int(np.argmin(bright)) if not bright.all() else band
    if rim_rows:
        # Include the blurred falling edge until the bed returns to its level.
        settle=np.flatnonzero(outside[rim_rows:]<=level+max(6.,noise*3))
        rim_rows=min(band,rim_rows+(int(settle[0]) if len(settle) else band))
        blur=blur.copy()
        blur[:rim_rows]-=np.clip(outside[:rim_rows]-level,0,None)[:,None]
    # The full-resolution trace may still search into the rim's falling edge:
    # the physical paper can begin before the background strip becomes dark.
    rim = max(1,round(rim_rows*factor)-round(6*factor)) if rim_rows else 1
    # The groove's rise back to the bed level must not be taken as the paper
    # edge: the top search starts once the bed has settled at its brightness.
    scan_start = rim
    if rim_rows and rim_rows < band:
        bed = float(np.median(outside[rim_rows:]))
        near = np.abs(outside[rim_rows:]-bed) <= max(6., noise*3)
        # A short run: the falling rim edge crosses the bed level briefly on
        # its way into the groove.
        run = 3
        settled = (np.flatnonzero(np.convolve(near, np.ones(run), 'valid') == run)
                   if len(near) >= run else np.flatnonzero(near))
        if len(settled):
            scan_start = max(rim, round((rim_rows+int(settled[0]))*factor))
    return blur, rim, scan_start
