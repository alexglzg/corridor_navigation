#!/usr/bin/env python3
"""Offline corridor-generation benchmark (replication helper, cf. paper Table I).

For every bundled map (corridor_bringup/maps/*/*.yaml) it reproduces what
nav2_map_server + corridor_generator_node do: trinary occupancy conversion with the
yaml thresholds, then the same grey image the node builds, then LineMap.process().
Reports rectangles, graph edges and generation time per map and per category.
"""
import glob
import os
import statistics
import sys
import time

import cv2
import numpy as np
import yaml

from corridor_gen.core.linemap import LineMap

MAPS_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'corridor_bringup', 'maps')
CLEARANCE = float(os.environ.get('ROBOT_CLEARANCE', '0.3'))
REPEATS = int(os.environ.get('BENCH_REPEATS', '3'))


def occupancy_image(yaml_path):
    with open(yaml_path) as f:
        y = yaml.safe_load(f)
    img = cv2.imread(os.path.join(os.path.dirname(yaml_path), y['image']), cv2.IMREAD_GRAYSCALE)
    p = (255.0 - img) / 255.0 if not y.get('negate', 0) else img / 255.0
    occ = np.full(img.shape, -1, dtype=np.int8)
    occ[p > y['occupied_thresh']] = 100
    occ[p < y['free_thresh']] = 0
    # corridor_generator_node.map_callback (OccupancyGrid rows are bottom-up, then cv2.flip)
    image = np.zeros(img.shape, dtype=np.uint8)
    image[occ == -1] = 127
    image[occ == 0] = 255
    image[occ == 100] = 0
    return image, float(y['resolution'])


def main():
    rows = []
    for yml in sorted(glob.glob(os.path.join(MAPS_DIR, '*', '*.yaml'))):
        cat = os.path.basename(os.path.dirname(yml))
        name = os.path.splitext(os.path.basename(yml))[0]
        image, res = occupancy_image(yml)
        times = []
        ok = True
        err = ''
        for _ in range(REPEATS):
            try:
                lm = LineMap(image=image.copy(), threshold=250, debug=0,
                             resolution=res, robot_clearance=CLEARANCE)
                t0 = time.perf_counter()
                import contextlib
                import io
                with contextlib.redirect_stdout(io.StringIO()):
                    lm.process()
                times.append((time.perf_counter() - t0) * 1000.0)
            except Exception as e:  # noqa: BLE001
                ok = False
                err = repr(e)[:120]
                break
        if ok:
            nrect = len(list(lm.rectangles.nodes()))
            nedge = len(list(lm.rectangles.edges()))
            t = statistics.median(times)
        else:
            nrect = nedge = 0
            t = float('nan')
        h, w = image.shape
        rows.append((cat, name, w, h, nrect, nedge, t, ok, err))
        print(f'[bench] {cat:12s} {name:14s} {w:5d}x{h:<5d} px={w*h/1e6:5.2f}M '
              f'rects={nrect:3d} edges={nedge:3d} time={t:8.1f} ms {"OK" if ok and nrect > 0 else "FAIL " + err}',
              flush=True)

    print('[bench] ---- summary (median of %d runs per map, clearance %.2f m) ----' % (REPEATS, CLEARANCE))
    for cat in sorted({r[0] for r in rows}) + ['ALL']:
        sel = [r for r in rows if (cat == 'ALL' or r[0] == cat) and r[7] and r[4] > 0]
        tot = [r for r in rows if cat == 'ALL' or r[0] == cat]
        if not sel:
            print(f'[bench] {cat}: 0/{len(tot)} maps OK')
            continue
        ts = [r[6] for r in sel]
        rc = [r[4] for r in sel]
        px = [r[2] * r[3] for r in sel]
        print(f'[bench] {cat:12s} maps_ok={len(sel)}/{len(tot)} avg_px={statistics.mean(px)/1e6:.2f}M '
              f'rects={min(rc)}-{max(rc)} (avg {statistics.mean(rc):.1f}) '
              f'time={statistics.mean(ts):.1f} +- {statistics.pstdev(ts):.1f} ms')
    nok = sum(1 for r in rows if r[7] and r[4] > 0)
    print(f'[bench] BENCH_OK {nok}/{len(rows)}')
    # LineMap is not fully deterministic (set iteration order over objects): a map can
    # occasionally fail (StopIteration) or give +-1 rectangle; accept >= 90% of maps.
    return 0 if nok >= 0.9 * len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
