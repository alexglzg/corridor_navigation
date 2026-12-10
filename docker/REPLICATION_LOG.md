---
venue: ICRA
year: 2026
repo: alexglzg__corridor_navigation
url: https://github.com/alexglzg/corridor_navigation
commit: bd12420
paper: Fast Motion Planning for Non-Holonomic Mobile Robots via a Rectangular Corridor Representation of Structured Environments
languages: Python
ros: ROS 2 Jazzy
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/demo.launch.py, docker/demo_client.py, docker/bench_corridor_gen.py, docker/entrypoint.sh
base_image: ros:jazzy-ros-base
gpu_required: "no"
data: bundled (8 small_rooms, 12 large_rooms HouseExpo, 5 testmaps occupancy maps)
demo: offline corridor-generation benchmark on all 25 bundled maps + headless ROS 2 pipeline (map_server -> corridor_generator_node -> planner_node) on 8 maps with 15 random start/goal pose queries each, trajectories checked against the map; colcon test
run_command: docker build --progress=plain -t osrr/alexglzg__corridor_navigation:demo . && docker run --rm --name osrr_corridor -e ROS_DOMAIN_ID=139 osrr/alexglzg__corridor_navigation:demo
result: success
result_detail: "corridor gen 24/25 maps (large 15-27 rects, 100 ms; paper 11-27, 169 ms); 70/120 random queries planned, 0 collisions, planning 21.7/25.1/26.3 ms short/medium/long (paper 19.2/22.2/26.7); 42% queries fail in kappa planner (narrow doors); colcon lint 7/13 fail (reviewer: 42% of random queries failed in the external kappa planner; the paper reports no success rate, so this is noted, not counted against it)"
fixes: kappa-motion-planner (external, no releases) pinned to paper-version branch 44a749e because the commit contemporaneous with repo HEAD (7e898f6) crashes on most queries; headless launch without RViz; RViz 2D pose/goal clicks replaced by a query client (/initialpose, /goal_pose, /rosout parsing)
image_size: 2.2 GB
build_minutes: 3
work_minutes: 60
date: "2026-12-05"
---

## Summary

The four ROS 2 Python/interface packages build with colcon on ROS 2 Jazzy in Docker (CPU only). The
corridor generator works on all bundled maps and reproduces the paper's Table I (rectangle counts and
generation times in the same range). The full online pipeline (nav2 map_server -> corridor_generator_node
-> planner_node + external `kappa_planner` analytical planner) runs headless; a query client replaces the
RViz pose/goal tools. Planner-reported planning times (21.7 / 25.1 / 26.3 ms for paths < 10 m, 10-25 m,
> 25 m) closely match Table III (19.2 / 22.2 / 26.7 ms). All returned trajectories are collision-free with
respect to the occupancy grid and respect the unicycle curvature limit (omega_max / v_max = 4 m^-1).
However, about 42% of random start/goal queries fail inside the kappa analytical planner ("No valid
trajectory found."), concentrated in maps with narrow doorways; the paper does not report a success rate.

## Repository

- `corridor_navigation_interfaces` (msg Corridor/Edge/Graph, srv GetGraph), `corridor_gen`
  (`corridor_generator_node`, LineMap decomposition), `corridor_planner` (`planner_node`, transition graph +
  kappa analytical planner), `corridor_bringup` (launch files with RViz, maps, Nav2 comparison params).
- External dependency `kappa-motion-planner` (github.com/soniadesantis/kappa-motion-planner), cloned by hand per
  README, no tags matching the paper; HEAD of corridor_navigation is 2026-05-19, kappa has evolved through 2026-11.
- Only tests: ament flake8 / pep257 / copyright templates.
- No Dockerfile upstream. Not a neural-network repo.

## Steps

1. Read README, launch files, nodes. `full_system.launch.py` starts RViz and waits for "2D Pose Estimate" /
   "2D Goal Pose" clicks; the planner logs `Total planning time` and publishes `/rosbot2pro/planned_path`.
2. Dockerfile on `ros:jazzy-ros-base`: apt nav2_map_server, nav2_lifecycle_manager, tf_transformations,
   numpy/scipy/shapely/networkx/opencv/matplotlib/sympy; kappa installed with `pip --no-deps` at a pinned ref;
   `colcon build`. Built first time without errors (~3 min).
3. `docker/bench_corridor_gen.py`: reproduces map_server's trinary conversion and the node's image construction
   and times `LineMap.process()` on all 25 bundled maps.
4. `docker/demo.launch.py` (full_system without RViz + client, shutdown on client exit) and
   `docker/demo_client.py` (samples start/goal poses inside corridors from `/get_graph` with random headings,
   publishes `/initialpose` and `/goal_pose`, reads `/rosout` and `/rosbot2pro/planned_path`, computes length,
   heading change, curvature, clearance via distance transform on `/map`, end-pose error).
5. First full run with kappa 7e898f6 (the commit of 2026-05-19, same day as repo HEAD): 24/60 queries OK.
   Patched a throwaway container to log the swallowed exception (`except:` in `execute_motion_planning`):
   `UnboundLocalError: cannot access local variable 'left_wall_int'` (collision_avoidance.py) and
   `TypeError: 'NoneType' object is not iterable` (intermediate_circles_choice.py) - kappa bugs.
6. Tried kappa `paper-version` branch (44a749e, 2026-09-04) and `main` (ef04ea4): on room_map_6 9/10 vs 2/10
   OK; pinned 44a749e. Remaining failures are mostly explicit planner limits:
   `Corridor widths are too small for the vehicle to make the turn. Minimum required width: 0.363`,
   `distance between the corner point and the intersection point is too small ... 0.34`,
   `Start pose is not inside the first shrunken corridor`, plus some planner_node/kappa mismatches
   (`Invalid edge pair: (0, 2)`, `IndexError` in check_start_and_end_poses).
7. Sampler margin raised to 0.45 m from corridor edges (fallback 0.3 m for narrow corridors) so that start/goal
   are inside the planner's shrunken corridors; 8 maps x 15 queries.
8. Observed nondeterminism in LineMap (set iteration over objects hashed by id): large_rooms/map_6 gives 14 or
   15 rectangles and occasionally raises `StopIteration` (happened in 2 of 3 full runs, not in 10 direct runs);
   bench pass threshold set to >= 90% of maps. Also the corridor order in `/get_graph` changes between runs, so
   query sampling is not exactly reproducible even with a fixed seed.

## Result

```
[bench] large_rooms  maps_ok=11/12 avg_px=4.22M rects=15-27 (avg 21.0) time=99.8 +- 40.0 ms
[bench] small_rooms  maps_ok=8/8 avg_px=0.21M rects=5-17 (avg 11.4) time=12.5 +- 4.2 ms
[bench] testmaps     maps_ok=5/5 avg_px=0.83M rects=3-11 (avg 6.6) time=21.3 +- 10.5 ms
[bench] ALL          maps_ok=24/25 avg_px=2.18M rects=3-27 (avg 14.8) time=54.4 +- 50.2 ms
[client] q1: OK=True start=(9.34,12.23) goal=(3.76,7.15) euclid=7.55 m corridors=4 plan_time=28.0 ms latency=87 ms len=8.13 m turn=270 deg p99_curv=4.02 1/m min_clear=0.210 m end_err=0.000 m poses=158
[demo] SUMMARY map=small_rooms/room_map_8 success=9/15 collisions=0 plan_time_ms=11.9+-4.9 path_len_m=4.68 len/euclid=1.37 min_clear_m=0.204
[demo] SUMMARY map=small_rooms/room_map_3 success=8/15 collisions=0 plan_time_ms=11.0+-1.8 path_len_m=5.31 len/euclid=1.49 min_clear_m=0.200
[demo] SUMMARY map=small_rooms/room_map_6 success=12/15 collisions=0 plan_time_ms=31.4+-8.3 path_len_m=3.98 len/euclid=1.33 min_clear_m=0.200
[demo] SUMMARY map=small_rooms/room_map_9 success=0/15 collisions=0 plan_time_ms=nan+-nan ...
[demo] SUMMARY map=large_rooms/map_1 success=14/15 collisions=0 plan_time_ms=34.1+-7.0 path_len_m=8.94 len/euclid=1.73 min_clear_m=0.204
[demo] SUMMARY map=large_rooms/map_7 success=13/15 collisions=0 plan_time_ms=19.6+-8.5 path_len_m=9.39 len/euclid=1.35 min_clear_m=0.196
[demo] SUMMARY map=large_rooms/map_2 success=2/15 collisions=0 plan_time_ms=21.0+-3.0 path_len_m=17.98 len/euclid=1.08 min_clear_m=0.224
[demo] SUMMARY map=large_rooms/map_18 success=12/15 collisions=0 plan_time_ms=21.7+-3.3 path_len_m=20.03 len/euclid=1.56 min_clear_m=0.210
[demo] queries: 70/120 successful, 0 with path cells in collision; planner-reported planning time 23.0 +- 10.6 ms (n=70)
[demo] test: Summary: 13 tests, 0 errors, 7 failures, 3 skipped   (flake8 x3, pep257 x2, xmllint x2)
[demo] RESULT: PASS
```

Comparison with the paper:

| | paper | replication |
|---|---|---|
| Table I small maps: rects / time | 3-17 (10), 31 ms (12 maps) | 5-17 (11.4), 12.5 ms (8 bundled maps) |
| Table I large maps: px / rects / time | 3.9M, 11-27 (20), 169 ms | 4.2M, 15-27 (21), 100 ms |
| Table II 7.3M px map | 279 ms | map_18 7.31M px: 268 ms (first run) |
| Table III planning time short (<10 m) | 19.2 +- 9.2 ms | 21.7 +- 11.3 ms (n=46) |
| medium (10-25 m) | 22.2 +- 6.0 ms | 25.1 +- 9.3 ms (n=21) |
| long (>25 m) | 26.7 +- 4.1 ms | 26.3 +- 1.7 ms (n=3) |
| corridors per query | 2-16 | 2-14 |

Smoothness: trajectories consist of straight segments, arcs at the minimum turning radius (99th-percentile
curvature 4.0 m^-1 = omega_max/v_max) and turn-on-the-spot maneuvers; mean total heading change 320-510 deg
per query (random start/goal headings). Path length / straight-line distance 1.05-1.73. Minimum clearance
of any path pose >= 0.196 m (robot half-width 0.17 m); end-pose error <= 0.10 m (some trajectories stop
6-10 cm short of the goal).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/alexglzg__corridor_navigation.git
cd alexglzg__corridor_navigation
docker build --progress=plain -t osrr/alexglzg__corridor_navigation:demo .
docker run --rm --name osrr_corridor -e ROS_DOMAIN_ID=139 osrr/alexglzg__corridor_navigation:demo
# subsets / options
docker run --rm -e ROS_DOMAIN_ID=139 -e DEMO_MAPS="large_rooms/map_18" -e QUERIES=20 -e RUN_TESTS=0 osrr/alexglzg__corridor_navigation:demo
docker run --rm osrr/alexglzg__corridor_navigation:demo python3 /ws/src/corridor_navigation/docker/bench_corridor_gen.py
```
Full demo takes ~3 min on CPU.

## Limitations / notes

- **Reviewer note:** kept as success: corridor generation and planning times match the paper; 42% of the random planning queries failed inside the external kappa planner (mostly at narrow doorways), but the paper reports times only for successful queries and no success rate, so this neither confirms nor contradicts it. kappa was pinned to its paper-version branch (the release contemporary with the repo crashes).

- The planner depends on `kappa-motion-planner`, which has no release matching the paper. The version
  contemporaneous with this repo crashes on most queries; the `paper-version` branch (dated after the repo
  HEAD) was used. Results depend on that choice.
- 42% of random queries fail; `planner_node` swallows the exception (bare `except:`) and only logs "No valid
  trajectory found." Diagnosis shows mostly narrow passages (corridor too narrow after shrinking by the
  0.34 m vehicle footprint to turn), some start/goal poses outside shrunken corridors, and a few
  corridor-sequence inconsistencies. The paper reports times only for successful queries (100 queries, no
  success rate), so the failure rate can neither be confirmed nor contradicted. room_map_9 and large map_2
  fail almost always.
- No comparison against Nav2 planners was run (`nav2_comparison.launch.py` needs the full Nav2 stack and a
  manual benchmarking harness that is not in the repo).
- Corridor generation is slightly nondeterministic (+-1 rectangle, occasional `StopIteration` on
  large_rooms/map_6).
- Only 8 small-room maps are bundled (paper: 12). The paper's physical-robot experiment is not replicable.
- Upstream lint tests (flake8, pep257, xmllint) fail - style only.
- GPU not used (host GPU down; not needed).
