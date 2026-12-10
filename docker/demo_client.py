#!/usr/bin/env python3
"""Headless query driver for corridor_navigation (replication helper).

Replaces the RViz "2D Pose Estimate" / "2D Goal Pose" clicks: samples random start/goal
poses inside the corridor graph returned by /get_graph, publishes /initialpose and
/goal_pose, and evaluates the trajectory published on /rosbot2pro/planned_path:
success, planner-reported planning time (from /rosout), client-side latency, path length,
heading change / curvature (smoothness), clearance against the occupancy grid and end-pose error.
Prints one '[client] ...' line per query and a summary line; exit code 0 if any query succeeded.
"""
import math
import random
import re
import statistics
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Path
from rcl_interfaces.msg import Log
from std_msgs.msg import Empty
from corridor_navigation_interfaces.srv import GetGraph

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def yaw_to_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class DemoClient(Node):
    def __init__(self):
        super().__init__('corridor_demo_client')
        self.declare_parameter('queries', 10)
        self.declare_parameter('seed', 0)
        self.declare_parameter('map_name', 'map')
        self.declare_parameter('robot_radius', 0.17)
        self.declare_parameter('min_dist', 2.0)
        self.declare_parameter('timeout', 30.0)
        self.declare_parameter("margin", 0.45)
        self.nq = self.get_parameter('queries').value
        self.rng = random.Random(self.get_parameter('seed').value)
        self.map_name = self.get_parameter('map_name').value
        self.robot_r = self.get_parameter('robot_radius').value
        self.min_dist = self.get_parameter('min_dist').value
        self.timeout = self.get_parameter('timeout').value
        self.margin = self.get_parameter("margin").value

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.map = None
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(Path, '/rosbot2pro/planned_path', self.on_path, 10)
        self.create_subscription(Log, '/rosout', self.on_log, 100)
        self.create_subscription(Empty, '/floorplan_updated', self.on_fp, 10)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.cli = self.create_client(GetGraph, '/get_graph')

        self.floorplan_updated = False
        self.planner_graph_ready = False
        self.path = None
        self.events = []
        self.gen_log = []

    # ---------------- callbacks
    def on_map(self, msg):
        self.map = msg

    def on_fp(self, _):
        self.floorplan_updated = True

    def on_path(self, msg):
        self.path = msg

    def on_log(self, msg):
        if msg.name == 'corridor_planner':
            m = re.search(r'Transition graph built with (\d+) nodes', msg.msg)
            if m and int(m.group(1)) > 0:
                self.planner_graph_ready = True
                self.gen_log.append(msg.msg)
            self.events.append(msg.msg)
        elif msg.name == 'corridor_generator' and 'Publishing' in msg.msg:
            self.gen_log.append(msg.msg)

    # ---------------- helpers
    def spin_until(self, cond, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return True
        return cond()

    def clearance_map(self):
        m = self.map
        g = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        free = (g == 0).astype(np.uint8)
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * m.info.resolution
        return dist

    def clearance_at(self, dist, x, y):
        m = self.map.info
        j = int((x - m.origin.position.x) / m.resolution)
        i = int((y - m.origin.position.y) / m.resolution)
        if 0 <= i < m.height and 0 <= j < m.width:
            return float(dist[i, j])
        return 0.0

    def sample_pose(self, corridors, dist, margin):
        for _ in range(50):
            c = self.rng.choice(corridors)
            hw = c.width / 2.0 - margin
            hh = c.height / 2.0 - margin
            if hw <= 0 or hh <= 0:
                continue
            u = self.rng.uniform(-hw, hw)
            v = self.rng.uniform(-hh, hh)
            x = c.center_x + u * math.cos(c.yaw) - v * math.sin(c.yaw)
            y = c.center_y + u * math.sin(c.yaw) + v * math.cos(c.yaw)
            if self.clearance_at(dist, x, y) >= self.robot_r + 0.05:
                yaw = self.rng.uniform(-math.pi, math.pi)
                return x, y, yaw, c.id
        return None

    # ---------------- main
    def run(self):
        log = self.get_logger()
        if not self.spin_until(lambda: self.map is not None, 60.0):
            print('[client] ERROR: no /map received', flush=True)
            return 2
        if not self.cli.wait_for_service(timeout_sec=60.0):
            print('[client] ERROR: /get_graph not available', flush=True)
            return 2
        # wait until generator has processed the map and planner has built its transition graph
        self.spin_until(lambda: self.floorplan_updated and self.planner_graph_ready, 120.0)
        fut = self.cli.call_async(GetGraph.Request())
        self.spin_until(lambda: fut.done(), 30.0)
        graph = fut.result().graph if fut.done() else None
        if graph is None or len(graph.nodes) == 0:
            print(f'[client] ERROR: empty corridor graph (floorplan_updated={self.floorplan_updated}, '
                  f'planner_ready={self.planner_graph_ready})', flush=True)
            return 2
        for line in self.gen_log:
            print(f'[client] node-log: {line}', flush=True)
        print(f'[client] map={self.map_name} {self.map.info.width}x{self.map.info.height} '
              f'res={self.map.info.resolution} corridors={len(graph.nodes)} edges={len(graph.edges)}',
              flush=True)
        dist = self.clearance_map()
        corridors = list(graph.nodes)

        results = []
        for q in range(self.nq):
            s = g = None
            for k in range(400):
                # prefer poses well inside a corridor; narrow corridors fall back to a 0.3 m margin
                mg = self.margin if k < 200 else min(self.margin, 0.30)
                s = self.sample_pose(corridors, dist, mg)
                g = self.sample_pose(corridors, dist, mg)
                if s and g and math.dist(s[:2], g[:2]) >= self.min_dist:
                    break
                s = g = None
            if not (s and g):
                print(f'[client] q{q}: could not sample start/goal', flush=True)
                continue
            self.path = None
            self.events = []
            ip = PoseWithCovarianceStamped()
            ip.header.frame_id = 'map'
            ip.pose.pose.position.x, ip.pose.pose.position.y = s[0], s[1]
            (ip.pose.pose.orientation.x, ip.pose.pose.orientation.y,
             ip.pose.pose.orientation.z, ip.pose.pose.orientation.w) = yaw_to_quat(s[2])
            self.init_pub.publish(ip)
            self.spin_until(lambda: any('Initial point set' in e for e in self.events), 5.0)
            gp = PoseStamped()
            gp.header.frame_id = 'map'
            gp.pose.position.x, gp.pose.position.y = g[0], g[1]
            (gp.pose.orientation.x, gp.pose.orientation.y,
             gp.pose.orientation.z, gp.pose.orientation.w) = yaw_to_quat(g[2])
            t0 = time.perf_counter()
            self.goal_pub.publish(gp)

            def finished():
                return (self.path is not None and any(
                    ('Total planning time' in e) or ('Direct path' in e) for e in self.events)) or any(
                    ('No valid' in e) or ('not inside any corridor' in e) or ('Cannot plan' in e)
                    for e in self.events)
            self.spin_until(finished, self.timeout)
            # give the trailing 'Total planning time' log a moment
            self.spin_until(lambda: any('Total planning time' in e for e in self.events), 0.5)
            latency = (time.perf_counter() - t0) * 1000.0

            plan_ms = None
            ncorr = None
            for e in self.events:
                m = re.search(r'Total planning time: ([\d.]+) ms', e)
                if m:
                    plan_ms = float(m.group(1))
                m = re.search(r'Corridor count: (\d+)', e)
                if m:
                    ncorr = int(m.group(1))
                if 'Direct path' in e:
                    ncorr = 1
            warn = [e for e in self.events if ('No valid' in e or 'not inside' in e)]
            r = dict(q=q, ok=False, plan_ms=plan_ms, lat=latency, ncorr=ncorr,
                     euclid=math.dist(s[:2], g[:2]))
            if self.path is not None and len(self.path.poses) > 1:
                P = np.array([[p.pose.position.x, p.pose.position.y,
                               2 * math.atan2(p.pose.orientation.z, p.pose.orientation.w)]
                              for p in self.path.poses])
                seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
                length = float(seg.sum())
                dth = np.abs((np.diff(P[:, 2]) + np.pi) % (2 * np.pi) - np.pi)
                total_turn = float(dth.sum())
                moving = seg > 1e-4
                curv = dth[moving] / seg[moving] if moving.any() else np.array([0.0])
                clear = np.array([self.clearance_at(dist, x, y) for x, y in P[:, :2]])
                min_clear = float(clear.min())
                end_err = math.dist(P[-1, :2], g[:2])
                start_err = math.dist(P[0, :2], s[:2])
                r.update(ok=end_err < 0.10 and start_err < 0.10, length=length,
                         turn_deg=math.degrees(total_turn),
                         max_curv=float(np.percentile(curv, 99)) if curv.size else 0.0,
                         min_clear=min_clear, collision=bool(min_clear <= 0.0),
                         n=len(P), start_err=start_err, end_err=end_err)
                print(f'[client] q{q}: OK={r["ok"]} start=({s[0]:.2f},{s[1]:.2f}) goal=({g[0]:.2f},{g[1]:.2f}) '
                      f'euclid={r["euclid"]:.2f} m corridors={ncorr} plan_time={plan_ms} ms '
                      f'latency={latency:.0f} ms len={length:.2f} m turn={r["turn_deg"]:.0f} deg '
                      f'p99_curv={r["max_curv"]:.2f} 1/m min_clear={min_clear:.3f} m '
                      f'end_err={end_err:.3f} m poses={len(P)}', flush=True)
            else:
                print(f'[client] q{q}: FAIL start=({s[0]:.2f},{s[1]:.2f}) goal=({g[0]:.2f},{g[1]:.2f}) '
                      f'euclid={r["euclid"]:.2f} m plan_time={plan_ms} warn={warn[:2]}', flush=True)
            results.append(r)
            time.sleep(0.2)

        ok = [r for r in results if r['ok']]
        coll = [r for r in ok if r.get('collision')]
        pts = [r['plan_ms'] for r in ok if r['plan_ms'] is not None]
        lens = [r['length'] for r in ok]
        ratio = [r['length'] / r['euclid'] for r in ok]
        print(f'[client] SUMMARY map={self.map_name} success={len(ok)}/{len(results)} '
              f'collisions={len(coll)} '
              f'plan_time_ms={statistics.mean(pts) if pts else float("nan"):.1f}'
              f'+-{statistics.pstdev(pts) if pts else float("nan"):.1f} '
              f'path_len_m={statistics.mean(lens) if lens else float("nan"):.2f} '
              f'len/euclid={statistics.mean(ratio) if ratio else float("nan"):.2f} '
              f'min_clear_m={min([r["min_clear"] for r in ok]) if ok else float("nan"):.3f}', flush=True)
        return 0 if ok else 1


def main():
    rclpy.init()
    node = DemoClient()
    try:
        rc = node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(rc)


if __name__ == '__main__':
    main()
