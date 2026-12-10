# corridor_navigation (ICRA 2026) — rectangular-corridor decomposition + analytical
# non-holonomic motion planner, ROS 2 Jazzy, headless (no RViz), CPU only.
#
# Build:
#   docker build --progress=plain -t osrr/alexglzg__corridor_navigation:demo .
#
# Default run = full headless demo (docker/run_demo.sh):
#   1. offline corridor-generation benchmark on all 24 bundled maps (paper Table I)
#   2. ROS 2 pipeline per map: nav2 map_server -> corridor_generator_node -> planner_node,
#      driven by docker/demo_client.py (random start/goal queries via /initialpose,/goal_pose,
#      reads /rosbot2pro/planned_path, checks it against the occupancy grid)
#   3. colcon test (upstream flake8/pep257/copyright tests; informational)
#   prints "[demo] RESULT: PASS|FAIL"
#
#   docker run --rm --name osrr_corridor -e ROS_DOMAIN_ID=139 osrr/alexglzg__corridor_navigation:demo
#
# PASS = bench OK on >=90% of maps and >=50% of planning queries return a valid trajectory.
# Options (env): DEMO_MAPS="small_rooms/room_map_8 large_rooms/map_1"  QUERIES=15  SEED=0  RUN_TESTS=0
# Other entry points:
#   docker run --rm osrr/alexglzg__corridor_navigation:demo python3 /ws/src/corridor_navigation/docker/bench_corridor_gen.py
#   docker run --rm -it -e ROS_DOMAIN_ID=139 osrr/alexglzg__corridor_navigation:demo bash
#
# kappa-motion-planner (external dependency, no releases) is pinned to the tip of its
# `paper-version` branch (44a749e, 2026-09-04). The commit contemporaneous with this repo's HEAD
# (7e898f6, 2026-05-19) also imports, but crashes on most queries (UnboundLocalError /
# NoneType in circle choice); main (ef04ea4) is worse. Override with --build-arg KAPPA_REF=<ref>.

ARG ROS_DISTRO=jazzy
FROM ros:${ROS_DISTRO}-ros-base

ARG KAPPA_REF=44a749e
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3-pip python3-numpy python3-scipy python3-shapely python3-networkx \
        python3-opencv python3-matplotlib python3-yaml python3-sympy python3-pytest \
        ros-${ROS_DISTRO}-nav2-map-server ros-${ROS_DISTRO}-nav2-lifecycle-manager \
        ros-${ROS_DISTRO}-tf-transformations ros-${ROS_DISTRO}-visualization-msgs \
        ros-${ROS_DISTRO}-ament-copyright ros-${ROS_DISTRO}-ament-flake8 ros-${ROS_DISTRO}-ament-pep257 \
        ros-${ROS_DISTRO}-ament-lint-auto ros-${ROS_DISTRO}-ament-lint-common \
        python3-transforms3d python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

# kappa_planner (pure Python); --no-deps: numpy/scipy/matplotlib/sympy/yaml come from apt
RUN git clone https://github.com/soniadesantis/kappa-motion-planner.git /opt/kappa \
    && cd /opt/kappa && git checkout ${KAPPA_REF} \
    && python3 -m pip install --no-deps /opt/kappa \
    && python3 -c "import kappa_planner; print('kappa_planner OK')"

COPY . /ws/src/corridor_navigation
WORKDIR /ws
RUN . /opt/ros/${ROS_DISTRO}/setup.sh \
    && colcon build --event-handlers console_direct+ \
    && chmod +x /ws/src/corridor_navigation/docker/*.sh /ws/src/corridor_navigation/docker/*.py

ENTRYPOINT ["/ws/src/corridor_navigation/docker/entrypoint.sh"]
CMD ["/ws/src/corridor_navigation/docker/run_demo.sh"]
