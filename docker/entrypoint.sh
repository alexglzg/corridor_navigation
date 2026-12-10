#!/bin/bash
set -e
source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash
source /ws/install/setup.bash
exec "$@"
