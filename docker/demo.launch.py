"""Headless version of corridor_bringup/full_system.launch.py (no RViz) + query driver.

ros2 launch /ws/src/corridor_navigation/docker/demo.launch.py map_yaml:=<yaml> queries:=10 seed:=0
The launch shuts down when demo_client.py exits.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    map_yaml = LaunchConfiguration('map_yaml')
    client = Node(
        executable=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo_client.py'),
        name='corridor_demo_client', output='screen',
        parameters=[{'queries': ParameterValue(LaunchConfiguration('queries'), value_type=int),
                     'seed': ParameterValue(LaunchConfiguration('seed'), value_type=int),
                     'map_name': LaunchConfiguration('map_name')}])
    return LaunchDescription([
        DeclareLaunchArgument('map_yaml'),
        DeclareLaunchArgument('map_name', default_value='map'),
        DeclareLaunchArgument('queries', default_value='10'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('robot_clearance', default_value='0.3'),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[{'yaml_filename': map_yaml}, {'frame_id': 'map'}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_map',
             parameters=[{'autostart': True}, {'node_names': ['map_server']}]),
        Node(package='corridor_gen', executable='corridor_generator_node', name='corridor_generator',
             output='screen',
             parameters=[{'robot_clearance': ParameterValue(LaunchConfiguration('robot_clearance'),
                                                           value_type=float)}]),
        Node(package='corridor_planner', executable='planner_node', name='corridor_planner',
             output='screen', parameters=[{'v_max': 0.5, 'omega_max': 2.0}]),
        client,
        RegisterEventHandler(OnProcessExit(target_action=client,
                                           on_exit=[EmitEvent(event=Shutdown(reason='client done'))])),
    ])
