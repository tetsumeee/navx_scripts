#!/usr/bin/env python3
"""
WARDEN demo bringup - everything for a hands-off demo, in one launch:
  * turtlebot3_node  (motors, OpenCR /dev/ttyACM0)   -- no lidar driver (CP2102 clash)
  * joy_node         (gamepad -> /joy)
  * warden_host.py   (ESP32 + camera + drive + dashboard on :8000)

Nodes are set to respawn, so if a process dies on a transient (e.g. a serial port
not ready for an instant at boot), it restarts itself instead of staying dead.
start_warden.sh already waits for the USB devices before this launch runs.
"""

import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

WARDEN_DIR = '/home/kiwi/navx_scripts/warden'


def generate_launch_description():
    bringup_share = get_package_share_directory('turtlebot3_bringup')
    param_file = os.path.join(bringup_share, 'param', 'humble', 'burger.yaml')

    motors = Node(
        package='turtlebot3_node',
        executable='turtlebot3_ros',
        arguments=['-i', '/dev/ttyACM0'],
        parameters=[param_file, {'namespace': ''}],
        output='screen',
        respawn=True,
        respawn_delay=3.0,
    )

    joy = Node(
        package='joy',
        executable='joy_node',
        output='screen',
        respawn=True,
        respawn_delay=3.0,
    )

    warden = ExecuteProcess(
        cmd=[os.path.join(WARDEN_DIR, 'env/bin/python3'),
             os.path.join(WARDEN_DIR, 'warden_host.py')],
        cwd=WARDEN_DIR,
        output='screen',
        respawn=True,
        respawn_delay=3.0,
    )

    # Give the OpenCR serial link a moment before joy + warden come up.
    return LaunchDescription([motors, TimerAction(period=5.0, actions=[joy, warden])])
