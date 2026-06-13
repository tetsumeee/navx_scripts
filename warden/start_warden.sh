#!/usr/bin/env bash
# Sources ROS + env, waits for the USB serial devices, then launches the WARDEN stack.
# systemd does NOT read ~/.bashrc, so everything must be set here.
source /opt/ros/humble/setup.bash
source /home/kiwi/turtlebot3_ws/install/setup.bash
export TURTLEBOT3_MODEL=burger
export ROS_DOMAIN_ID=30
export LDS_MODEL=LDS-02
export ROS_LOCALHOST_ONLY=1          # ROS works with no external network (field/demo)

# Boot-race fix: on a cold boot the USB devices take a few seconds to enumerate,
# and the service now starts before they exist. Wait for both, then let them settle
# (OpenCR and the ESP32 both reset on USB connect).
echo "[start_warden] waiting for /dev/ttyACM0 (OpenCR) and /dev/ttyUSB0 (ESP32)..."
for i in $(seq 1 30); do
    if [ -e /dev/ttyACM0 ] && [ -e /dev/ttyUSB0 ]; then
        echo "[start_warden] both serial devices present"
        break
    fi
    sleep 1
done
sleep 3                              # let the OpenCR/ESP32 USB-reset finish before opening

exec ros2 launch /home/kiwi/navx_scripts/warden/warden_demo.launch.py
