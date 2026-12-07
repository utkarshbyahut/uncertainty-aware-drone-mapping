#!/bin/bash
# One drone: ./fly.sh <test> [args]   (both drones: ./joint.sh <test>)
# pause logloader during flights (it shares the PX4 USB link)
systemctl --user stop logloader
trap "systemctl --user start logloader" EXIT
"$(dirname "$0")/run" fly_test "$@"
