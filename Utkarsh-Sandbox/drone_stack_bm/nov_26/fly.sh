#!/bin/bash
# pause logloader during flights (it shares the PX4 USB link)
systemctl --user stop logloader
trap "systemctl --user start logloader" EXIT
python3 -u fly_test.py "$@"
