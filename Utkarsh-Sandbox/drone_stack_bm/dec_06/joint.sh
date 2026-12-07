#!/usr/bin/env bash
# Fly both drones from one terminal (run on drone A, from the code folder).
# Left pane = A (local), right pane = B (ssh). Keystrokes go to BOTH panes.
#   Ctrl-b S        toggle "type to both" on/off (shown bottom right)
#   Ctrl-b <arrow>  switch pane when typing to one
#   Ctrl-b d        detach (flights keep running); reattach: tmux attach -t joint
# Usage: ./joint.sh hover
# B runs the SAME code folder as A (same path under ~), so pull on B first.
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${HERE#$HOME/}
B=${DRONE_B:-jetson@droneb.local}
S=joint
tmux kill-session -t $S 2>/dev/null
tmux new-session -d -s $S -n fly "cd ~/$DIR && ./fly.sh $*; exec bash"
tmux split-window -h -t $S:fly "ssh -t $B 'cd ~/$DIR && ./fly.sh $*; exec bash'"
tmux set-window-option -t $S:fly synchronize-panes on
tmux set-option -t $S status-right "type-to-both: #{?synchronize-panes,ON,OFF} $DIR "
tmux bind-key S set-window-option synchronize-panes
tmux attach -t $S
