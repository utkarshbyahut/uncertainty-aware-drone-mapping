#!/usr/bin/env bash
# Fly both drones from one terminal (run on drone A).
# Left pane = A (local), right pane = B (ssh). Keystrokes go to BOTH panes.
#   Ctrl-b S        toggle "type to both" on/off (shown bottom right)
#   Ctrl-b <arrow>  switch pane when typing to one
#   Ctrl-b d        detach (flights keep running); reattach: tmux attach -t joint
# Usage: ./joint.sh hover
DIR=Utkarsh-Sandbox/drone_stack_bm/nov_26
B=${DRONE_B:-jetson@droneb.local}
S=joint
tmux kill-session -t $S 2>/dev/null
tmux new-session -d -s $S -n fly "cd ~/$DIR && ./fly.sh $*; exec bash"
tmux split-window -h -t $S:fly "ssh -t $B 'cd ~/$DIR && ./fly.sh $*; exec bash'"
tmux set-window-option -t $S:fly synchronize-panes on
tmux set-option -t $S status-right "type-to-both: #{?synchronize-panes,ON,OFF} "
tmux bind-key S set-window-option synchronize-panes
tmux attach -t $S
