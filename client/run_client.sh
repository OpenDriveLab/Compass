#!/usr/bin/env bash
exec python3 "$(dirname "$0")/client.py" \
    --server ws://192.168.1.100:5811 \
    --instruction "Walk through the door and find the yellow chair." \
    --stages "Walk through the door." "Find the yellow chair."
