#!/usr/bin/env bash
E=$HOME/miniconda3/envs/xiaoxun; export PATH="$E/bin:$PATH" PYTHONNOUSERSITE=1 LD_LIBRARY_PATH="$E/lib"; unset PYTHONPATH
cd "$(dirname "$0")/.."; exec nice -n 5 "$E/bin/python" -u video/compose.py "$@"
