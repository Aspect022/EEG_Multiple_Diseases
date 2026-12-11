#!/usr/bin/env bash
# Superseded by run_everything.sh (the old script downloaded schizophrenia data
# from a PhysioNet slug that does not exist and only ran shape tests).
exec bash "$(dirname "$0")/run_everything.sh" "$@"
