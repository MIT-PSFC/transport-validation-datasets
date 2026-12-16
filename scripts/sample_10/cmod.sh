#!/bin/bash
# Build the C-Mod sample of the 10 shots in cmod_sample10.csv, over the whole of each shot
# Run from the repo root.
# NOTE: Expects bootstrap_remote.sh to have set up the cluster, and configs/$USER.user.toml to hold its paths

uv run --frozen python -m transport_validation_datasets.cli cmod \
    /usr/local/mfe/ml_data_dump/TORAX/transport_validation_datasets/ptps_preprint/cmod \
    --ds_name cmod_sample10 \
    --stage all \
    --config "configs/orcd.toml,configs/$USER.user.toml" \
    --shotlist_file scripts/sample_10/cmod_sample10.csv
