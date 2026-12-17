#!/bin/bash
# Build the 20-shot C-Mod sample in the ptps_preprint working dir, every stage
# Run from the repo root.
# NOTE: Expects bootstrap_remote.sh to have set up the cluster, and configs/$USER.user.toml to hold its paths

MAX_NUM_SHOTS=20

uv run --frozen python -m transport_validation_datasets.cli cmod \
    /usr/local/mfe/ml_data_dump/TORAX/transport_validation_datasets/ptps_preprint/cmod \
    --ds_name cmod_sample$MAX_NUM_SHOTS \
    --max_num_shots $MAX_NUM_SHOTS \
    --stage all \
    --config "configs/orcd.toml,configs/$USER.user.toml"
