#!/bin/bash
# Build the 20-shot TCV sample in the ptps_preprint working dir, up to the internal store
# Run from the repo root, on a PSFC machine with the DEFUSE and MEQ NFS.
# NOTE: Expects bootstrap_remote.sh to have set up the cluster, and configs/$USER.user.toml to hold its paths

MAX_NUM_SHOTS=20

uv run --frozen python -m transport_validation_datasets.cli tcv \
    /usr/local/mfe/ml_data_dump/TORAX/transport_validation_datasets/ptps_preprint/tcv \
    --ds_name tcv_sample$MAX_NUM_SHOTS \
    --max_num_shots $MAX_NUM_SHOTS \
    --stage all \
    --config "configs/orcd.toml,configs/$USER.user.toml"
