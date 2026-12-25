"""Pure 4-seat neural self-play. Use jax_run (env and policy jitted on the device). c_torch (C env + PyTorch forward)
holds the network definition and is the slower side of the benchmark."""
