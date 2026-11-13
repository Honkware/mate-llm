# loom

`loom` is a Mojo-backed quantization and fine-tuning library for large language models. It implements CPTC-TQIR trellis weight quantization (2 to 4 bits per weight), zero-materialization Trellis-QLoRA training with fused PyTorch autograd ops, 3-bit IsoQuant KV caching, and role-based MoE compression.

## Install and build

Requires Python 3.11+ and the Mojo 1.2+ compiler on `PATH` or inside the active virtual environment.

```bash
pip install -e ".[hf,dev]"
mojo build --emit shared-lib -O3 -I mojo mojo/abi.mojo -o loom/libloom.so
pytest
```

## License

Apache-2.0. See `LICENSE`.
