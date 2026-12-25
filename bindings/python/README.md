# CastForge Python SDK

Zero-dependency Python `ctypes` bindings for the CastForge MLIR / StableHLO compiler and
reference interpreter (`libcastforge`).

## Quick Start

```python
from castforge import CastForge, TargetConfig

cf = CastForge()
cfg = TargetConfig(arch="x86_64-avx2", tile_m=16, tile_n=16, tile_k=16)
c_code = cf.compile(mlir_source, target="c", pipeline="O2", config=cfg)
report = cf.inspect(mlir_source, pipeline="O2")
result = cf.run(mlir_source)
```

## Building a Local Wheel

```bash
cargo build -p castforge-capi --release
python3 -m pip wheel --no-build-isolation --no-deps bindings/python -w wheelhouse
python3 -m pip install wheelhouse/castforge-*.whl
```
