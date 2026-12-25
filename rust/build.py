"""Build the Rust kernels: static/kernels.wasm for the website, and a native library for local runs.

    rustup target add wasm32-unknown-unknown      (once)
    python rust/build.py
"""
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

# SIMD (several numbers per instruction) for the website: every current browser has it.
for target, flags in ((["--target", "wasm32-unknown-unknown"], "-C target-feature=+simd128"), ([], "")):
    subprocess.run(["cargo", "build", "--release", "--target-dir", str(HERE / "target"), *target], cwd=HERE, check=True,
                   env=dict(os.environ, RUSTFLAGS=flags))
shutil.copy(HERE / "target/wasm32-unknown-unknown/release/geomaker_kernels.wasm", HERE.parent / "static/kernels.wasm")
