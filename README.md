# TensorPrimitives ULP sweeps

Experiments behind dotnet/runtime#127508 (LogP1) and the TensorPrimitives.Sigmoid underflow report. Not runtime code: two standalone console apps (net11.0, System.Numerics.Tensors 11.0.1 from NuGet).

- `tensor-ulp/`: the harness. Every float, plus stratified doubles against mpmath at 160 bits. Method, limits and the Sigmoid cutoff results are in its README.
- `logp1-aocl/`: AOCL `log1p`/`log1pf` scalar port and a table-free Vector128 variant, special-value checks, rough timing. Per-binade comparison in `logp1-aocl/binade-table.md`.

`tensor-ulp` compiles `../logp1-aocl/Log1pAocl.cs` in, so keep both folders side by side. The double analysis wants a venv with mpmath at `../.venv` relative to `tensor-ulp`. The `double-*.bin` sample dumps aren't checked in; `double-dump` regenerates them.

Everything was run on an Apple M4, macOS arm64, .NET 11.0.0. Only Vector128 is accelerated there, so there are no x64, Vector256 or Vector512 numbers.

The AOCL-derived code in `logp1-aocl/Log1pAocl.cs` is Copyright (C) 2008-2022 Advanced Micro Devices, Inc., BSD 3-Clause (amd/aocl-libm-ose).
