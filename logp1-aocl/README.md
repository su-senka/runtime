# logp1-aocl: LogP1 prototypes for runtime#127508

Standalone (net11.0, System.Numerics.Tensors 11.0.1 from NuGet). It doesn't touch the runtime clone.
Measured 2026-12-19 on an Apple M4, macOS 27.2.1, .NET 11.0.0, arm64. Vector128 (AdvSimd) only, with FMA.
**No x64 / Vector256 / Vector512 numbers**, and no timing on x64.

```
dotnet build -c Release
dotnet bin/Release/net11.0/LogP1Aocl.dll specials          # special values, scalar-vs-span bit equality
dotnet bin/Release/net11.0/LogP1Aocl.dll timing results    # results/timing.csv
# ULP: ../tensor-ulp compiles Log1pAocl.cs in (functions LogP1Proto = v2, LogP1ProtoV1 = v1)
cd ../tensor-ulp && dotnet build -c Release
dotnet bin/Release/net11.0/TensorUlp.dll float results-logp1-proto 0 LogP1Proto
dotnet bin/Release/net11.0/TensorUlp.dll double-dump results-logp1-proto 256 LogP1Proto
../.venv/bin/python analyze_double.py results-logp1-proto LogP1Proto
cd ../logp1-aocl && python3 binade_table.py ../tensor-ulp/results-p1m1 ../tensor-ulp/results-logp1-proto ../tensor-ulp/results-logp1-proto-v1 > binade-table.md
```

## What's in `Log1pAocl.cs`

AOCL source: amd/aocl-libm-ose, `src/optimized/log1p.c`, `log1pf.c`, `log1p_data.h`. Read on branch `aocl-5.3`
(the link tannergooding gave on #132329); the three files are byte-identical on `aocl-5.2.1`. `aocl-5.2.1` and
`aocl-5.3` are branches, not tags. Newer branches `aocl-5.3.2` and `aocl-6.0` exist and weren't checked.

- **AoclScalar.Log1p / Log1pf**: line-by-line ports of the scalar C, same constants and branch structure. No
  FMA contraction (RyuJIT doesn't contract; the AOCL build may). Two paths: |x| in [-0.0606, 0.0645] uses
  `u = x/(x+2)` and a 4-term polynomial (D1..D4), no table; everything else uses a 65-entry lead/tail table.
  log1pf is the same algorithm in double.
- **Every AOCL vector log1p is table-driven too.** `src/optimized/vec/vrda_log1p.c` just loops over scalar
  `log1p`. `vrsa_log1pf.c` calls `vrs4_log1pf`, which exists only as assembly (`src/isa/avx2/gas/vrs4_log1pf_fma3.S`)
  and does per-lane loads from `.L__ln_lead_64_table` / `.L__ln_tail_64_table`. Same for `vrd2_log1p_fma3.S`.
  So under the #123611 rule (no lookup tables in vector ports, gathers kill the speedup) there's no AOCL log1p to
  port as-is for Vector64-512.
- **TableFree v1**: no table. Reuses the `vrd2_log` reduction and degree-20 polynomial already in
  `VectorMath.LogDouble` (log1p(r) for r in [-1/3, 1/3)). For |x| < 1/3 it uses r = x directly, so 1 + x is never
  rounded. Elsewhere u = 1 + x with the fdlibm correction c = rounding error of u, plus c/u.
- **TableFree v2** (`TableFree.Log1p`): v1 plus the AOCL near-zero branch above, selected per lane.
- float vector: widen to double, run the double kernel, narrow.

## Results

`binade-table.md` (max / p99 ulp by abs(x) binade, both signs merged). Summary:

| | float max (all 2^32) | double max (812k stratified, mpmath) | double p99 |
|---|---|---|---|
| current scalar `T.LogP1` | 1.7e7 (0 for abs(x) < 2^-24) | 9.0e15 (0 for abs(x) < 2^-53) | 8.9e15 |
| current `TensorPrimitives.LogP1` | 1.7e7 | 9.0e15 | 8.9e15 |
| AOCL scalar port | 0.5 | 0.553 | 0.486 |
| table-free v1 | 0.5 | 2.52 | 0.491 |
| table-free v2 | 0.5 | 2.52 (at x = 0.352) | 0.487 |

- float 0.5 is the harness floor: the float reference is double libm (see ../tensor-ulp/README.md).
- double table-free v2 is <= 0.5 ulp for abs(x) < 2^-5, but 1.3-2.5 ulp for 0.06 < abs(x) < 2. That's the
  vrd2_log polynomial's own accuracy, the same class as `Vector128.Log` today (2.15 ulp max in ../tensor-ulp).
  Getting it to AOCL-scalar accuracy without a table needs a new polynomial (Sollya), i.e. not a pure port.
- Special values (`specials`): +-0 sign kept, -1 -> -inf, x < -1 and -inf -> NaN, +inf -> +inf, NaN -> NaN,
  subnormals and abs(x) < 2^-53 -> x. All OK for both prototypes, double and float. Current code returns +0 for -0
  and 0 for every tiny/subnormal input. NaN results are the default `double.NaN` (0xFFF8...), current returns
  0x7FF8... for x < -1; not checked against what the runtime tests expect.

## Timing (`results/timing.csv`)

Stopwatch, best of 15 runs x 200 reps over 4096 elements, ns per element. Not BenchmarkDotNet, M4 only.

| | double, current | double, prototype | float, current | float, prototype |
|---|---|---|---|---|
| scalar loop: `T.LogP1` vs AOCL port | 3.0-3.5 | 2.2-3.0 | 1.7-2.3 | 2.2-3.0 |
| span: `TensorPrimitives.LogP1` vs table-free v2 | 1.4 | 2.7-3.7 | 0.5-1.0 | 2.9-4.3 |

The table-free vector path is untuned: two divides per lane (c/u and the near-zero x/(x+2), both always
computed), a naive span driver, and float goes through two double kernels per 4 lanes. Expect it to be slower than
the current `Log(x + 1)` anyway, since it does strictly more work.
