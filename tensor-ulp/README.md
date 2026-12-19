# tensor-ulp: full-range ULP error of TensorPrimitives

Standalone console app (net11.0, `System.Numerics.Tensors` 11.0.1 from NuGet). It doesn't touch the runtime clone.

Measured 2026-12-19 on an Apple M4, macOS 27.2.1, .NET 11.0.0 runtime, arm64. Only Vector128 is accelerated here (AdvSimd), with FMA. **No x64 / Vector256 / Vector512 numbers.** See `results/env.json`.

```
dotnet build -c Release
dotnet bin/Release/net11.0/TensorUlp.dll float results              # all 2^32 floats, ~100 s for 5 functions
dotnet bin/Release/net11.0/TensorUlp.dll double-dump results 256    # stratified doubles -> results/double-*.bin
../.venv/bin/python analyze_double.py results                       # mpmath reference (160-bit), ~25 s
dotnet bin/Release/net11.0/TensorUlp.dll float results-p1m1 0 LogP1,ExpM1
dotnet bin/Release/net11.0/TensorUlp.dll float results-sigmoid-alt 0 Sigmoid,SigmoidAlt
dotnet bin/Release/net11.0/TensorUlp.dll probe results-probe        # spot values, results-probe/probe.txt
# Sigmoid cutoff variants (SigmoidCutM80 = cutoff -80), ~5 min for 6 functions:
dotnet bin/Release/net11.0/TensorUlp.dll float results-sigmoid-cutoff 0 Sigmoid,SigmoidCutM17,SigmoidCutM40,SigmoidCutM80,SigmoidCutM85,SigmoidCutM88
dotnet bin/Release/net11.0/TensorUlp.dll double-dump results-sigmoid-cutoff 256 Sigmoid,SigmoidCutM20,SigmoidCutM40,SigmoidCutM80
../.venv/bin/python analyze_double.py results-sigmoid-cutoff Sigmoid,SigmoidCutM20,SigmoidCutM40,SigmoidCutM80
# LogP1 prototypes from ../logp1-aocl (see that README): LogP1Proto (v2), LogP1ProtoV1
```

The venv is `python3 -m venv ../.venv && ../.venv/bin/pip install mpmath`.

## Method

- Error is `|actual - exact| / ulp(exact)`, where ulp is the spacing of the target format at exact's binade, with subnormal spacing below the normal range. A result counts as "special" when the exact value is NaN or overflows: then only NaN/inf agreement is checked.
- float: every bit pattern except NaNs. Reference is the same function in double (libm `exp`, `pow`, `log`; series below 2^-20 for LogP1/ExpM1). That's about 2^-29 float ULP from exact, which is plenty for float.
- double: 256 random mantissas per (sign, binade) over the range where the result is neither saturated nor trivially 1. The reference is mpmath at 160 bits.
- "scalar" is `float.Exp` etc. (the expected values the runtime tests use). For Sigmoid it's `1f / (1f + float.Exp(-x))`, the formula in the docs.
- Tables are stratified by input binade: `results*/float-strata.csv`, `results/double-strata.csv`.

## Results

float, exhaustive (`results/float-summary.csv`, `results-p1m1/float-summary.csv`):

| Function | TP max ulp | TP max in (-1, 1) | TP p99 | scalar max | notes |
|---|---|---|---|---|---|
| Exp | 2.27 | 2.27 | <=3 | 0.51 | `Exp(0f) = 1.0000001` |
| Exp2 | 69.6 | 2.29 | <=6 | 0.51 | error doubles per binade of x; `Exp2(3f) = 8.000001` |
| Exp10 | 85.8 | 4.21 | <=6 | 0.51 | `Exp10(38.531837f) = +inf`, exact 3.4028081E+38 |
| Log | 2.45 | 1.87 | <=0.75 | 0.56 | |
| Sigmoid | 2.1e6 | 2.63 | <=1.5 | (same formula) | returns 0 for x in [-103.97, -88.72], where the true value is subnormal |
| LogP1 | 1.7e7 | 1.7e7 | - | 1.7e7 | naive `Log(1 + x)`: >1 ulp for every x < 2^-10 or so, 0 below 2^-24 |
| ExpM1 | 8.5e37 | 8.5e37 | - | 1.7e7 | TP: `ExpM1(±0f) = 1.1920929E-07`, and the same for every abs(x) < ~1e-7 |

The Exp2/Exp10 numbers match those in runtime#136011 (86 / 70 ulps, one finite/infinite mismatch at 38.531837f). That's an independent reproduction on a different machine and runtime (.NET 11.0.0 + package 11.0.1, where they used .NET 10.0.12).

double, stratified sample vs mpmath (`results/double-summary.csv`):

| Function | TP max ulp | TP max in (-1, 1) | scalar max |
|---|---|---|---|
| Exp | 2.07 | 1.85 | 0.51 |
| Exp2 | 654 | 1.74 | 0.51 |
| Exp10 | 1014 | 3.66 | 0.62 |
| Log | 2.15 | 2.01 | 0.50 |
| Sigmoid | flush to 0 for x in [-745.13, -709.78] | 2.54 | |
| LogP1 / ExpM1 | 0 for abs(x) < 2^-53, catastrophic cancellation above | | same |

Exp2/Exp10 double match runtime#136058 (721 / 1092 ulps there, with 2^20 uniform samples).

Sigmoid candidate fix, float exhaustive (`results-sigmoid-alt/`): `e = Exp(-|x|)`, then `1/(1+e)` for x >= 0 and `e/(1+e)` otherwise. Max error is 3.64 ulp everywhere, with no flush to zero. The cost is a worse p99: <=3 ulp (1.5 before) and 6.2% of inputs above 1 ulp (1.8% before). This version wasn't vectorized or timed, only its arithmetic was checked.

Sigmoid cutoff variant (`results-sigmoid-cutoff/`, added 2026-12-19): `e = Exp(x < c ? x : -x)`, then `x < c ? e/(1+e) : 1/(1+e)`, i.e. one Exp and still one divide (`Select(x < c, e, 1) / (1 + e)`). For x >= c it's bit-identical to the current code.

| float, all 2^32 | max ulp | p99 | share > 1 ulp | share > 4 ulp |
|---|---|---|---|---|
| current | 2.1e6 (flush) | <=1.5 | 1.83% | 0.040% |
| c = -17 | 3.69 | <=1.5 | 1.78% | 0 |
| c = -40, -80, -85, -88 | 3.69 | <=1.5 | 1.79% | 0 |

- The 3.69 at x = -16.640148 is in the current formula (above every cutoff). It was hidden behind the flush before.
- In [-64, -17) a cutoff near -17 is slightly better (max 1.77 vs 2.75), since for x < -16.6 1 + e rounds to 1 and the result is just Exp(x). p99 is the same either way.
- double (35,840 stratified samples, mpmath): current max 3.3e14 (flush at -711.0), p99 1.63; c = -20 / -40 / -80 max 2.69 / 2.59 / 2.78, p99 1.54 / 1.58 / 1.55. Below the cutoff the per-binade max drops: for c = -80, x in [-1024, -64) gives 1.1-2.0 against 2.4-2.9 for the current formula outside the flush. With c = -20 or -40, [-64, -16) improves too (1.4-2.1). **Caveat:** `double-dump` draws all functions from one RNG, so each function gets a different sample set. Differences in (-1, 1), above every cutoff, are sampling noise.
- Not vectorized as real code, not timed.

## Limits

- arm64 Vector128 only. AVX2/AVX-512 paths are untested here.
- The float reference is double libm, not correctly rounded. Errors below about 0.51 ulp aren't meaningful.
- double-dump uses one RNG across the listed functions, so different functions (and different function lists) get different samples. Same function list in the same order -> same samples.
- p99 values are histogram bucket edges (0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, ...), not exact quantiles.
