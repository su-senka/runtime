// Full-range ULP error of TensorPrimitives Exp, Exp2, Exp10, Log, Sigmoid.
//
//   dotnet run -c Release -- float [outDir] [stepLog2]
//       Every float bit pattern (stepLog2 = 0) or every 2^stepLog2-th one. Reference: the same
//       function in double (libm), which is ~2^-29 float ULP away from exact: good enough to
//       measure float error.
//   dotnet run -c Release -- double-dump [outDir] [perStratum]
//       Stratified random doubles (perStratum per sign/exponent), written with the TensorPrimitives
//       and scalar results for analyze_double.py, which computes an mpmath reference.
//
// Error metric: |actual - exact| / ulp(exact), where ulp(exact) is the spacing of the target
// format at exact's binade (subnormal spacing below the normal range). Results where the
// exact value overflows, or either side is NaN, are counted separately as "special".

using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text;
using System.Text.Json;

static class Program
{
    public static string[] Funcs = ["Exp", "Exp2", "Exp10", "Log", "Sigmoid"];
    public static readonly string[] AllFuncs = ["Exp", "Exp2", "Exp10", "Log", "Sigmoid", "LogP1", "ExpM1"];

    // Column labels for the two result slots. Prototype functions reuse the slots for other implementations.
    public static (string tp, string sc) Impls(string f) => f switch
    {
        // ../logp1-aocl/Log1pAocl.cs: table-free Vector128 kernel (span) / exact port of scalar AOCL log1p(f)
        "LogP1Proto" => ("TableFree-Vector128", "AOCL-scalar-port"),       // v2: + AOCL near-zero branch
        "LogP1ProtoV1" => ("TableFree-V1-Vector128", "AOCL-scalar-port"), // v1: vrd2_log polynomial only
        _ when f.StartsWith("SigmoidCutM") => ("TensorPrimitives-cutoff", "scalar-cutoff"),
        _ => ("TensorPrimitives", "scalar"),
    };

    // Function whose reference values a prototype is measured against.
    public static string RefName(string f) => f.StartsWith("LogP1") ? "LogP1" : f.StartsWith("Sigmoid") ? "Sigmoid" : f;

    // Sigmoid underflow fix, cutoff variant: "SigmoidCutM80" means c = -80. For x >= c the current formula
    // 1 / (1 + Exp(-x)); for x < c, e = Exp(x) and e / (1 + e). One Exp call per element, as a vector select would do.
    public static double Cutoff(string f) => -double.Parse(f["SigmoidCutM".Length..], System.Globalization.CultureInfo.InvariantCulture);

    static void SigmoidCut(string f, ReadOnlySpan<float> x, Span<float> d)
    {
        float c = (float)Cutoff(f);
        var e = new float[x.Length];
        for (int i = 0; i < x.Length; i++) e[i] = x[i] < c ? x[i] : -x[i];
        TensorPrimitives.Exp(e, e);
        for (int i = 0; i < x.Length; i++) d[i] = x[i] < c ? e[i] / (1f + e[i]) : 1f / (1f + e[i]);
    }

    static void SigmoidCut(string f, ReadOnlySpan<double> x, Span<double> d)
    {
        double c = Cutoff(f);
        var e = new double[x.Length];
        for (int i = 0; i < x.Length; i++) e[i] = x[i] < c ? x[i] : -x[i];
        TensorPrimitives.Exp(e, e);
        for (int i = 0; i < x.Length; i++) d[i] = x[i] < c ? e[i] / (1d + e[i]) : 1d / (1d + e[i]);
    }

    // Bucket upper edges, in ULPs. Bucket i holds errors in (Edges[i-1], Edges[i]].
    public static readonly double[] Edges =
        [0.5, 0.5001, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 4096, 65536, 1 << 20, 1 << 24, double.PositiveInfinity];

    static int Main(string[] args)
    {
        string mode = args.Length > 0 ? args[0] : "float";
        string outDir = args.Length > 1 ? args[1] : "results";
        Directory.CreateDirectory(outDir);
        var env = new Dictionary<string, object>
        {
            ["runtime"] = RuntimeInformation.FrameworkDescription,
            ["arch"] = RuntimeInformation.ProcessArchitecture.ToString(),
            ["os"] = RuntimeInformation.OSDescription,
            ["tensorsAssembly"] = typeof(TensorPrimitives).Assembly.GetName().Version!.ToString(),
            ["tensorsInformationalVersion"] = typeof(TensorPrimitives).Assembly
                .GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
                .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion ?? "?",
            ["tensorsLocation"] = typeof(TensorPrimitives).Assembly.Location,
            ["Vector128.IsHardwareAccelerated"] = Vector128.IsHardwareAccelerated,
            ["Vector256.IsHardwareAccelerated"] = Vector256.IsHardwareAccelerated,
            ["Vector512.IsHardwareAccelerated"] = Vector512.IsHardwareAccelerated,
            ["Fma"] = System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported || System.Runtime.Intrinsics.X86.Fma.IsSupported,
        };
        File.WriteAllText(Path.Combine(outDir, "env.json"), JsonSerializer.Serialize(env, new JsonSerializerOptions { WriteIndented = true }));
        foreach (var kv in env) Console.WriteLine($"{kv.Key}: {kv.Value}");
        if (args.Length > 3) Funcs = args[3].Split(',');

        return mode switch
        {
            "float" => FloatSweep.Run(outDir, args.Length > 2 ? int.Parse(args[2]) : 0),
            "double-dump" => DoubleDump.Run(outDir, args.Length > 2 ? int.Parse(args[2]) : 256),
            "probe" => Probe(),
            _ => throw new ArgumentException(mode),
        };
    }

    // Spot values quoted in the drafts. Length 16 so the vector path runs.
    static int Probe()
    {
        float[] xs = [0f, -0f, 1e-10f, -1e-10f, 1e-7f, 1e-5f, 0.5f, 38.531837f, -95f, -100f, -103f, -88.8f, 3f, 1f, 2f, 10f];
        foreach (var f in AllFuncs)
        {
            var d = new float[xs.Length];
            Tp(f, xs, d);
            Console.WriteLine($"float {f}: " + string.Join("; ", xs.Select((x, i) => $"{x:R} -> TP {d[i]:R} / scalar {Scalar(f, x):R} / ref {Ref(f, x):R}")));
        }
        double[] xd = [0, -0d, 1e-17, 1e-10, -1e-10, 1e-5, 0.5, 1023, 1024, -720, -740, -745, 3, 1, 2, 300];
        foreach (var f in AllFuncs)
        {
            var d = new double[xd.Length];
            Tp(f, xd, d);
            Console.WriteLine($"double {f}: " + string.Join("; ", xd.Select((x, i) => $"{x:R} -> TP {d[i]:R} / scalar {Scalar(f, x):R}")));
        }
        return 0;
    }

    public static void Tp(string f, ReadOnlySpan<float> x, Span<float> d)
    {
        if (f.StartsWith("SigmoidCutM")) { SigmoidCut(f, x, d); return; }
        switch (f)
        {
            case "Exp": TensorPrimitives.Exp(x, d); break;
            case "Exp2": TensorPrimitives.Exp2(x, d); break;
            case "Exp10": TensorPrimitives.Exp10(x, d); break;
            case "Log": TensorPrimitives.Log(x, d); break;
            case "Sigmoid": TensorPrimitives.Sigmoid(x, d); break;
            case "LogP1": TensorPrimitives.LogP1(x, d); break;
            case "ExpM1": TensorPrimitives.ExpM1(x, d); break;
            case "SigmoidAlt": SigmoidAlt(x, d); break;
            case "LogP1Proto": TableFree.Log1p(x, d); break;
            case "LogP1ProtoV1": TableFree.Log1pV1(x, d); break;
        }
    }

    // Candidate fix for the Sigmoid underflow: e = Exp(-|x|), then 1/(1+e) for x >= 0 and e/(1+e) for x < 0.
    // Exp goes through TensorPrimitives (the same vector kernel); the combine is the same float arithmetic a
    // vector select would do.
    static void SigmoidAlt(ReadOnlySpan<float> x, Span<float> d)
    {
        var e = new float[x.Length];
        TensorPrimitives.Abs(x, e);
        TensorPrimitives.Negate(e, e);
        TensorPrimitives.Exp(e, e);
        for (int i = 0; i < x.Length; i++)
            d[i] = x[i] >= 0 ? 1f / (1f + e[i]) : e[i] / (1f + e[i]);
    }

    public static void Tp(string f, ReadOnlySpan<double> x, Span<double> d)
    {
        if (f.StartsWith("SigmoidCutM")) { SigmoidCut(f, x, d); return; }
        switch (f)
        {
            case "Exp": TensorPrimitives.Exp(x, d); break;
            case "Exp2": TensorPrimitives.Exp2(x, d); break;
            case "Exp10": TensorPrimitives.Exp10(x, d); break;
            case "Log": TensorPrimitives.Log(x, d); break;
            case "Sigmoid": TensorPrimitives.Sigmoid(x, d); break;
            case "LogP1": TensorPrimitives.LogP1(x, d); break;
            case "ExpM1": TensorPrimitives.ExpM1(x, d); break;
            case "LogP1Proto": TableFree.Log1p(x, d); break;
            case "LogP1ProtoV1": TableFree.Log1pV1(x, d); break;
        }
    }

    // Scalar counterpart: what the runtime's tests use as the expected value (T.Exp etc.).
    public static float Scalar(string f, float x) => f.StartsWith("SigmoidCutM")
        ? (x < (float)Cutoff(f) ? float.Exp(x) / (1f + float.Exp(x)) : 1f / (1f + float.Exp(-x)))
        : f switch
    {
        "Exp" => float.Exp(x),
        "Exp2" => float.Exp2(x),
        "Exp10" => float.Exp10(x),
        "Log" => float.Log(x),
        "Sigmoid" => 1f / (1f + float.Exp(-x)),
        "SigmoidAlt" => 1f / (1f + float.Exp(-x)),
        "LogP1" => float.LogP1(x),
        "ExpM1" => float.ExpM1(x),
        "LogP1Proto" or "LogP1ProtoV1" => AoclScalar.Log1pf(x),
        _ => throw new ArgumentException(f),
    };

    public static double Scalar(string f, double x) => f.StartsWith("SigmoidCutM")
        ? (x < Cutoff(f) ? double.Exp(x) / (1d + double.Exp(x)) : 1d / (1d + double.Exp(-x)))
        : f switch
    {
        "Exp" => double.Exp(x),
        "Exp2" => double.Exp2(x),
        "Exp10" => double.Exp10(x),
        "Log" => double.Log(x),
        "Sigmoid" => 1d / (1d + double.Exp(-x)),
        "LogP1" => double.LogP1(x),
        "ExpM1" => double.ExpM1(x),
        "LogP1Proto" or "LogP1ProtoV1" => AoclScalar.Log1p(x),
        _ => throw new ArgumentException(f),
    };

    // Double reference for float inputs.
    public static double Ref(string f, double x) => RefName(f) switch
    {
        "Exp" => Math.Exp(x),
        "Exp2" => Math.Pow(2, x),
        "Exp10" => Math.Pow(10, x),
        "Log" => Math.Log(x),
        "Sigmoid" or "SigmoidAlt" => 1d / (1d + Math.Exp(-x)),
        // For float x, 1 + x is exact in double once |x| >= 2^-29; below 2^-20 a 3-term series is
        // accurate to ~2^-60 relative, far below a float ULP.
        "LogP1" => Math.Abs(x) < 9.5367431640625E-07 /* 2^-20 */ ? x - x * x / 2 + x * x * x / 3 : Math.Log(1 + x),
        "ExpM1" => Math.Abs(x) < 9.5367431640625E-07 /* 2^-20 */ ? x + x * x / 2 + x * x * x / 6 : Math.Exp(x) - 1,
        _ => throw new ArgumentException(f),
    };
}

sealed class Stats
{
    // [stratum] where stratum = sign * 256 + biased exponent of the input
    public readonly long[] Count = new long[512];
    public readonly long[] Special = new long[512];      // NaN/overflow handled exactly, result correct
    public readonly long[] SpecialWrong = new long[512]; // NaN/inf/overflow mismatch
    public readonly double[] Max = new double[512];
    public readonly float[] ArgMax = new float[512];
    public readonly long[,] Hist = new long[512, Program.Edges.Length];
    public readonly List<string> WrongExamples = new();

    public void Merge(Stats o)
    {
        for (int s = 0; s < 512; s++)
        {
            Count[s] += o.Count[s]; Special[s] += o.Special[s]; SpecialWrong[s] += o.SpecialWrong[s];
            if (o.Max[s] > Max[s]) { Max[s] = o.Max[s]; ArgMax[s] = o.ArgMax[s]; }
            for (int b = 0; b < Program.Edges.Length; b++) Hist[s, b] += o.Hist[s, b];
        }
        foreach (var w in o.WrongExamples) if (WrongExamples.Count < 40) WrongExamples.Add(w);
    }
}

static class FloatSweep
{
    static double FloatUlp(double r)
    {
        double a = Math.Abs(r);
        if (a < 1.1754943508222875e-38) return Math.ScaleB(1, -149);
        int e = Math.ILogB(a);
        return Math.ScaleB(1, e - 23);
    }

    // Returns ULP error, or NaN when the pair is "special" (sets wrong if the special case is wrong).
    public static double Err(float actual, double exact, out bool special, out bool wrong)
    {
        special = false; wrong = false;
        if (double.IsNaN(exact)) { special = true; wrong = !float.IsNaN(actual); return double.NaN; }
        if (float.IsNaN(actual)) { special = true; wrong = true; return double.NaN; }
        // Overflow in float: correctly rounded result is +-inf when |exact| >= MaxValue + ulp/2.
        const double overflow = 3.4028235677973366e38; // float.MaxValue + 2^103
        if (Math.Abs(exact) >= overflow)
        {
            special = true;
            wrong = !(float.IsInfinity(actual) && Math.Sign(actual) == Math.Sign(exact));
            return double.NaN;
        }
        if (float.IsInfinity(actual)) { special = true; wrong = true; return double.NaN; }
        return Math.Abs(actual - exact) / FloatUlp(exact);
    }

    public static int Bucket(double err)
    {
        var e = Program.Edges;
        for (int i = 0; i < e.Length; i++) if (err <= e[i]) return i;
        return e.Length - 1;
    }

    public static int Run(string outDir, int stepLog2)
    {
        const int ChunkLog2 = 20;
        long total = 1L << 32;
        long step = 1L << stepLog2;
        int chunks = (int)(total >> ChunkLog2);
        var all = Program.Funcs.ToDictionary(f => f, f => (tp: new Stats(), sc: new Stats()));
        var sw = System.Diagnostics.Stopwatch.StartNew();
        object gate = new();
        int done = 0;

        Parallel.For(0, chunks, () => Program.Funcs.ToDictionary(f => f, f => (tp: new Stats(), sc: new Stats())), (c, _, local) =>
        {
            long start = (long)c << ChunkLog2;
            int n = (int)((1L << ChunkLog2) / step);
            var x = new float[n];
            var d = new float[n];
            for (int i = 0; i < n; i++) x[i] = BitConverter.UInt32BitsToSingle((uint)(start + i * step));
            foreach (var f in Program.Funcs)
            {
                Program.Tp(f, x, d);
                var (tp, sc) = local[f];
                for (int i = 0; i < n; i++)
                {
                    float xi = x[i];
                    if (float.IsNaN(xi)) continue; // NaN inputs: covered by the runtime's special-value tests
                    uint bits = BitConverter.SingleToUInt32Bits(xi);
                    int s = (int)(bits >> 31) * 256 + (int)((bits >> 23) & 0xFF);
                    double exact = Program.Ref(f, xi);
                    Record(tp, s, xi, d[i], exact, f);
                    Record(sc, s, xi, Program.Scalar(f, xi), exact, f);
                }
            }
            int k = Interlocked.Increment(ref done);
            if (k % 256 == 0) Console.WriteLine($"  {k}/{chunks} chunks, {sw.Elapsed.TotalSeconds:F0}s");
            return local;
        }, local =>
        {
            lock (gate)
                foreach (var f in Program.Funcs) { all[f].tp.Merge(local[f].tp); all[f].sc.Merge(local[f].sc); }
        });

        Console.WriteLine($"done in {sw.Elapsed.TotalSeconds:F0}s");
        Write(outDir, all, stepLog2);
        return 0;
    }

    static void Record(Stats st, int s, float x, float actual, double exact, string f)
    {
        st.Count[s]++;
        double e = Err(actual, exact, out bool special, out bool wrong);
        if (special)
        {
            if (wrong) { st.SpecialWrong[s]++; if (st.WrongExamples.Count < 40) st.WrongExamples.Add($"{f}({x:R}) = {actual:R}, exact {exact:R}"); }
            else st.Special[s]++;
            return;
        }
        st.Hist[s, Bucket(e)]++;
        if (e > st.Max[s]) { st.Max[s] = e; st.ArgMax[s] = x; }
    }

    static void Write(string outDir, Dictionary<string, (Stats tp, Stats sc)> all, int stepLog2)
    {
        var csv = new StringBuilder("impl,func,sign,exponent,count,special_ok,special_wrong,max_ulp,argmax,p99_ulp_le,p999_ulp_le,share_gt_1ulp,share_gt_4ulp\n");
        foreach (var f in Program.Funcs)
            foreach (var (impl, st) in new[] { (Program.Impls(f).tp, all[f].tp), (Program.Impls(f).sc, all[f].sc) })
            {
                for (int s = 0; s < 512; s++)
                {
                    if (st.Count[s] == 0) continue;
                    int sign = s / 256, be = s % 256;
                    int exp = be == 0 ? -127 : be - 127; // -127 marks subnormals/zero
                    var (p99, p999, gt1, gt4, n) = Quantiles(st, [s]);
                    csv.Append($"{impl},{f},{(sign == 1 ? "-" : "+")},{exp},{st.Count[s]},{st.Special[s]},{st.SpecialWrong[s]},{st.Max[s]:G6},{st.ArgMax[s]:R},{p99},{p999},{gt1:G4},{gt4:G4}\n");
                }
                foreach (var w in st.WrongExamples) Console.WriteLine($"  special mismatch [{impl}] {w}");
            }
        File.WriteAllText(Path.Combine(outDir, $"float-strata{(stepLog2 > 0 ? $"-step{stepLog2}" : "")}.csv"), csv.ToString());

        var summary = new StringBuilder("impl,func,inputs_finite_compared,special_ok,special_wrong,max_ulp,argmax,p99_ulp_le,p999_ulp_le,share_gt_1ulp,share_gt_4ulp,max_ulp_in_[-1;1)\n");
        foreach (var f in Program.Funcs)
            foreach (var (impl, st) in new[] { (Program.Impls(f).tp, all[f].tp), (Program.Impls(f).sc, all[f].sc) })
            {
                var strata = Enumerable.Range(0, 512).ToArray();
                var (p99, p999, gt1, gt4, n) = Quantiles(st, strata);
                int am = Enumerable.Range(0, 512).OrderByDescending(s => st.Max[s]).First();
                // [-1, 1): all exponents < 0 (biased < 127) of both signs, plus -1 itself
                double maxSmall = Enumerable.Range(0, 512).Where(s => (s % 256) < 127).Select(s => st.Max[s]).Max();
                summary.Append($"{impl},{f},{n},{st.Special.Sum()},{st.SpecialWrong.Sum()},{st.Max[am]:G6},{st.ArgMax[am]:R},{p99},{p999},{gt1:G4},{gt4:G4},{maxSmall:G6}\n");
            }
        string name = $"float-summary{(stepLog2 > 0 ? $"-step{stepLog2}" : "")}.csv";
        File.WriteAllText(Path.Combine(outDir, name), summary.ToString());
        Console.WriteLine(summary);
    }

    public static (string p99, string p999, double gt1, double gt4, long n) Quantiles(Stats st, int[] strata)
    {
        var e = Program.Edges;
        var h = new long[e.Length];
        foreach (int s in strata) for (int b = 0; b < e.Length; b++) h[b] += st.Hist[s, b];
        long n = h.Sum();
        if (n == 0) return ("", "", 0, 0, 0);
        string Q(double q)
        {
            long acc = 0;
            for (int b = 0; b < e.Length; b++) { acc += h[b]; if (acc >= q * n) return e[b].ToString("G6"); }
            return "inf";
        }
        long gt1 = 0, gt4 = 0;
        for (int b = 0; b < e.Length; b++) { if (b > Array.IndexOf(e, 1.0)) gt1 += h[b]; if (b > Array.IndexOf(e, 4.0)) gt4 += h[b]; }
        return (Q(0.99), Q(0.999), (double)gt1 / n, (double)gt4 / n, n);
    }
}

static class DoubleDump
{
    // Per function: the input exponent range where the result is neither trivially 1/0/inf
    // nor dominated by overflow, plus the input sign(s).
    static (int lo, int hi, int[] signs) Domain(string f) => f switch
    {
        "Exp" => (-60, 9, [0, 1]),
        "Exp2" => (-60, 10, [0, 1]),
        "Exp10" => (-60, 8, [0, 1]),
        "Log" => (-1074, 1023, [0]),
        "Sigmoid" => (-60, 9, [0, 1]),
        _ when f.StartsWith("SigmoidCutM") => (-60, 9, [0, 1]),
        "LogP1" or "LogP1Proto" or "LogP1ProtoV1" => (-1074, 1023, [0, 1]),
        "ExpM1" => (-1074, 9, [0, 1]),
        _ => throw new ArgumentException(f),
    };

    public static int Run(string outDir, int perStratum)
    {
        var rng = new Random(20261219);
        foreach (var f in Program.Funcs)
        {
            var (lo, hi, signs) = Domain(f);
            var xs = new List<double>();
            foreach (int sign in signs)
                for (int e = lo; e <= hi; e++)
                    for (int k = 0; k < perStratum; k++)
                    {
                        ulong mant = (ulong)rng.NextInt64() & ((1UL << 52) - 1);
                        double v = e < -1022
                            ? BitConverter.UInt64BitsToDouble(Math.Max(1UL, mant >> (-1022 - e))) // subnormal binades
                            : BitConverter.UInt64BitsToDouble(((ulong)(e + 1023) << 52) | mant);
                        if (f.StartsWith("LogP1") && sign == 1 && v >= 1) continue; // log1p(x) undefined for x <= -1
                        xs.Add(sign == 1 ? -v : v);
                    }
            var x = xs.ToArray();
            var tp = new double[x.Length];
            Program.Tp(f, x, tp);
            using var w = new BinaryWriter(File.Create(Path.Combine(outDir, $"double-{f}.bin")));
            for (int i = 0; i < x.Length; i++)
            {
                w.Write(x[i]); w.Write(tp[i]); w.Write(Program.Scalar(f, x[i]));
            }
            Console.WriteLine($"{f}: {x.Length} samples");
        }
        return 0;
    }
}
