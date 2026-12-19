// logp1-aocl: special values and rough timing for the LogP1 prototypes in Log1pAocl.cs.
// ULP sweeps live in ../tensor-ulp (which compiles Log1pAocl.cs in): functions LogP1Aocl, LogP1TableFree.
//
//   dotnet run -c Release -- specials
//   dotnet run -c Release -- timing [results-dir]

using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

static class Program
{
    static int Main(string[] args)
    {
        string mode = args.Length > 0 ? args[0] : "specials";
        Console.WriteLine($"{RuntimeInformation.FrameworkDescription} {RuntimeInformation.ProcessArchitecture} {RuntimeInformation.OSDescription}; " +
                          $"V128 {Vector128.IsHardwareAccelerated} V256 {Vector256.IsHardwareAccelerated} V512 {Vector512.IsHardwareAccelerated}");
        return mode switch
        {
            "specials" => Specials(),
            "timing" => Timing(args.Length > 1 ? args[1] : null),
            _ => throw new ArgumentException(mode),
        };
    }

    static string Bits(double v) => $"{v:R} [0x{BitConverter.DoubleToUInt64Bits(v):X16}]";
    static string Bits(float v) => $"{v:R} [0x{BitConverter.SingleToUInt32Bits(v):X8}]";

    static bool Same(double a, double b) => double.IsNaN(a) ? double.IsNaN(b) : BitConverter.DoubleToUInt64Bits(a) == BitConverter.DoubleToUInt64Bits(b);
    static bool Same(float a, float b) => float.IsNaN(a) ? float.IsNaN(b) : BitConverter.SingleToUInt32Bits(a) == BitConverter.SingleToUInt32Bits(b);

    const double NearMinusOne = -0.99999999999999988898; // -1 + 2^-53

    static int Specials()
    {
        int fail = 0;
        (double x, double expected)[] dc =
        [
            (0.0, 0.0), (-0.0, -0.0), (-1.0, double.NegativeInfinity), (-1.5, double.NaN), (-2.0, double.NaN),
            (double.NegativeInfinity, double.NaN), (double.PositiveInfinity, double.PositiveInfinity), (double.NaN, double.NaN),
            (double.Epsilon, double.Epsilon), (-double.Epsilon, -double.Epsilon),
            (2.2250738585072009E-308, 2.2250738585072009E-308) /* largest subnormal */, (-2.2250738585072009E-308, -2.2250738585072009E-308),
            (1e-300, 1e-300), (-1e-300, -1e-300), (1e-17, 1e-17), (-1e-17, -1e-17),
            (double.MaxValue, 709.782712893384) /* approx */, (NearMinusOne, -36.736800569677101) /* log(2^-53), approx */,
        ];
        Console.WriteLine("double: x -> current | AOCL scalar | table-free (scalar call) | table-free (span, len 16)");
        foreach (var (x, expectedIn) in dc)
        {
            double cur = double.LogP1(x), a = AoclScalar.Log1p(x), t = TableFree.Log1p(x);
            var xs = Enumerable.Repeat(x, 16).ToArray(); var ds = new double[16]; TableFree.Log1p(xs, ds);
            double expected = expectedIn;
            bool exact = !(x == double.MaxValue || x == NearMinusOne);
            bool okA = exact ? Same(a, expected) : Math.Abs(a - expected) <= Math.Abs(expected) * 1e-15;
            bool okT = (exact ? Same(t, expected) : Math.Abs(t - expected) <= Math.Abs(expected) * 1e-15) && Same(t, ds[0]) && Same(ds[0], ds[15]);
            if (!okA || !okT) fail++;
            Console.WriteLine($"  {Bits(x)} -> {Bits(cur)} | {Bits(a)}{(okA ? "" : " FAIL")} | {Bits(t)}{(okT ? "" : " FAIL")} | {Bits(ds[0])}");
        }

        (float x, float expected)[] fc =
        [
            (0f, 0f), (-0f, -0f), (-1f, float.NegativeInfinity), (-1.5f, float.NaN), (float.NegativeInfinity, float.NaN),
            (float.PositiveInfinity, float.PositiveInfinity), (float.NaN, float.NaN),
            (float.Epsilon, float.Epsilon), (-float.Epsilon, -float.Epsilon), (1.1754942E-38f, 1.1754942E-38f), (-1.1754942E-38f, -1.1754942E-38f),
            (1e-10f, 1e-10f), (-1e-10f, -1e-10f), (5.9604645E-08f, 5.9604645E-08f) /* 2^-24 */,
        ];
        Console.WriteLine("float: x -> current | AOCL scalar | table-free (scalar call) | table-free (span, len 16)");
        foreach (var (x, expected) in fc)
        {
            float cur = float.LogP1(x), a = AoclScalar.Log1pf(x), t = TableFree.Log1p(x);
            var xs = Enumerable.Repeat(x, 16).ToArray(); var ds = new float[16]; TableFree.Log1p(xs, ds);
            bool okA = Same(a, expected), okT = Same(t, expected) && Same(t, ds[0]) && Same(ds[0], ds[15]);
            if (!okA || !okT) fail++;
            Console.WriteLine($"  {Bits(x)} -> {Bits(cur)} | {Bits(a)}{(okA ? "" : " FAIL")} | {Bits(t)}{(okT ? "" : " FAIL")} | {Bits(ds[0])}");
        }

        // Signaling NaN payloads: AOCL log1pf returns a quiet NaN for sNaN input; just check NaN-ness.
        float snan = BitConverter.UInt32BitsToSingle(0x7FA00000);
        Console.WriteLine($"  sNaN float -> AOCL {Bits(AoclScalar.Log1pf(snan))}, table-free {Bits(TableFree.Log1p(snan))}");

        // Scalar call vs span path must agree bit for bit (same kernel), on random inputs.
        var rng = new Random(127508);
        int mism = 0;
        var xd = new double[1 << 16]; var dd = new double[xd.Length];
        for (int i = 0; i < xd.Length; i++) xd[i] = Math.ScaleB(rng.NextDouble() * 2 - 1, rng.Next(-60, 10));
        for (int i = 0; i < xd.Length; i++) if (xd[i] <= -1) xd[i] = -0.5;
        TableFree.Log1p(xd, dd);
        for (int i = 0; i < xd.Length; i++) if (!Same(dd[i], TableFree.Log1p(xd[i]))) mism++;
        Console.WriteLine($"table-free double scalar vs span mismatches: {mism} / {xd.Length}");
        if (mism != 0) fail++;

        Console.WriteLine(fail == 0 ? "specials: all OK" : $"specials: {fail} FAIL");
        return fail == 0 ? 0 : 1;
    }

    // Rough Stopwatch timing (not BenchmarkDotNet): 4096 elements, best of 15 runs of N reps each.
    static int Timing(string? outDir)
    {
        const int Len = 4096;
        var rng = new Random(4096);
        var lines = new List<string> { "type,input,impl,ns_per_element" };
        foreach (var (label, gen) in new (string, Func<double>)[]
        {
            ("[-1/3,1/3)", () => (rng.NextDouble() * 2 - 1) / 3),
            ("(-1,10)", () => -1 + rng.NextDouble() * 11 + 1e-9),
            ("2^[-30,0)", () => Math.ScaleB(1 + rng.NextDouble(), -rng.Next(1, 31)) * (rng.Next(2) == 0 ? 1 : -1) / 2),
        })
        {
            var xd = new double[Len]; for (int i = 0; i < Len; i++) xd[i] = gen();
            var xf = xd.Select(v => (float)v).ToArray();
            for (int i = 0; i < Len; i++) if (xf[i] <= -1f) xf[i] = -0.5f;
            var dd = new double[Len]; var df = new float[Len];

            Add("double", label, "double.LogP1 (current, scalar loop)", () => { for (int i = 0; i < Len; i++) dd[i] = double.LogP1(xd[i]); });
            Add("double", label, "AOCL log1p port (scalar loop)", () => { for (int i = 0; i < Len; i++) dd[i] = AoclScalar.Log1p(xd[i]); });
            Add("double", label, "table-free (scalar call loop)", () => { for (int i = 0; i < Len; i++) dd[i] = TableFree.Log1p(xd[i]); });
            Add("double", label, "TensorPrimitives.LogP1 (current)", () => TensorPrimitives.LogP1<double>(xd, dd));
            Add("double", label, "table-free Vector128 span", () => TableFree.Log1p(xd, dd));
            Add("float", label, "float.LogP1 (current, scalar loop)", () => { for (int i = 0; i < Len; i++) df[i] = float.LogP1(xf[i]); });
            Add("float", label, "AOCL log1pf port (scalar loop)", () => { for (int i = 0; i < Len; i++) df[i] = AoclScalar.Log1pf(xf[i]); });
            Add("float", label, "TensorPrimitives.LogP1 (current)", () => TensorPrimitives.LogP1<float>(xf, df));
            Add("float", label, "table-free Vector128 span (widen)", () => TableFree.Log1p(xf, df));
        }

        void Add(string type, string input, string impl, Action a)
        {
            for (int w = 0; w < 200; w++) a();
            const int Reps = 200;
            double best = double.MaxValue;
            for (int run = 0; run < 15; run++)
            {
                var sw = Stopwatch.StartNew();
                for (int r = 0; r < Reps; r++) a();
                best = Math.Min(best, sw.Elapsed.TotalNanoseconds / Reps / Len);
            }
            lines.Add($"{type},{input},{impl},{best:F3}");
            Console.WriteLine($"  {type,-6} {input,-11} {impl,-38} {best,7:F3} ns/elem");
        }

        if (outDir != null) { Directory.CreateDirectory(outDir); File.WriteAllLines(Path.Combine(outDir, "timing.csv"), lines); }
        return 0;
    }
}
