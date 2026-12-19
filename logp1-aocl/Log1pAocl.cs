// LogP1 prototypes for dotnet/runtime#127508. Standalone, not runtime code.
//
//   AoclScalar.Log1p / Log1pf : straight ports of amd/aocl-libm-ose src/optimized/log1p.c and log1pf.c
//                                (branch aocl-5.3; identical in aocl-5.2.1). Table-driven: 65-entry lead/tail
//                                table, so not vectorizable without gathers.
//   TableFree.Log1p (Vector128<double>) : no table. Reuses the vrd2_log reduction and polynomial that the
//                                runtime already has in VectorMath.LogDouble (log1p(r) for r in [-1/3, 1/3)):
//                                  x in [-1/3, 1/3)  -> r = x exactly, n = 0 (no 1 + x rounding at all)
//                                  otherwise         -> u = 1 + x, c = rounding error of u (fdlibm trick),
//                                                       reduce u like LogDouble, add c / u
//   TableFree.Log1p (Vector128<float>)  : widen to double, run the double kernel, narrow. AOCL log1pf also
//                                computes in double with the double coefficients, so this is the same idea.
//
// AOCL code: Copyright (C) 2008-2022 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the BSD 3-Clause "New" or "Revised" License (see aocl-libm-ose LICENSE).

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

public static class AoclScalar
{
    const ulong SIGN_MASK = 0x7fffffffffffffff;
    const ulong MINUS_ONE = 0xBFF0000000000000;
    const ulong EPSILON = 0x3ca0000000000000;      // 2^-53
    const ulong INDEX_MASK1 = 0x000fc00000000000;
    const ulong INDEX_MASK2 = 0x0000200000000000;
    const ulong INDEX_MASK3 = 0x0010000000000000;
    const ulong ONE = 0x3ff0000000000000;
    const ulong EXPBITS_DP64 = 0x7ff0000000000000;
    const ulong MANTBITS_DP64 = 0x000fffffffffffff;
    const ulong POS_INF_F64 = 0x7ff0000000000000;
    const int EXPSHIFTBITS_DP64 = 52;
    const int EMAX_DP64 = 1023;

    const double THRESHOLD_LOW = -6.05869371865242201114e-02;
    const double THRESHOLD_HIGH = 6.44944589178594318568e-02;
    const double INDEX_CONSTANT1 = 1.5625E-2;
    const int INDEX_CONSTANT2 = 64;
    static readonly double LN2_HEAD = BitConverter.UInt64BitsToDouble(0x3FE62E42E0000000); // 0x1.62e42e0000000p-1
    static readonly double LN2_TAIL = BitConverter.UInt64BitsToDouble(0x3E6EFA39EF35793C); // 0x1.efa39ef35793cp-25

    const double C1 = 8.33333333333333593622e-02;
    const double C2 = 1.24999999978138668903e-02;
    const double C3 = 2.23219810758559851206e-03;

    const double D1 = 8.33333333333317923934e-02;
    const double D2 = 1.25000000037717509602e-02;
    const double D3 = 2.23213998791944806202e-03;
    const double D4 = 4.34887777707614552256e-04;

    // log1p_data.h, {lead, tail}
    static readonly string[] TableHex =
    [
        "0x0p+0", "0x0p+0",
        "0x1.fc0a8ap-7", "0x1.0fc03e3cf9edap-31", "0x1.f829bp-6", "0x1.cf0660099f1f8p-31",
        "0x1.77458ep-5", "0x1.632dcfc4634f3p-29", "0x1.f0a30cp-5", "0x1.162a6617cc971p-37",
        "0x1.341d78p-4", "0x1.61bd1d0929983p-28", "0x1.6f0d28p-4", "0x1.5cad69737c933p-29",
        "0x1.a926d2p-4", "0x1.a4ad563650bd2p-28", "0x1.e27076p-4", "0x1.c55e5cbd3d51p-29",
        "0x1.0d77e6p-3", "0x1.cd08e59669771p-27", "0x1.29552ep-3", "0x1.81ff5234c05dcp-27",
        "0x1.44d2b6p-3", "0x1.996fa3ccfa7b3p-28", "0x1.5ff306p-3", "0x1.0a793d3c873e2p-27",
        "0x1.7ab89p-3", "0x1.086c848df1b59p-30", "0x1.9525a8p-3", "0x1.cf456b476413p-27",
        "0x1.af3c94p-3", "0x1.d017fe5b19ccp-28", "0x1.c8ff7cp-3", "0x1.e6a6886b0976p-29",
        "0x1.e27076p-3", "0x1.c55e5cbd3d51p-28", "0x1.fb9186p-3", "0x1.abc7c551aaa8dp-28",
        "0x1.0a324ep-2", "0x1.39c871afb9fbdp-29", "0x1.1675cap-2", "0x1.7574c1c07399p-27",
        "0x1.22941ep-2", "0x1.bcf7965a24285p-26", "0x1.2e8e2ap-2", "0x1.ae11d309c2cc9p-26",
        "0x1.3a64c4p-2", "0x1.56945e9c72f36p-26", "0x1.4618bcp-2", "0x1.0e2f613e85bdap-29",
        "0x1.51aad8p-2", "0x1.cb7e0b42724f6p-28", "0x1.5d1bdap-2", "0x1.f5809ca508d8ep-26",
        "0x1.686c8p-2", "0x1.e9b14aec442bep-26", "0x1.739d7ep-2", "0x1.6bbd0069ce24cp-26",
        "0x1.7eaf82p-2", "0x1.b82afc364b3a6p-26", "0x1.89a338p-2", "0x1.b05096ad69c62p-28",
        "0x1.94794p-2", "0x1.c2116faba4cddp-26", "0x1.9f323ep-2", "0x1.97f3097e56d1bp-27",
        "0x1.a9cec8p-2", "0x1.a9a08498d485p-26", "0x1.b44f76p-2", "0x1.bcc8f628cbeeep-26",
        "0x1.beb4d8p-2", "0x1.da71b7bf7861dp-26", "0x1.c8ff7cp-2", "0x1.e6a6886b0976p-28",
        "0x1.d32fe6p-2", "0x1.e00ebd561dec9p-26", "0x1.dd46ap-2", "0x1.3071282fb989bp-28",
        "0x1.e74426p-2", "0x1.d68787e37da37p-30", "0x1.f128f4p-2", "0x1.faf06ecb35c84p-26",
        "0x1.faf588p-2", "0x1.ef1e63db35f68p-27", "0x1.02552ap-1", "0x1.69743fb1a71a5p-27",
        "0x1.0723e4p-1", "0x1.c1cdf404e5796p-25", "0x1.0be72ep-1", "0x1.094aa0ada625fp-27",
        "0x1.109f38p-1", "0x1.e2d4c96fde3edp-25", "0x1.154c3cp-1", "0x1.2f4d5e9a98f34p-25",
        "0x1.19ee6ap-1", "0x1.467c96ecc5cbep-25", "0x1.1e85f4p-1", "0x1.e7040d03dec5ap-25",
        "0x1.23130cp-1", "0x1.7bebf4282de37p-25", "0x1.2795ep-1", "0x1.289b11aeb783fp-25",
        "0x1.2c0e9ep-1", "0x1.a891d1772f538p-26", "0x1.307d72p-1", "0x1.34f10be1fb591p-25",
        "0x1.34e288p-1", "0x1.d9ce1d316eb93p-25", "0x1.393e0cp-1", "0x1.3562a19a9c442p-25",
        "0x1.3d9026p-1", "0x1.4e2adf548084cp-26", "0x1.41d8fep-1", "0x1.08ce55cc8c97ap-26",
        "0x1.4618bcp-1", "0x1.0e2f613e85bdap-28", "0x1.4a4f84p-1", "0x1.db03ebb0227bfp-25",
        "0x1.4e7d8p-1", "0x1.1b75bb09cb098p-25", "0x1.52a2d2p-1", "0x1.96f16abb9df23p-27",
        "0x1.56bf9cp-1", "0x1.5b3f399411c62p-25", "0x1.5ad404p-1", "0x1.86b3e59f65355p-26",
        "0x1.5ee02ap-1", "0x1.2482ceae1ac13p-26", "0x1.62e42ep-1", "0x1.efa39ef35793cp-25",
    ];

    static readonly double[] Lead = new double[65];
    static readonly double[] Tail = new double[65];

    static AoclScalar()
    {
        if (TableHex.Length != 130) throw new InvalidOperationException("table size");
        for (int i = 0; i < 65; i++) { Lead[i] = HexFloat(TableHex[2 * i]); Tail[i] = HexFloat(TableHex[2 * i + 1]); }
    }

    // "0x1.hhhhp-e" (normal) or "0x0p+0". Exact.
    public static double HexFloat(string s)
    {
        if (s == "0x0p+0") return 0;
        if (!s.StartsWith("0x1.")) throw new FormatException(s);
        int p = s.IndexOf('p');
        string frac = s[4..p];
        if (frac.Length > 13) throw new FormatException(s);
        ulong mant = ulong.Parse(frac.PadRight(13, '0'), NumberStyles.HexNumber);
        int e = int.Parse(s[(p + 1)..], CultureInfo.InvariantCulture);
        return BitConverter.UInt64BitsToDouble(((ulong)(e + 1023) << 52) | mant);
    }

    public static double Log1p(double x)
    {
        double u, v, r1, r2, f, f1, f2, poly;
        int exp, index;
        ulong ux, aux, ux1, uf;

        ux = BitConverter.DoubleToUInt64Bits(x);
        aux = ux & SIGN_MASK;

        if (aux >= EXPBITS_DP64)
        {
            if (ux == POS_INF_F64) return x;
            if (ux > POS_INF_F64) return double.NaN;    // NaN, or -inf (sign bit set)
        }

        if (ux >= MINUS_ONE)
        {
            if (ux == MINUS_ONE) return double.NegativeInfinity;
            return double.NaN;
        }

        if (aux < EPSILON) return x;

        if ((x >= THRESHOLD_LOW) && (x <= THRESHOLD_HIGH))
        {
            u = x / (x + 2.0);
            double corr = x * u;
            u = u + u;
            v = u * u;
            r1 = (u * v * (D1 + v * (D2 + v * (D3 + v * D4)))) - corr;
            return x + r1;
        }

        double x1 = x + 1.0;
        ux1 = BitConverter.DoubleToUInt64Bits(x1);
        exp = (int)((ux1 & EXPBITS_DP64) >> EXPSHIFTBITS_DP64) - EMAX_DP64;
        index = (int)((((ux1 & INDEX_MASK1) | INDEX_MASK3) >> 46) + ((ux1 & INDEX_MASK2) >> 45));
        f1 = index * INDEX_CONSTANT1;
        index -= INDEX_CONSTANT2;
        ux1 &= MANTBITS_DP64;
        uf = ux1 | ONE;
        f = BitConverter.UInt64BitsToDouble(uf);

        if ((exp <= -2) || exp >= 60)
        {
            f2 = f - f1;
        }
        else
        {
            ux = ((ulong)(0x3ff - exp)) << EXPSHIFTBITS_DP64;
            double m = BitConverter.UInt64BitsToDouble(ux);
            f2 = x * m + (m - f1);
        }

        u = f2 / (f2 * 0.5 + f1);
        v = u * u;
        poly = v * (C1 + v * (C2 + v * C3));
        double z = Tail[index] + (u + u * poly);
        double dexp = exp;
        r1 = dexp * LN2_HEAD + Lead[index];
        r2 = dexp * LN2_TAIL + z;
        return r1 + r2;
    }

    public static float Log1pf(float x)
    {
        const uint SIGN_MASK_32 = 0x7FFFFFFF;
        const uint MINUS_ONE_32 = 0xBF800000;
        const uint EPSILON_32 = 0x33800000;       // 2^-24
        const uint EXPBITS_SP32 = 0x7f800000;
        const uint POS_INF_F32 = 0x7f800000;
        const uint QNANBITPATT_SP32 = 0x7fc00000;

        double xd, u, v, r1, r2, f, f1, f2, poly;
        int exp, index;
        uint ux, aux;
        ulong uxd, uf;

        ux = BitConverter.SingleToUInt32Bits(x);
        aux = ux & SIGN_MASK_32;

        if (aux >= EXPBITS_SP32)
        {
            if (ux == POS_INF_F32) return x;
            if ((ux & QNANBITPATT_SP32) == QNANBITPATT_SP32) return x;
            return float.NaN;
        }

        if (ux >= MINUS_ONE_32)
        {
            if (ux == MINUS_ONE_32) return float.NegativeInfinity;
            return float.NaN;
        }

        if (aux < EPSILON_32) return x;

        xd = x;

        if ((xd >= THRESHOLD_LOW) && (xd <= THRESHOLD_HIGH))
        {
            u = xd / (xd + 2.0);
            double corr = xd * u;
            u = u + u;
            v = u * u;
            r1 = (u * v * (D1 + v * (D2 + v * (D3 + v * D4)))) - corr;
            return (float)(xd + r1);
        }

        double x1 = xd + 1.0;
        uxd = BitConverter.DoubleToUInt64Bits(x1);
        exp = (int)((uxd & EXPBITS_DP64) >> EXPSHIFTBITS_DP64) - EMAX_DP64;
        index = (int)((((uxd & INDEX_MASK1) | INDEX_MASK3) >> 46) + ((uxd & INDEX_MASK2) >> 45));
        f1 = index * INDEX_CONSTANT1;
        index -= INDEX_CONSTANT2;
        uxd &= MANTBITS_DP64;
        uf = uxd | ONE;
        f = BitConverter.UInt64BitsToDouble(uf);

        if ((exp <= -2) || exp >= 60)
        {
            f2 = f - f1;
        }
        else
        {
            uxd = ((ulong)(0x3ff - exp)) << EXPSHIFTBITS_DP64;
            double m = BitConverter.UInt64BitsToDouble(uxd);
            f2 = xd * m + (m - f1);
        }

        u = f2 / (f2 * 0.5 + f1);
        v = u * u;
        poly = v * (C1 + v * (C2 + v * C3));
        double z = Tail[index] + (u + u * poly);
        double dexp = exp;
        r1 = dexp * LN2_HEAD + Lead[index];
        r2 = dexp * LN2_TAIL + z;
        return (float)(r1 + r2);
    }
}

public static class TableFree
{
    // VectorMath.LogDouble (vrd2_log) constants, unchanged.
    const ulong V_MSK = 0x000FFFFF_FFFFFFFF;
    const ulong V_OFF = 0x3FE55555_55555555;    // 2.0 / 3.0
    const double LN2_HEAD = 0.693359375;
    const double LN2_TAIL = -0.00021219444005469057;

    const double C02 = -0.499999999999999560;
    const double C03 = +0.333333333333414750;
    const double C04 = -0.250000000000297430;
    const double C05 = +0.199999999975985220;
    const double C06 = -0.166666666608919500;
    const double C07 = +0.142857145600277100;
    const double C08 = -0.125000005127831270;
    const double C09 = +0.111110952357159440;
    const double C10 = -0.099999750495501240;
    const double C11 = +0.090914349823462390;
    const double C12 = -0.083340600527551860;
    const double C13 = +0.076817603328311300;
    const double C14 = -0.071296718946287310;
    const double C15 = +0.067963465211535730;
    const double C16 = -0.063995035098960040;
    const double C17 = +0.049370587082412105;
    const double C18 = -0.045370170994891980;
    const double C19 = +0.088970636003577750;
    const double C20 = -0.086906174116908760;

    const double ONE_THIRD = 1.0 / 3.0;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<double> Fma(Vector128<double> a, Vector128<double> b, Vector128<double> c) => Vector128.MultiplyAddEstimate(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static Vector128<double> K(double v) => Vector128.Create(v);

    // AOCL log1p near-zero branch (table-free), log1p.c: x in [THRESHOLD_LOW, THRESHOLD_HIGH]
    const double THRESHOLD_LOW = -6.05869371865242201114e-02;
    const double THRESHOLD_HIGH = 6.44944589178594318568e-02;
    const double D1 = 8.33333333333317923934e-02;
    const double D2 = 1.25000000037717509602e-02;
    const double D3 = 2.23213998791944806202e-03;
    const double D4 = 4.34887777707614552256e-04;

    // v2 (the one measured as LogP1Proto): v1 plus the AOCL near-zero branch, selected per lane.
    public static Vector128<double> Log1p(Vector128<double> x)
    {
        Vector128<double> result = Log1pV1(x);

        // u = x / (x + 2); corr = x * u; u = u + u; v = u * u; r1 = (u * v * P(v)) - corr; return x + r1
        Vector128<double> u = x / (x + K(2.0));
        Vector128<double> corr = x * u;
        u += u;
        Vector128<double> v = u * u;
        Vector128<double> r1 = (u * v * Fma(Fma(Fma(K(D4), v, K(D3)), v, K(D2)), v, K(D1))) - corr;
        Vector128<double> near = Vector128.GreaterThanOrEqual(x, K(THRESHOLD_LOW)) & Vector128.LessThanOrEqual(x, K(THRESHOLD_HIGH))
                               & Vector128.GreaterThanOrEqual(Vector128.Abs(x), K(1.1102230246251565E-16));
        return Vector128.ConditionalSelect(near, x + r1, result);
    }

    // v1: vrd2_log reduction/polynomial only.
    public static Vector128<double> Log1pV1(Vector128<double> x)
    {
        // 1 + x and its rounding error c (exact): c = (u > 2) ? 1 - (u - x) : x - (u - 1)
        Vector128<double> u = x + Vector128<double>.One;
        Vector128<double> c = Vector128.ConditionalSelect(
            Vector128.GreaterThan(u, K(2.0)),
            Vector128<double>.One - (u - x),
            x - (u - Vector128<double>.One));
        c /= u;

        // Reduce u like LogDouble: u = 2^n * m, m in [2/3, 4/3), r = m - 1
        Vector128<ulong> vx = u.AsUInt64() - Vector128.Create(V_OFF);
        Vector128<double> n = Vector128.ConvertToDouble(vx.AsInt64() >> 52);
        vx = (vx & Vector128.Create(V_MSK)) + Vector128.Create(V_OFF);
        Vector128<double> r = vx.AsDouble() - Vector128<double>.One;

        // x in [-1/3, 1/3): use x itself, no reduction and no rounding of 1 + x
        Vector128<double> small = Vector128.LessThan(Vector128.Abs(x), K(ONE_THIRD));
        r = Vector128.ConditionalSelect(small, x, r);
        n = Vector128.AndNot(n, small);
        c = Vector128.AndNot(c, small);

        Vector128<double> r02 = r * r;
        Vector128<double> r04 = r02 * r02;
        Vector128<double> r08 = r04 * r04;
        Vector128<double> r16 = r08 * r08;

        Vector128<double> poly = Fma(
            r16,
            Fma(K(C20), r04, Fma(Fma(K(C19), r, K(C18)), r02, Fma(K(C17), r, K(C16)))),
            Fma(
                r08,
                Fma(r04,
                    Fma(Fma(K(C15), r, K(C14)), r02, Fma(K(C13), r, K(C12))),
                    Fma(Fma(K(C11), r, K(C10)), r02, Fma(K(C09), r, K(C08)))),
                Fma(r04,
                    Fma(Fma(K(C07), r, K(C06)), r02, Fma(K(C05), r, K(C04))),
                    Fma(Fma(K(C03), r, K(C02)), r02, r))));

        Vector128<double> result = Fma(n, K(LN2_HEAD), Fma(n, K(LN2_TAIL), poly + c));

        // Specials, same order of precedence as AOCL log1p:
        //   |x| < 2^-53 (incl. +-0, subnormals) -> x;  x == -1 -> -inf;  x < -1 or NaN -> NaN;  +inf -> +inf
        Vector128<double> tiny = Vector128.LessThan(Vector128.Abs(x), K(1.1102230246251565E-16));
        result = Vector128.ConditionalSelect(tiny, x, result);
        result = Vector128.ConditionalSelect(Vector128.Equals(x, K(-1.0)), K(double.NegativeInfinity), result);
        result = Vector128.ConditionalSelect(Vector128.LessThan(x, K(-1.0)) | ~Vector128.Equals(x, x), K(double.NaN), result);
        result = Vector128.ConditionalSelect(Vector128.Equals(x, K(double.PositiveInfinity)), x, result);
        return result;
    }

    public static Vector128<float> Log1p(Vector128<float> x)
    {
        (Vector128<double> lo, Vector128<double> hi) = Vector128.Widen(x);
        return Vector128.Narrow(Log1p(lo), Log1p(hi));
    }

    public static Vector128<float> Log1pV1(Vector128<float> x)
    {
        (Vector128<double> lo, Vector128<double> hi) = Vector128.Widen(x);
        return Vector128.Narrow(Log1pV1(lo), Log1pV1(hi));
    }

    public static void Log1pV1(ReadOnlySpan<double> x, Span<double> d)
    {
        for (int i = 0; i < x.Length; i++) d[i] = Log1pV1(Vector128.CreateScalarUnsafe(x[i])).ToScalar();
    }

    public static void Log1pV1(ReadOnlySpan<float> x, Span<float> d)
    {
        for (int i = 0; i < x.Length; i++) d[i] = Log1pV1(Vector128.CreateScalarUnsafe(x[i])).ToScalar();
    }

    public static double Log1p(double x) => Log1p(Vector128.CreateScalarUnsafe(x)).ToScalar();
    public static float Log1p(float x) => Log1p(Vector128.CreateScalarUnsafe(x)).ToScalar();

    // Span drivers in the shape of TensorPrimitives: full vectors, then one overlapping last vector.
    public static void Log1p(ReadOnlySpan<double> x, Span<double> d)
    {
        int n = x.Length, i = 0;
        if (n < 2) { for (; i < n; i++) d[i] = Log1p(x[i]); return; }
        Vector128<double> last = Vector128.Create(x[(n - 2)..]);
        for (; i <= n - 2; i += 2) Log1p(Vector128.Create(x[i..])).CopyTo(d[i..]);
        if (i != n) Log1p(last).CopyTo(d[(n - 2)..]);
    }

    public static void Log1p(ReadOnlySpan<float> x, Span<float> d)
    {
        int n = x.Length, i = 0;
        if (n < 4) { for (; i < n; i++) d[i] = Log1p(x[i]); return; }
        Vector128<float> last = Vector128.Create(x[(n - 4)..]);
        for (; i <= n - 4; i += 4) Log1p(Vector128.Create(x[i..])).CopyTo(d[i..]);
        if (i != n) Log1p(last).CopyTo(d[(n - 4)..]);
    }
}
