"""mpmath reference for the double-dump samples: max / p99 ULP by input exponent.

    ../.venv/bin/python analyze_double.py results
"""
import csv, math, struct, sys, os
import mpmath as mp

mp.mp.prec = 160
out = sys.argv[1] if len(sys.argv) > 1 else 'results'
FUNCS = {
    'Exp': lambda x: mp.exp(x),
    'Exp2': lambda x: mp.power(2, x),
    'Exp10': lambda x: mp.power(10, x),
    'Log': lambda x: mp.log(x),
    'Sigmoid': lambda x: 1 / (1 + mp.exp(-x)),
    'LogP1': lambda x: mp.log1p(x),
    'ExpM1': lambda x: mp.expm1(x),
    'LogP1Proto': lambda x: mp.log1p(x),  # ../logp1-aocl prototypes
}
# Labels for the (tp, scalar) slots in double-<f>.bin; prototypes reuse the slots (see Program.Impls).
IMPLS = {'LogP1Proto': ('TableFree-Vector128', 'AOCL-scalar-port')}
only = sys.argv[2].split(',') if len(sys.argv) > 2 else None
# Sigmoid cutoff variants (SigmoidCutM80 etc., see Program.SigmoidCut) share the Sigmoid reference.
for name in only or []:
    if name.startswith('SigmoidCutM'): FUNCS[name] = FUNCS['Sigmoid']
FUNCS = {k: v for k, v in FUNCS.items() if not only or k in only}
for name in only or []:
    if name.startswith('SigmoidCutM'): IMPLS[name] = ('TensorPrimitives-cutoff', 'scalar-cutoff')
MAXD = mp.mpf(2) ** 1024 * (1 - mp.mpf(2) ** -54)  # overflow threshold for round-to-nearest


def ulp(v):
    a = abs(v)
    if a < mp.mpf(2) ** -1022:
        return mp.mpf(2) ** -1074
    e = int(mp.floor(mp.log(a, 2)))
    if mp.mpf(2) ** (e + 1) <= a: e += 1
    if mp.mpf(2) ** e > a: e -= 1
    return mp.mpf(2) ** (e - 52)


def err(actual, exact):
    if mp.isnan(exact):
        return None, not math.isnan(actual)
    if math.isnan(actual):
        return None, True
    if abs(exact) >= MAXD:
        return None, not (math.isinf(actual) and (actual > 0) == (exact > 0))
    if math.isinf(actual):
        return None, True
    return float(abs(mp.mpf(actual) - exact) / ulp(exact)), False


def pct(v, q):
    if not v: return ''
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(q * len(v))) - 1)]


summary = [['impl', 'func', 'samples', 'special_wrong', 'max_ulp', 'argmax', 'p99_ulp', 'p999_ulp', 'share_gt_1ulp', 'max_ulp_in_[-1;1)']]
strata = [['impl', 'func', 'sign', 'exponent', 'n', 'max_ulp', 'argmax', 'p99_ulp']]
wrong_examples = []
for f, ref in FUNCS.items():
    path = os.path.join(out, f'double-{f}.bin')
    data = open(path, 'rb').read()
    recs = [struct.unpack_from('<ddd', data, i) for i in range(0, len(data), 24)]
    L = IMPLS.get(f, ('TensorPrimitives', 'scalar'))
    per = {L[0]: {}, L[1]: {}}
    wrongs = {L[0]: 0, L[1]: 0}
    for x, tp, sc in recs:
        exact = ref(mp.mpf(x))
        e = math.frexp(abs(x))[1] - 1 if x != 0 else -1075
        s = '-' if x < 0 else '+'
        for impl, a in ((L[0], tp), (L[1], sc)):
            u, wrong = err(a, exact)
            if wrong:
                wrongs[impl] += 1
                if len(wrong_examples) < 20: wrong_examples.append(f'{impl} {f}({x!r}) = {a!r}, exact {mp.nstr(exact, 17)}')
            if u is None: continue
            per[impl].setdefault((s, e), []).append((u, x))
    for impl, d in per.items():
        allv = [u for v in d.values() for u, _ in v]
        mx = max((u, x) for v in d.values() for u, x in v)
        small = [u for (s, e), v in d.items() if e < 0 for u, _ in v]
        summary.append([impl, f, len(allv), wrongs[impl], f'{mx[0]:.4g}', repr(mx[1]), f'{pct(allv, .99):.4g}', f'{pct(allv, .999):.4g}',
                        f'{sum(u > 1 for u in allv) / len(allv):.4g}', f'{max(small):.4g}' if small else ''])
        for (s, e), v in sorted(d.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            m = max(v)
            strata.append([impl, f, s, e, len(v), f'{m[0]:.4g}', repr(m[1]), f'{pct([u for u, _ in v], .99):.4g}'])
    print(f, 'done', file=sys.stderr)

suffix = ('-' + '-'.join(only)) if only else ''
csv.writer(open(os.path.join(out, f'double-summary{suffix}.csv'), 'w', newline='')).writerows(summary)
csv.writer(open(os.path.join(out, f'double-strata{suffix}.csv'), 'w', newline='')).writerows(strata)
for r in summary: print(','.join(map(str, r)))
for w in wrong_examples: print('  special mismatch', w)
