"""Max / p99 ULP by input binade: current LogP1 vs the prototypes. Markdown to stdout.

    python3 binade_table.py ../tensor-ulp/results-p1m1 ../tensor-ulp/results-logp1-proto ../tensor-ulp/results-logp1-proto-v1

Both signs are merged per binade: max is the max of both, p99 is the worse of the two (an upper bound).
Float p99 values are histogram bucket edges (see tensor-ulp/README.md).
"""
import csv, sys, os

cur_dir, proto_dir, v1_dir = sys.argv[1], sys.argv[2], sys.argv[3]

def load(path, func, exp_col, max_col, p99_col):
    out = {}
    for r in csv.DictReader(open(path)):
        if r['func'] != func: continue
        k = (r['impl'], int(r[exp_col]))
        if r[p99_col] == '': continue  # every input in this stratum was a special case (e.g. x < -1)
        m, p = float(r[max_col]), float(r[p99_col])
        om, op = out.get(k, (0.0, 0.0))
        out[k] = (max(om, m), max(op, p))
    return out

def groups(kind):
    if kind == 'float':
        return [('subnormal, [2^-126, 2^-25)', range(-127, -24)), ('[2^-24, 2^-23)', [-24]), ('[2^-20, 2^-19)', [-20]),
                ('[2^-15, 2^-14)', [-15]), ('[2^-10, 2^-9)', [-10]), ('[2^-5, 2^-4)', [-5]), ('[0.25, 0.5)', [-2]),
                ('[0.5, 1)', [-1]), ('[1, 2)', [0]), ('[2, 2^10)', range(1, 10)), ('[2^10, max]', range(10, 128))]
    return [('subnormal, [2^-1022, 2^-54)', range(-1075, -53)), ('[2^-53, 2^-52)', [-53]), ('[2^-40, 2^-39)', [-40]),
            ('[2^-30, 2^-29)', [-30]), ('[2^-20, 2^-19)', [-20]), ('[2^-10, 2^-9)', [-10]), ('[2^-5, 2^-4)', [-5]),
            ('[0.25, 0.5)', [-2]), ('[0.5, 1)', [-1]), ('[1, 2)', [0]), ('[2, 2^10)', range(1, 10)), ('[2^10, max]', range(10, 1024))]

def fmt(v):
    if v == float('inf'): return 'inf'
    if v >= 1e4: return f'{v:.1e}'
    return f'{v:.3g}'

for kind in ('float', 'double'):
    if kind == 'float':
        cur = load(os.path.join(cur_dir, 'float-strata.csv'), 'LogP1', 'exponent', 'max_ulp', 'p99_ulp_le')
        pro = load(os.path.join(proto_dir, 'float-strata.csv'), 'LogP1Proto', 'exponent', 'max_ulp', 'p99_ulp_le')
        v1 = load(os.path.join(v1_dir, 'float-strata.csv'), 'LogP1ProtoV1', 'exponent', 'max_ulp', 'p99_ulp_le')
    else:
        cur = load(os.path.join(cur_dir, 'double-strata-LogP1-ExpM1.csv'), 'LogP1', 'exponent', 'max_ulp', 'p99_ulp')
        pro = load(os.path.join(proto_dir, 'double-strata-LogP1Proto.csv'), 'LogP1Proto', 'exponent', 'max_ulp', 'p99_ulp')
        v1 = load(os.path.join(v1_dir, 'double-strata-LogP1ProtoV1.csv'), 'LogP1ProtoV1', 'exponent', 'max_ulp', 'p99_ulp')
    cols = [('current scalar', cur, 'scalar'), ('current TensorPrimitives', cur, 'TensorPrimitives'),
            ('AOCL scalar port', pro, 'AOCL-scalar-port'), ('table-free v1 (vrd2_log poly)', v1, 'TableFree-V1-Vector128'),
            ('table-free v2 (+ AOCL near-zero)', pro, 'TableFree-Vector128')]
    print(f'\n### {kind}: max / p99 ulp by abs(x) binade\n')
    print('| abs(x) in | ' + ' | '.join(c[0] for c in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for label, exps in groups(kind):
        cells = []
        for _, d, impl in cols:
            vals = [d[(impl, e)] for e in exps if (impl, e) in d]
            if not vals: cells.append('-'); continue
            cells.append(f'{fmt(max(v[0] for v in vals))} / {fmt(max(v[1] for v in vals))}')
        print(f'| {label} | ' + ' | '.join(cells) + ' |')
    # overall
    cells = []
    for _, d, impl in cols:
        vals = [v for (i, e), v in d.items() if i == impl]
        cells.append(f'{fmt(max(v[0] for v in vals))}')
    print('| **all, max** | ' + ' | '.join(cells) + ' |')
