"""STADE at v0.10.38 against November: time (FULLT4), memory (MEMV3), JAX (MEMV3; mpnn_gather from 2026-12-25).
Usage: report.py time FILE... | report.py mem FILE...  (later files replace the runs of earlier files)
A run is left out if it failed or if the GPU held more than 12000 MiB during it (another process was on the GPU)."""
import json, sys, math, collections, os
K = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '')
def runs(p):
    d = json.load(open(p)); return d.get('result', d)['runs']
def stade(paths, phase_prefix):
    out = {}
    for p in paths:
        for r in runs(p):
            q = r.get('result')
            if r['fw'] != 'stade' or r['status'] or r['exit'] != 0 or not q or not r['phase'].startswith(phase_prefix): continue
            if ((r.get('gpu') or {}).get('mem_used_max_mib') or 0) > 12000: continue
            for y in q['results']:
                out[(r['kernel'], y['size'], r['config'], r['phase'])] = dict(y, _mem_used=(r.get('gpu') or {}).get('mem_used_max_mib'))
    return out
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
def jax_time():
    J = {}
    for r in runs(K + 'memory_2026-11-29/MEMV3_result.json'):
        if r['fw'] == 'jax' and r['config'] == 'J' and r['phase'] == 'time' and r.get('result') and r['result'].get('ok') is not False:
            J[(r['kernel'], r['size'])] = (r['result']['primal']['median'], r['result']['adjoint']['median'])
    m = collections.defaultdict(list)
    for r in runs(K + 'mpnn_jax_2026-12-25/MPSD_job2141144.json'):
        if r['fw'] == 'jax' and r['config'] == 'Jb' and r['phase'] == 'time' and r.get('result'):
            m[r['size']].append((r['result']['primal']['median'], r['result']['adjoint']['median']))
    for s, v in m.items(): J[('mpnn_gather', s)] = tuple(sum(x[i] for x in v) / len(v) for i in (0, 1))
    return J
def time_report(new):
    N = stade(new, 'time'); O = stade([K + 'full_2026-11-28/FULLT4_time.json'], 'time'); J = jax_time()
    cases = sorted({(k, s) for k, s, c, _ in O if s.startswith(('bench', 'd', 'c')) and s != 'tiny' and c == 'C'})
    for c in ('C', 'A'):
        for i, (lab, key) in enumerate((('primal', 'primal_wall'), ('adjoint', 'adjoint_wall'))):
            rows = []
            for k, s in cases:
                a, b = N.get((k, s, c, 'time')), O.get((k, s, c, 'time'))
                if not a or not b or key not in a: continue
                rows.append((a[key]['median'] / b[key]['median'], k, s, b[key]['median'] * 1e3, a[key]['median'] * 1e3, (k, s)))
            if not rows: continue
            g = [(x[4] * 1e-3 / J[x[5]][i], x[3] * 1e-3 / J[x[5]][i]) for x in rows if x[5] in J]
            print(f'\n== time {c} {lab}: {len(rows)} cases, new/Nov geomean {gm([x[0] for x in rows]):.3f}; slower by >5 %: {sum(x[0] > 1.05 for x in rows)}, faster by >5 %: {sum(x[0] < 0.95 for x in rows)}')
            print(f'   gap to JAX ({len(g)} cases): now {gm([a for a, b in g]):.3f} (STADE slower in {sum(a > 1 for a, b in g)}), Nov STADE {gm([b for a, b in g]):.3f} (slower in {sum(b > 1 for a, b in g)})')
            for x in sorted(rows, reverse=True):
                if abs(x[0] - 1) > 0.05: print(f'     {x[1]:18} {x[2]:18} {x[3]:9.3f} -> {x[4]:9.3f} ms  x{x[0]:.2f}')
def mem_report(new):
    N = stade(new, 'mem'); O = stade([K + 'memory_2026-11-29/MEMV3_result.json'], 'mem')
    for c, ph, key in (('C', 'mem_primal', 'peak_exact_primal_mb'), ('C', 'mem_adjoint', 'peak_exact_adjoint_mb'), ('A', 'mem_adjoint', 'peak_exact_adjoint_mb'), ('S', 'mem_primal', 'peak_exact_primal_mb'), ('S', 'mem_adjoint', 'peak_exact_adjoint_mb'), ('T', 'mem_adjoint', 'peak_exact_adjoint_mb')):
        rows = [(N[x][key] / O[x][key], x, O[x][key], N[x][key]) for x in O if x[2] == c and x[3] == ph and x in N and x[1] != 'tiny']
        if not rows: continue
        print(f'\n== memory {c} {ph}: {len(rows)} cases, new/Nov geomean {gm([r[0] for r in rows]):.4f}; changed by >0.5 %: {sum(abs(r[0] - 1) > 0.005 for r in rows)}')
        for r in sorted(rows, reverse=True):
            if abs(r[0] - 1) > 0.005: print(f'     {r[1][0]:18} {r[1][1]:18} {r[2]:9.1f} -> {r[3]:9.1f} MB  x{r[0]:.3f}')
def control_report(ctl, clean):
    """The control job (library path as in November) against the main job (--clean-ld) and against November."""
    T = stade([ctl], 'time'); N = stade(clean, 'time'); O = stade([K + 'full_2026-11-28/FULLT4_time.json'], 'time')
    for key in ('primal_wall', 'adjoint_wall'):
        print(f'\n== control, {key}: ms Nov | clean path | November path | Nov path / clean | Nov path / Nov')
        for x in sorted(T):
            if x[1] == 'tiny' or x not in N or x not in O or key not in T[x]: continue
            o, n, t = (d[x][key]['median'] * 1e3 for d in (O, N, T))
            print(f'   {x[0]:18} {x[1]:18} {x[2]}  {o:9.3f} {n:9.3f} {t:9.3f}   x{t / n:.3f}   x{t / o:.3f}')
if __name__ == '__main__':
    if sys.argv[1] == 'control':
        control_report(sys.argv[2], sys.argv[3:]); sys.exit()
    time_report(sys.argv[2:]) if sys.argv[1] == 'time' else mem_report(sys.argv[2:])
