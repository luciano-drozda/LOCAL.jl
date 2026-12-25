"""Gate checks of the STADE runs (PROCEDURE.md G1, G2, G4, G9) and of the dead-array runs. Usage: gates.py FILE..."""
import json, sys
R = {}
for f in sys.argv[1:]:
    d = json.load(open(f)); d = d.get('result', d)
    for x in d['runs']:
        k = (x['kernel'], x['config'], x['phase'])
        if not x['status'] and x['exit'] == 0 and ((x.get('gpu') or {}).get('mem_used_max_mib') or 0) <= 12000: R[k] = x
        elif k not in R: R[k] = dict(x, _bad=True)
bad = [k for k, x in R.items() if x.get('_bad')]
print(f'{len(R)} planned runs, without a clean result: {bad}')
g1 = []; g2 = {}; dead = []; errs = []; thr = [k for k, x in R.items() if (x.get('gpu') or {}).get('throttle_bad')]; sizes = 0
for (k, c, ph), x in R.items():
    for y in (x.get('result') or {}).get('results', []):
        sizes += 1
        if 'error' in y: errs.append((k, c, ph, y['size'], y['error'][:80])); continue
        for n in ('primal_relerr', 'grad_relerr'):
            if y.get(n) is not None and c in ('C', 'A', 'D'): g1.append((y[n], k, c, ph, n))
        if y.get('elements_changed') is not None and c in ('C', 'A') and ph == 'time': g2.setdefault((k, y['size']), {})[c] = y['elements_changed']
        if c == 'D' and 'dead_args_grad_maxdiff' in y: dead.append((y['dead_args_grad_maxdiff'], k, y['size']))
print(f'{sizes} size records; errors: {errs}')
if g1: print(f'G1: {len(g1)} relerr values, max {max(g1)}')
if g2: print(f'G2: {len(g2)} cases, zero: {[k for k, v in g2.items() if 0 in v.values()]}, C != A: {[(k, v) for k, v in g2.items() if len(set(v.values())) > 1]}')
if dead: print(f'dead-array runs: {len(dead)} values, max gradient difference {max(x[0] for x in dead)}, kernels {len({x[1] for x in dead})}')
print(f'G9 bad throttle: {thr}')
print(f'G4: max GPU memory in use before a run: {max(((x.get("gpu_before") or {}).get("mem_used_mib", 0) if isinstance(x.get("gpu_before"), dict) else 0) for x in R.values())} MiB; sample {next(iter(R.values())).get("gpu_before")}')
