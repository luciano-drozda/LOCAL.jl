import json, sys, re
def load(f):
    t = open(f).read()
    try: d = json.loads(t)
    except ValueError: d = json.loads([l for l in t.splitlines() if l.startswith('{')][-1])
    d = d.get('output', d)
    return json.loads(d) if isinstance(d, str) else d
def key(size):
    m = re.match(r'n(\d+)_p(\d+)_ck(\d+)', size); return tuple(map(int, m.groups())) if m else (0, 0, 0)
rows = {}
for f in sys.argv[1:]:
    for r in load(f)['runs']:
        o = r.get('result') or {}
        fw, cfg, ph = r.get('fw'), r.get('config'), r.get('phase')
        if not o:
            st = r.get('status') or f"exit={r.get('exit')}"
            print('NO OUTPUT', f.split('/')[-1], fw, cfg, r.get('size'), ph, st, r.get('seconds')); continue
        if fw == 'jax':
            k = key(r['size'])
            x = rows.setdefault(('jax ' + cfg, k), {})
            if not o.get('ok'):
                m = re.search(r'allocate ([\d.]+\w+)', str(o.get('error'))); x['oom'] = m.group(1) if m else str(o.get('error'))[:80]; continue
            if ph == 'mem_adjoint': x['exact'] = o.get('peak_mb'); x['driver'] = o.get('mem_peak_adjoint_mb'); x['finite'] = o.get('grad_finite')
            if ph == 'diag_adjoint':
                a = o.get('analysis') or {}; x['temp'] = a.get('temp_size_in_bytes', 0) / 1e6
            if ph == 'time':
                x['primal'] = o['primal']['median']; x['adjoint'] = o['adjoint']['median']; x['reps'] = o['adjoint'].get('n'); x['finite'] = o.get('grad_finite')
        else:
            kern = 'inline' if 'inline' in r.get('kernel', o.get('kernel', '')) else 'floats'
            for s in o.get('results', []):
                k = key(s['size'])
                x = rows.setdefault((f'stade {kern} {cfg}', k), {})
                if 'error' in s: x['error'] = s['error'][:120]; continue
                if k == (0, 0, 0): x[s['size']] = {a: s.get(a) for a in ('primal_relerr', 'grad_relerr', 'grad_nonzero')}
                if ph == 'mem_adjoint':
                    x['exact'] = s.get('peak_exact_adjoint_mb'); x['driver'] = s.get('mem_peak_adjoint_mb'); x['stack'] = s.get('stack_mb'); x['finite'] = s.get('grad_finite'); x['nz'] = s.get('grad_nonzero'); x['alloc'] = s.get('alloc_adjoint_call_mb')
                if ph == 'time' and 'adjoint_wall' in s:
                    x['primal'] = s['primal_wall']['median']; x['adjoint'] = s['adjoint_wall']['median']; x['reps'] = s['adjoint_wall'].get('n')
for (who, k), x in sorted(rows.items(), key=lambda t: (t[0][1], t[0][0])):
    n = k[0] ** 2 or 1
    extra = ''
    if x.get('exact') and k[0]: extra = f" | dbl/cell {x['exact'] * 1e6 / 8 / n:.0f}"
    print(f"{who:24} n={k[0]} P={k[1]} ck={k[2]} ", {a: (round(b, 5) if isinstance(b, float) else b) for a, b in x.items()}, extra)
