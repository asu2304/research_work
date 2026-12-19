"""Builds the 19-alpha first-turn table of middle_lemma3_proof.tex from
runs/e20_middle_sign_descent.json (6 alphas) + middle_lemmas_check.json (part A: Adam, part B: other alphas)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
F22 = '/home/hariguru/ashutosh/ICL/22. how gradient descent learns to skip noise'
e20 = {repr(float(e['alpha'])): e for e in json.load(open(os.path.join(F22, 'runs', 'e20_middle_sign_descent.json')))}
chk = json.load(open(os.path.join(HERE, 'middle_lemmas_check.json')))
NM = {'p': '$p$', 'a1': '$a_1$', 'a2': '$a_2$', 'b2': '$b_2$', 'c2': '$c_2$'}
def first(d):
    it = [(k, n) for n, k in d.items() if k is not None]
    if not it: return None, None, []
    k0 = min(it)[0]
    return k0, [n for k, n in it if k == k0], sorted(it)
rows = []
for a in ['0.2','0.25','0.3','0.35','0.4','0.45','0.5','0.55','0.6','0.65','0.7','0.75','0.8','0.85','0.9','0.95','0.975','0.99','1.0']:
    if a in chk['partB']:
        L = chk['partB'][a]; src = 'check'; pf = L['predicted_first_sign_change']; flip = L['predicted_c2_signal_flip']; mass = L['state_mass_at_flip']
    elif a in e20:
        L = e20[a]; src = 'e20'; pf = L['predicted_first_sign_change']; flip = L['predicted_c2_signal_flip']; mass = L['predicted_state_mass_at_flip']
    else:
        rows.append((a, None)); continue
    A = chk['partA'][a]['first_sign_change_gd']
    kl, nl, alll = first(pf); ka, na, alla = first(A)
    rows.append((a, dict(src=src, kl=kl, nl=nl, alll=alll, ka=ka, na=na, alla=alla, flip=flip, mass=mass)))
out = []
for a, r in rows:
    if r is None:
        out.append(f'{a} & \\multicolumn{{6}}{{c}}{{(not computed)}}\\\\'); continue
    fmt = lambda al, lim: ', '.join(f'{NM[n]}@{k}' for k, n in al if k <= lim) or '--'
    line2 = fmt(r['alll'], 40); ad2 = fmt(r['alla'], 40)
    nl = '/'.join(NM[n] for n in r['nl']); na = '/'.join(NM[n] for n in r['na'])
    same = 'yes' if r['nl'] == r['na'] else 'NO'
    out.append(f"{a} & {nl} @{r['kl']} & {na} @{r['ka']} & ${r['ka']-r['kl']:+d}$ & {same} & {line2} & {ad2} & {r['flip']} ({r['mass']:.2f}) & {r['src']}\\\\")
    print(a, r['src'], nl, r['kl'], na, r['ka'], same, r['ka'] - r['kl'], '| line', line2, '| adam', ad2, '| flip', r['flip'], r['mass'])
open(os.path.join(HERE, 'middle_lemma3_table.tex'), 'w').write('\n'.join(out) + '\n')
