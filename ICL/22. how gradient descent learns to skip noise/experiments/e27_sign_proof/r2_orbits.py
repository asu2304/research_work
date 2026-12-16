"""Case R2 (k=4, y in A, |A|=3): K={y,b,c,d}, succ(y)={y,y'}, succ(b)={y,b'},
succ(c)={y,c'}, succ(d) = 2 of {b,c,d}.  Enumerate all configurations that are
irreducible on K, reduce modulo the swap b<->c, and print the hand-checkable table."""
import sympy as sp, itertools
Y,B,C,D=0,1,2,3; nm='ybcd'; R=sp.Rational
def build(yp,bp,cp,sd):
    succ={Y:(Y,yp),B:(Y,bp),C:(Y,cp),D:sd}
    P=sp.zeros(4,4)
    for s,(a,b) in succ.items(): P[s,a]+=R(1,2); P[s,b]+=R(1,2)
    A=(P.T-sp.eye(4)).col_join(sp.ones(1,4)); pi=(A.T*A).solve(A.T*sp.Matrix([0,0,0,0,1]))
    return succ,P,pi
swap={Y:Y,B:C,C:B,D:D}
seen=set(); rows=[]
for yp,bp,cp in itertools.product([B,C,D],repeat=3):
  for sd in [(B,C),(B,D),(C,D)]:
    succ,P,pi=build(yp,bp,cp,sd)
    if any(p==0 for p in pi): continue           # not irreducible on all of K
    key=(yp,bp,cp,sd); skey=(swap[yp],swap[cp],swap[bp],tuple(sorted(swap[s] for s in sd)))
    if skey in seen: continue
    seen.add(key)
    m=sp.symbols('mb mc md'); mm={Y:0,B:m[0],C:m[1],D:m[2]}
    sol=sp.solve([sp.Eq(mm[x],1+sum(mm[s] for s in succ[x])/2) for x in (B,C,D)],m)
    mv={Y:0,B:sol[m[0]],C:sol[m[1]],D:sol[m[2]]}
    M=sum(pi[x]*mv[x] for x in range(4))
    T={Y:1/pi[Y],B:mv[B],C:mv[C]}
    u={x:pi[Y]*(1+M-T[x]) for x in (Y,B,C)}
    Cy=sum(pi[x]**2*u[x] for x in (Y,B,C))/2
    Zm=(sp.eye(4)-P+sp.ones(4,1)*pi.T).inv(); Dm=Zm-sp.eye(4)
    assert all(Dm[x,Y]==u[x] for x in (Y,B,C))
    assert Cy==sum(pi[v]**2*P[v,Y]*Dm[v,Y] for v in range(4)) and Cy>0
    # reason
    if all(u[x]>=0 for x in (Y,B,C)): why='all u>=0'
    elif u[Y]>=0:
        hi=B if pi[B]>=pi[C] else C
        assert pi[Y]*u[Y]+pi[hi]*u[hi]>=0
        why='Abel: u_y>=0, pi_y u_y+pi_%s u_%s>=0'%(nm[hi],nm[hi])
    else:
        why='u_y<0: see (R2.gamma)'
    rows.append((key,pi,mv,M,u,Cy,why))
print(len(rows),'orbits')
print("| # | y' | b' | c' | succ(d) | pi=(y,b,c,d) | m=(b,c,d) | M | u=(u_y,u_b,u_c) | C_y | reason |")
for i,(key,pi,mv,M,u,Cy,why) in enumerate(rows,1):
    yp,bp,cp,sd=key
    print("| %d | %s | %s | %s | %s | (%s) | (%s) | %s | (%s) | %s | %s |"%(i,nm[yp],nm[bp],nm[cp],''.join(nm[s] for s in sd),
        ', '.join(map(str,pi)),', '.join(str(mv[x]) for x in (B,C,D)),M,', '.join(str(u[x]) for x in (Y,B,C)),Cy,why))
