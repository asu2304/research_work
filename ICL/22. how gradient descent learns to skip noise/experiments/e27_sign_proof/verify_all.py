"""Exact (sympy) verification of every lemma used in REPORT.md, over all
1296 tables x closed classes x targets y.  Run: python3 verify_all.py"""
import itertools, sympy as sp
from collections import Counter
R=sp.Rational; half=R(1,2)
pairs=list(itertools.combinations(range(4),2))

def closed_classes(tab):
    reach=[]
    for s in range(4):
        seen={s}; st=[s]
        while st:
            x=st.pop()
            for w in tab[x]:
                if w not in seen: seen.add(w); st.append(w)
        reach.append(seen)
    cls=set()
    for s in range(4):
        cl=frozenset(w for w in reach[s] if s in reach[w])
        if all(reach[c]<=cl for c in cl): cls.add(cl)
    return cls

def hitting(K,succ,y):
    # m_w = E_w[tau_y], tau_y = first n>=0 with X_n=y
    xs=[w for w in K if w!=y]
    m=sp.symbols('h0:4'); mm={w:(0 if w==y else m[w]) for w in K}
    sol=sp.solve([sp.Eq(mm[w],1+half*sum(mm[s] for s in succ[w])) for w in xs],[m[w] for w in xs],dict=True)[0]
    return {w:(0 if w==y else sol[m[w]]) for w in K}

cnt=Counter(); npairs=0; r1sub=Counter(); r2hit=set()
import r2_orbits
R2C={row[0]:row[5] for row in r2_orbits.rows}
for tab in itertools.product(pairs,repeat=4):
    for cl in closed_classes(tab):
        npairs+=1
        K=sorted(cl); k=len(K); ix={v:i for i,v in enumerate(K)}
        succ={v:tab[v] for v in K}
        P=sp.zeros(k,k)
        for v in K:
            for w in succ[v]: P[ix[v],ix[w]]=half
        Aeq=(P.T-sp.eye(k)).col_join(sp.ones(1,k))
        pi=(Aeq.T*Aeq).solve(Aeq.T*sp.zeros(k,1).col_join(sp.Matrix([1])))
        assert all(p>0 for p in pi) and P.T*pi==pi
        Pi=sp.ones(k,1)*pi.T
        Z=(sp.eye(k)-P+Pi).inv(); D=Z-sp.eye(k)
        PI={v:pi[ix[v]] for v in K}
        for y in K:
            u={v:D[ix[v],ix[y]] for v in K}
            p={v:P[ix[v],ix[y]] for v in K}
            A=[v for v in K if y in succ[v]]
            C=sum(PI[v]**2*p[v]*u[v] for v in K)
            # Facts A,B
            assert sum(PI[v]*u[v] for v in K)==0
            for v in K: assert u[v]-sum(P[ix[v],ix[w]]*u[w] for w in K)==p[v]-PI[y]
            # pi_y = (1/2) sum_A pi
            assert PI[y]==half*sum(PI[v] for v in A)
            # hitting-time form: u_v = pi_y(1+M-T_v), T_v=E_v[tau_y^+]
            m=hitting(K,succ,y); M=sum(PI[w]*m[w] for w in K)
            T={v:(1/PI[y] if v==y else m[v]) for v in K}
            for v in K: assert u[v]==PI[y]*(1+M-T[v])
            # Dirichlet identity: sum_A pi_v u_v = sum pi_v P(v,w)(u_v-u_w)^2
            E=sum(PI[v]*u[v] for v in A)
            assert E==sum(PI[v]*P[ix[v],ix[w]]*(u[v]-u[w])**2 for v in K for w in K)
            assert E>=0 and ((E==0)==(len(A)==k))
            # all hitting times >= 3/2 off y
            assert all(m[w]>=R(3,2) for w in K if w!=y)
            # ---- case split ----
            inA=y in A
            if len(A)==k:
                case='F0'; assert all(u[v]==0 for v in K) and C==0
            elif len(A)==1 or (len(A)==2 and inA):
                case='F2'; assert len(set(PI[v] for v in A))==1 and C==PI[A[0]]*E/2 and C>0
            elif (not inA) and len(A)==k-1:
                case='F3'; assert PI[y]==R(1,3) and all(m[w]==2 for w in K if w!=y)
                assert all(u[v]>0 for v in A) and C>0
            elif (not inA) and len(A)==2 and k==4:
                case='R1'
                a,b=sorted(A,key=lambda v:-PI[v])        # pi_a >= pi_b
                assert u[a]>=0 and C>=PI[b]*E/2 and C>0   # Lemma R1 + Abel (F4)
                d=[w for w in K if w not in A and w!=y][0]
                ap=[w for w in succ[a] if w!=y][0]; bp=[w for w in succ[b] if w!=y][0]
                assert 3*PI[y]+PI[d]==1 and PI[y]<=R(1,3)
                nd=(ap==d)+(bp==d)
                if nd==0:
                    sub='R1.i'; assert m[a]==m[b]==2 and m[d]>=3 and all(u[v]>0 for v in A)
                elif nd==2:
                    sub='R1.ii'; assert m[a]==m[b] and PI[d]>=PI[y] and m[d]==2*(m[a]-1) and all(u[v]>0 for v in A)
                else:
                    sub='R1.iii'
                    x,z=(a,b) if ap==d else (b,a)       # x feeds d, z does not
                    assert m[d]==2*(m[x]-1) and m[z]<=m[x]<=m[d] and m[z]<=3 and u[z]>=0
                    if d in succ[d]:
                        assert PI[d]>=PI[x] and m[x]<=4 and m[z]>=2
                    else:
                        assert PI[d]>=PI[x]/2 and m[x]-1<=R(9,5) and m[z]>=2
                    if PI[x]>=PI[z]: assert u[x]>=0
                r1sub[sub]+=1
            elif inA and len(A)==3 and k==4:
                case='R2'; assert C>0
                # map to an orbit of r2_orbits.py: relabel K as y,b,c,d and compare C_y
                bb,cc=[v for v in A if v!=y]; d=[w for w in K if w not in A][0]
                lab={y:0,bb:1,cc:2,d:3}; oth=lambda v:[w for w in succ[v] if w!=y][0] if v!=y else [w for w in succ[y] if w!=y][0]
                key=(lab[oth(y)],lab[oth(bb)],lab[oth(cc)],tuple(sorted(lab[w] for w in succ[d])))
                sw={0:0,1:2,2:1,3:3}
                skey=(sw[key[0]],sw[key[2]],sw[key[1]],tuple(sorted(sw[w] for w in key[3])))
                assert (key in R2C and R2C[key]==C) or (skey in R2C and R2C[skey]==C)
                r2hit.add(key if key in R2C else skey)
            else:
                raise Exception('uncovered case')
            cnt[(k,case)]+=1
            assert C>=0 and ((C==0)==(len(A)==k))
print('(table,class) pairs:',npairs)
print('(table,class,y) triples by (k,case):',dict(sorted(cnt.items())))
print('R1 sub-cases:',dict(r1sub))
print('R2 orbits hit:',len(r2hit),'of',len(R2C))
print('ALL ASSERTIONS PASSED')
