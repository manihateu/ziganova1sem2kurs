import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng=np.random.default_rng(3)
f=lambda v:f'{v:.3f}'.replace('.',',')
# ---------- task 6
def t6(R,P0=4.0):
    x=rng.normal(0,np.sqrt(P0)); xh=0; P=P0; X=[x]; Xh=[0]; Ps=[P0]; Z=[np.nan]
    for r in R:
        x=-x; z=x+rng.normal(0,np.sqrt(r) if r<1e10 else 50)
        xh=-xh; K=P/(P+r) if P+r>0 else 0; xh+=K*(z-xh); P=(1-K)*P
        X.append(x); Z.append(z); Xh.append(xh); Ps.append(P)
    return map(np.array,(X,Z,Xh,Ps))
base=[1.0]*30; bad=base.copy(); bad[9]=1e12; exact=base.copy(); exact[9]=0.0
fig,a=plt.subplots(1,2,figsize=(10,3.8))
for R,n in [(base,'R = 1'),(bad,'R(10) → ∞'),(exact,'R(10) = 0')]:
    X,Z,Xh,P=t6(R); a[0].plot(P,marker='.',label=n)
    if n=='R = 1': a[1].plot(X,label='x'); a[1].plot(Z,'.',label='z'); a[1].plot(Xh,'--',label='оценка')
    print(n,np.round(P[[1,5,9,10,11,30]],4))
a[0].set_title('P(t+)'); a[1].set_title('R = 1: траектория')
for b in a: b.legend(); b.grid(); b.set_xlabel('i')
plt.tight_layout(); plt.savefig('task6.png',dpi=130)
M=20000; x=rng.normal(0,2,M); xh=0*x; P=4.0
for i in range(30):
    x=-x; z=x+rng.standard_normal(M); K=P/(P+1); xh=-xh+K*(z+xh); P*=1-K
print('mc6',np.mean(x-xh),np.var(x-xh),P)
# ---------- task 7
lams=[0.1,0.2,0.5,1,2,3,4,5]; F2=0.5
Kbar=lambda l,F2: (-(l+1-F2)+np.sqrt((l+1-F2)**2+4*F2*l))/(2*F2)
K=np.linspace(0,1,100001); plt.figure(figsize=(9,5)); rows=[]
for l in lams:
    y=((1-K)**2*l+K**2)/(1-(1-K)**2*F2); line,=plt.plot(K,y,label=f'λ = {l}')
    kb=Kbar(l,F2); plt.plot(kb,y.min(),'o',color=line.get_color()); rows.append(f'| {str(l).replace(".",",")} | {f(kb)} | {f(K[y.argmin()])} | {f(y.min())} |')
plt.ylim(0,3); plt.xlabel('K*'); plt.ylabel('P/R'); plt.legend(ncol=2); plt.grid(); plt.savefig('task7d.png',dpi=130)
open('/home/claude/pdf/k.inc','w').write('\n'.join(rows)+'\n')
V=[(.78,.39,.5,1),(.78,.78,.5,1),(.78,.39,1,1),(.78,.78,1,1),(.78,.39,5,1),(1,25,32,1)]
def cov(F,Q,R,P0,n=5):
    Pm=[];Pp=[];Ks=[];P=P0
    for i in range(n):
        if i: P=F*F*P+Q
        Pm.append(P); k=P/(P+R); P=(1-k)*P; Ks.append(k); Pp.append(P)
    return Pm,Pp,Ks
T=''
fig,a=plt.subplots(3,2,figsize=(10,9))
for n,(v,ax) in enumerate(zip(V,a.ravel()),1):
    Pm,Pp,Ks=cov(*v)
    T+=f'\n**Вариант {n}:** $\\Phi={v[0]}$, $Q={v[1]}$, $R={v[2]}$, $P_0={v[3]}$\n\n| $i$ | 0 | 1 | 2 | 3 | 4 |\n|---|---|---|---|---|---|\n'
    for name,row in [('$P(t_i^-)$',Pm),('$P(t_i^+)$',Pp),('$K(t_i)$',Ks)]: T+=f'| {name} | '+' | '.join(map(f,row))+' |\n'
    xs=[t for i in range(5) for t in (i,i)]; ys=[u for p in zip(Pm,Pp) for u in p]
    ax.plot(xs,ys,'-o'); ax.set_title(f'Вариант {n}'); ax.grid(); ax.set_xlabel('i')
    print(n,np.round(Pp,3),'Kbar',Kbar(v[1]/v[2],v[0]**2))
plt.tight_layout(); plt.savefig('task7f.png',dpi=120)
open('/home/claude/pdf/v.inc','w').write(T)
# (e)
for F2e in [0.5,1.5]:
    P=1.0
    for i in range(200): P=F2e*P; P=P/(P+1)
    print('Q=0',F2e,P,(F2e-1)/F2e)
# (g) моделирование
def sim(F,Q,R,P0,n,M):
    x=rng.normal(0,np.sqrt(P0),M); xh=0*x; P=P0; out=[]
    for i in range(n):
        if i: x=F*x+rng.normal(0,np.sqrt(Q),M); xh=F*xh; P=F*F*P+Q
        z=x+rng.normal(0,np.sqrt(R),M); nu=z-xh; em=x-xh; k=P/(P+R); xh=xh+k*nu; Pm=P; P=(1-k)*P
        out.append((nu,em,x-xh,Pm,P))
    return out
fig,a=plt.subplots(3,2,figsize=(10,9))
mc=''
for n,(v,ax) in enumerate(zip(V,a.ravel()),1):
    o=sim(*v,30,1)
    ax.plot([s[0][0] for s in o],label='обновляющий процесс'); ax.plot([s[1][0] for s in o],label='ошибка прогноза'); ax.plot([s[2][0] for s in o],label='ошибка фильтрации')
    ax.set_title(f'Вариант {n}'); ax.grid(); ax.legend(fontsize=7)
    o=sim(*v,5,100000); s=o[4]
    mc+=f'| {n} | {f(s[1].var())} | {f(s[3])} | {f(s[2].var())} | {f(s[4])} |\n'
plt.tight_layout(); plt.savefig('task7g.png',dpi=120)
open('/home/claude/pdf/mc.inc','w').write(mc); print(mc)
