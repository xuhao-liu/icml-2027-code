"""scores pilot 16 by the frozen rules. usage: score_r.py P.json E.json tagP tagE tagS"""
import json,sys,numpy as np
d=json.load(open(sys.argv[1])); d.update(json.load(open(sys.argv[2]))); P,E,S=sys.argv[3:6]; g=lambda t,dl:d[f'{t}|{dl}|25']; A=lambda t,dl,k:np.array(g(t,dl)[k]); n=len(A(P,-1,'total')); r=np.random.default_rng(0); I=[r.integers(0,n,n) for _ in range(4000)]; ci=lambda f:np.quantile([f(i) for i in I],[.025,.975]).round(3); a=np.arange(n); lag=np.array(g(P,-1)['lags'])/50
V=lambda t,i:A(t,-1,'inc')[:,i].mean(1); ex=lambda t,i:np.polyfit(np.log(lag),np.log(V(t,i)),1)[0]; W=lambda t,i:(V(t,i)[4]-V(t,i)[2])/12
for t in (P,E,S): print(f'{t:28s} spread variance by lag {V(t,a).round(1)} exponent {ex(t,a):.2f} {ci(lambda i:ex(t,i))} W {W(t,a):.2f} {ci(lambda i:W(t,i))} cm^2/s per axis')
R1=.9<=ex(P,a)<=1.2; R2=True
for t in (P,E,S):
    for dl in (-1,0,10,20):
        if f'{t}|{dl}|25' in d:
            x=g(t,dl); s=''
            if dl>0: b=W(t,a)/(2*np.log(2)*x['H']/5); m=np.mean(x['spread']); R2&=m>=b; s=f'| {x["H"]:.2f} bit per fix = {x["H"]/5:.3f} bit/s, bound on spread {b**.5:.2f} cm ({m/b:.1f}x in variance)'
            print(f'{t:28s} grid {dl:3d} total rms {np.mean(x["total"])**.5:6.2f} spread {np.mean(x["spread"])**.5:6.2f} local {np.mean(x["loc"]):.2f} falls {100*np.mean(x["fall"]):.1f}% {s}')
q=lambda t,u,v,w:(lambda i:(A(t,u,'total')[i].mean()/A(v,w,'total')[i].mean())**.5); H=g(P,20)['H']; e=np.mean(g(P,20)['spread'])-np.mean(g(P,0)['spread']); th=W(P,a)*5/(2**(2*H)-1); R3=.5<=e/th<=2
print(f'R3 extra spread variance at 20 cm {e:.1f}, formula {th:.1f}'); R4=True
for t in (E,S): f=q(P,-1,t,0); c=ci(f); print(f'R4 P without fixes / {t} with exact fixes: {f(a):.2f} {c}'); R4&=f(a)<=1 and c[1]<=1.15
f=q(P,20,P,0); R5=f(a)<=1.1 and H/5<=.3; print(f'R5 P 20 cm grid / P exact {f(a):.2f} {ci(f)} at {H/5:.3f} bit/s'); f=q(P,20,E,20); print(f'extra: P / E both with the 20 cm grid {f(a):.2f} {ci(f)}')
print(' '.join(f'{k} {"PASS" if v else "FAIL"}' for k,v in dict(R1=R1,R2=R2,R3=R3,R4=R4,R5=R5).items()),'| role of information theory:', 'KEEP' if R1 and R2 and R3 and R4 else 'DROP')