"""test T with the measured quadratic cost of every window and arm (specH.py): theorem 1(a) at the scale of the test, taken as an equality, with measured spectrum p, measured alignment u and measured floor; then spectrum and alignment are exchanged between the arms. usage: anH.py H T"""
import sys,glob,torch,numpy as np; from psd import psd; torch.set_num_threads(16)
exec(open('refL3_fc.py').read().split('def tilt')[1].join(['def tilt','']))
Hs=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[1]+'_[0-9][0-9].pt'))]; Ts=[torch.load(f,weights_only=False) for f in sorted(glob.glob(sys.argv[2]+'_[0-9][0-9].pt'))][:len(Hs)]; ok=[a['J0']<.1 for a in Ts]; who=np.concatenate([[i]*int(o.sum()) for i,o in enumerate(ok)]); Ns=[2**j for j in range(13)]; n=len(Hs)
J=torch.cat([a['J0'][o] for a,o in zip(Hs,ok)]).double(); JT=torch.cat([a['J0'][o] for a,o in zip(Ts,ok)]).double(); G=(torch.cat([a['step'][o] for a,o in zip(Ts,ok)]).double()/JT).numpy(); X={}
for q in ('with','against'):
    c,b,H=[torch.cat([a['fit'][q][k][o] for a,o in zip(Hs,ok)]).double() for k in ('c','b','H')]; c,b,H,dl=psd(c,b,H); p,V=torch.linalg.eigh(H); fl=float(sys.argv[3] if len(sys.argv)>3 else 1e-4)*p.clamp(min=0).mean(1,keepdim=True); neg=(p<fl).double().mean(); p=torch.maximum(p,fl); bv=(V.transpose(1,2)@b[:,:,None])[:,:,0]; u2=bv.square()/(4*p); Gh=torch.cat([a['fit'][q]['G'][o] for a,o in zip(Hs,ok)]).double(); X[q]=dict(c=c,p=p,u2=u2,D=u2.sum(1),f=c-u2.sum(1),pe=torch.linalg.eigvalsh(Gh),F1=torch.cat([a['fit'][q]['F1'][o] for a,o in zip(Hs,ok)]).double()); r2=torch.cat([a['fit'][q]['r2'][o] for a,o in zip(Hs,ok)]); print(q,'R2 of the quadratic: median %.3f, 10%% %.3f'%(r2.median(),r2.quantile(.1)),'eigenvalues raised %.2f'%neg,'trace/J0 %.4f'%(p.sum(1)/J).mean(),'top share %.3f'%(p[:,-1]/p.sum(1)).mean(),'participation %.3f'%(p.sum(1)**2/p.square().sum(1)).mean(),'share of D(0) on the top eigenvector %.3f'%(u2[:,-1]/u2.sum(1)).mean(),'floor f*/J0 %.3f'%(X[q]['f']/J).mean())
def cur(s,a): # spectrum of arm s, alignment (shares of D(0) over the ordered spectrum) of arm a, start and floor averaged over the arms
    D=(X['with']['D']+X['against']['D'])/2; f=(X['with']['f']+X['against']['f'])/2; return torch.stack([(f+tilt(D[:,None]*X[a]['u2']/X[a]['D'][:,None],X[s]['p'],float(np.log(N)-1+1/N)))/J for N in Ns],1).numpy()
own=lambda q:torch.stack([(X[q]['f']+tilt(X[q]['u2'],X[q]['p'],float(np.log(N)-1+1/N)))/J for N in Ns],1).numpy()
M={q:(torch.cat([a['meas'][q][o] for a,o in zip(Ts,ok)]).double()/JT[:,None]).numpy() for q in ('with','against')}
C=dict(own_with=own('with'),own_against=own('against'),ww=cur('with','with'),wa=cur('with','against'),aw=cur('against','with'),aa=cur('against','against'),m_with=M['with'],m_against=M['against'])
def nst(c,t):
    x=np.log(c); y=np.log(t)
    for i in range(len(c)-1):
        if x[i]>=y>=x[i+1]: return i+(x[i]-y)/(x[i]-x[i+1])
    return 0. if y>x[0] else 12.5
W=[np.flatnonzero(who==i) for i in range(n)]; r=np.random.default_rng(0); IX=[np.concatenate([W[i] for i in r.integers(0,n,n)]) for _ in range(1000)]; al=np.arange(len(who)); ci=lambda f:'%.2f [%.2f, %.2f]'%(f(al),*np.quantile([f(i) for i in IX],(.05,.95)))
print('clips',n,'windows',len(who),'step',round(float(G.mean()),3)); [print('  ',k,'curve N=1,4,16,64,256,1024,4096',v.mean(0)[::2].round(3),'bits at the step',ci(lambda i:nst(v[i].mean(0),G[i].mean()))) for k,v in C.items()]
L=lambda k,i:np.log(C[k][i].mean(0)); print('curve error x100: with',ci(lambda i:100*np.abs(L('own_with',i)-L('m_with',i)).mean()),'against',ci(lambda i:100*np.abs(L('own_against',i)-L('m_against',i)).mean()))
print('mean log gap between the arms x100: measured',ci(lambda i:100*(L('m_against',i)-L('m_with',i)).mean()),'| bound',ci(lambda i:100*(L('own_against',i)-L('own_with',i)).mean()),'| alignment exchanged only',ci(lambda i:50*((L('wa',i)-L('ww',i))+(L('aa',i)-L('aw',i))).mean()),'| spectrum exchanged only',ci(lambda i:50*((L('aw',i)-L('ww',i))+(L('aa',i)-L('wa',i))).mean()))
if n>16 or sys.argv[1][0]=='Q':
    e=lambda k,m:(lambda i:100*np.abs(L(k,i)-L(m,i)).mean()); al_=lambda i:((L('wa',i)-L('ww',i))+(L('aa',i)-L('aw',i))).mean(); sp=lambda i:((L('aw',i)-L('ww',i))+(L('aa',i)-L('wa',i))).mean(); up=[np.quantile([f(i) for i in IX],.95) for f in (e('own_with','m_with'),e('own_against','m_against'),lambda i:abs(sp(i))/al_(i))]; print('R9','PASS' if max(up[:2])<8 else 'FAIL','upper',np.round(up[:2],2)); print('R10','PASS' if up[2]<.25 else 'FAIL','ratio %.3f'%(abs(sp(al))/al_(al)),'upper %.3f'%up[2])
