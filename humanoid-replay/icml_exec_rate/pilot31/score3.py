import sys; A=sys.argv[1:] or ['','_h']; import io,contextlib,numpy as np
for x in A:
    sys.argv=['x',x]; g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(open('verdict3.py').read(),g)
    R,B=g['R'],g['B']; print('==',x or 'HoloMotion'); S={k:v['glob']+3*v['loc']+500*v['fall'] for k,v in R.items()}
    N={k:v['glob']+3*v['loc'] for k,v in R.items()}; hard=R['unedited']['fall']>.5; print('motions that fall unedited',int(hard.sum()))
    for k in ('unedited','Ours-7','Ours-20','Ours-50','window search','TTCO','whole-motion search','model-based ILC','three candidates 50','second version 50'): print(f"{k:24s} score {S[k].mean():6.1f} median {np.median(S[k]):6.1f} | without fall term {N[k].mean():6.1f} geo {np.exp(np.log(N[k]).mean()):5.1f} | falls {100*R[k]['fall'].mean():.1f} | other motions: score {S[k][~hard].mean():.1f}")
    for a in ('Ours-7','Ours-20','Ours-50'):
        for b in ('window search','TTCO','whole-motion search','unedited'):
            d=S[a]-S[b]; bs=d[B].mean(1); q=np.log(N[a]/N[b]); bq=np.exp(q[B].mean(1)); q2=np.log(S[a]/S[b]); b2=np.exp(q2[B].mean(1)); print(f'{a} - {b}: {d.mean():.1f} [{np.quantile(bs,.05):.1f}, {np.quantile(bs,.95):.1f}] lower on {int((d<0).sum())} | ratio of scores {np.exp(q2.mean()):.3f} [{np.quantile(b2,.05):.3f}, {np.quantile(b2,.95):.3f}] | ratio without falls {np.exp(q.mean()):.3f} [{np.quantile(bq,.05):.3f}, {np.quantile(bq,.95):.3f}]')
