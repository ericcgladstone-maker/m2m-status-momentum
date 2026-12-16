"""POST HOC sketch (2026-12-11): enumerate equal-multiset 11-block records (four blocks at C, six permuted values, block 11 at C)
and find pairs where whole-record slope, peak block, and recency-weighted level (lambda .78) favor chosen records while the
last move rises in X and falls in Y. Design exploration only; nothing here is executed against any API."""
import itertools, numpy as np
C=75; t=np.arange(11)
def rw(x,lam=.78): w=lam**np.arange(10,-1,-1); return (w*x).sum()/w.sum()
def sgn(v,eps): return 1 if v>eps else -1 if v<-eps else 0
for mids in ([55,60,70,80,90,95],[60,65,70,80,85,90],[55,65,70,80,85,95]):
    assert sum(mids)==6*C
    recs=[]
    for p in set(itertools.permutations(mids)):
        x=np.array([C]*4+list(p)+[C],float)
        recs.append(dict(x=x,slope=np.polyfit(t,x,1)[0],peak=int(np.argmax(x))+1,term=sgn(x[10]-x[9],0),rw=rw(x)))
    best={}
    for X in recs:
        if X['term']!=1: continue
        for Y in recs:
            if Y['term']!=-1: continue
            ds,dp,dr=X['slope']-Y['slope'],X['peak']-Y['peak'],X['rw']-Y['rw']
            key=(sgn(ds,0.5),sgn(dp,1.5),sgn(dr,0.8))
            if 0 in key: continue
            sc=min(abs(ds)/.5,abs(dp)/1.5,abs(dr)/.8)
            if key not in best or sc>best[key][0]: best[key]=(sc,X,Y)
    print('multiset',mids,':',len(best),'of 8 patterns')
    for k in sorted(best):
        s,X,Y=best[k]
        print(f"  trend->{'X' if k[0]>0 else 'Y'} peak->{'X' if k[1]>0 else 'Y'} rw->{'X' if k[2]>0 else 'Y'}   X(last move up): {' '.join(str(int(v)) for v in X['x'][4:])} s{X['slope']:+.2f} p{X['peak']} rw{X['rw']:.1f} | Y(last move down): {' '.join(str(int(v)) for v in Y['x'][4:])} s{Y['slope']:+.2f} p{Y['peak']} rw{Y['rw']:.1f}")
