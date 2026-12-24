"""Offline fixed-rule allocation study. Run with .venv/bin/python -m research.allocation"""
from research import run as r
import numpy as np
import pandas as pd
import json,hashlib,datetime
from pathlib import Path
NAMES=['Passive','Trailing risk','Selected volatility Ridge','Regime','Allocation Ridge','Boosted allocation','Boosted + regime']

def boost(x,y,q):
    # Squared-error gradient boosting with training-only quantile stumps.
    j=np.tile(np.arange(x.shape[1]),9)
    cut=np.quantile(x,np.arange(1,10)/10,axis=0).ravel()
    a=(x[:,j]<=cut).astype(float)
    mu=a.mean(0)
    a-=mu
    b=(q[:,j]<=cut)-mu
    norm=(a*a).sum(0).clip(1e-8)
    err=y-y.mean()
    out=np.full(len(q),y.mean())
    for _ in range(32):
        dot=err@a
        k=np.argmax(dot**2/norm)
        delta=.1*dot[k]/norm[k]
        err-=delta*a[:,k]
        out+=delta*b[:,k]
    return out

def signals(o,c,dates):
    base,folds=r.predict(c,dates)
    price=pd.DataFrame(c)
    ret=price.pct_change()
    vol=ret.rolling(20).std()*np.sqrt(252)
    feat=[price.pct_change(h) for h in (5,20,60,120)]+[vol,price/price.rolling(60).max()-1]
    x=np.stack([a.shift().values for a in feat],axis=2)
    y=np.log(o[5:]/o[:-5])
    y-=y.mean(1,keepdims=True)
    # Signal at opening t uses only observations through t-1.
    regime=np.where((vol.iloc[:,0].shift()>.25)|(price.iloc[:,0]<price.iloc[:,0].rolling(120).mean()).shift(fill_value=False),.25,.50)
    w=np.zeros((len(c),len(NAMES),5))
    w[:,:3]=base[:,[0,1,5],None]/5
    w[:,3]=regime[:,None]/5
    for year,*_ in folds:
        idx=np.flatnonzero(dates.year==year)
        stop=idx[0]-5
        train=x[121:stop].reshape(-1,6)
        target=y[121:stop].ravel()
        test=x[idx].reshape(-1,6)
        mu=train.mean(0);sd=train.std(0).clip(1e-8)
        z=(train-mu)/sd
        ridge=((test-mu)/sd)@np.linalg.solve(z.T@z+100*np.eye(6),z.T@target)
        for k,pred in enumerate([ridge,boost(train,target,test)],4):
            scores=pred.reshape(-1,5)
            # Average tied ranks. Sleeve weights range from 5% to 15% of equity.
            rank=pd.DataFrame(scores).rank(axis=1).values
            w[idx,k]=.10+.025*(rank-3)
        w[idx,6]=w[idx,5]*regime[idx,None]/.5
    return w,folds

def replay(o,c,w,bp,offset):
    qty=np.zeros(w.shape[1:])
    cash=np.full(len(NAMES),1500.)
    path=[cash.copy()]
    for t in range(len(o)):
        if t%5==offset:
            nav=cash+(qty*o[t]).sum(1)
            target=w[t]*nav[:,None]/o[t]
            cash=nav-(target*o[t]).sum(1)-(abs(target-qty)*o[t]).sum(1)*bp/10000
            qty=target
        path.append(cash+(qty*c[t]).sum(1))
    return np.array(path)

def main():
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    out=r.BASE/'runs'/('allocation-'+now[:19].replace(':','-'))
    out.mkdir(parents=True)
    files=[Path(__file__),Path(r.__file__),r.BASE.parent/'logs/sip_etfs.csv']
    if (r.DATA/'early.csv').exists():files.append(r.DATA/'early.csv')
    meta=dict(time=now,models=NAMES,cutoff=r.CUTOFF,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    for p in files[:2]:(out/(p.name+'.txt')).write_bytes(p.read_bytes())
    def record(status):
        with (r.BASE/'registry.jsonl').open('a') as f:f.write(json.dumps(dict(meta,status=status))+'\n')
    record('started')
    p=r.load()
    o,c=[p[k][r.SYMBOLS].values for k in ('open','close')]
    w,folds=signals(o,c,p.index)
    mask=p.index.year>=folds[0][0]
    dates=p.index[mask]
    rows=[]
    for bp in (5,20):
        for off in range(5):
            path=replay(o[mask],c[mask],w[mask],bp,off)
            if off==0 and bp==5:
                pd.DataFrame(path[1:],index=dates,columns=NAMES).to_csv(out/'daily.csv')
                primary=path
            for name,metrics in zip(NAMES,r.stats(path)):rows.append([name,bp,off,*metrics])
    raw=pd.DataFrame(rows,columns=['Model','bps','Offset','CAGR','DD','Sharpe'])
    raw.to_csv(out/'schedules.csv',index=False)
    tab=raw.query('bps==5').groupby('Model').agg({'CAGR':'median','DD':'max','Sharpe':'median'}).loc[NAMES]
    tab['20 bp CAGR']=raw.query('bps==20').groupby('Model').CAGR.median()
    print(out,tab.round(4),sep='\n')
    ci=[]
    for i,control in [(3,0),(4,0),(5,0),(6,3)]:
        v=r.compare(primary[:,[control,1,2,3,4,i]])[0]
        ci.append([NAMES[i]+' vs '+NAMES[control],*v])
    intervals=pd.DataFrame(ci,columns=['Pair','Gap','Low','High']).set_index('Pair')
    print(intervals.round(4))
    intervals.to_csv(out/'intervals.csv')
    def table(t):
        return '<div>'+t.to_html(border=0,formatters={k:('{:.2f}'.format if k=='Sharpe' else '{:.2%}'.format) for k in t})+'</div>'
    (out/'index.html').write_text(f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Allocation study</title>
<style>body{{font:16px/1.55 system-ui;color:#193747;max-width:960px;margin:5% auto;padding:3%;background:#f2f6f7}}div{{overflow:auto;border-radius:16px;background:white;padding:16px}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:10px;border-bottom:1px solid #e3eaed}}th:first-child{{text-align:left}}a,b{{color:#006954}}</style>
<b>RESEARCH ONLY · {dates[0].date()} – {dates[-1].date()}</b><h1>ETF allocation and market regimes</h1>
Five rebalance schedules · median annual growth and zero-rate Sharpe · worst closing drawdown · 5 bp per side unless marked
{table(tab)}
<p>Every fifth open, passive invests 10% each in SPY, QQQ, IWM, XLK and GLD. Allocation models rank predicted five-session relative returns annually refitted on completed labels. Each ETF receives 5–15% of capital. The regime rule halves exposure if SPY closes below its 120-session average or 20-session annualized volatility exceeds 25%. Volatility controls target 8% risk. Cash earns zero. Initial capital is $1,500.</p>
<h2>Does the change help?</h2>{table(intervals)}
<p>Annualized log-return gaps on the original schedule with paired 95% intervals from 5,000 circular 20-session block draws. Intervals are exploratory and unadjusted for multiple comparisons. These dates have been used in earlier research. No live trading or untouched holdout.</p>
<a href="daily.csv">Daily balances</a> · <a href="schedules.csv">All schedules</a>""")
    record('complete')
if __name__=='__main__':main()
