"""Offline research only. No broker imports, account access or order submission."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib,json,datetime as dt,html,sys
BASE=Path(__file__).resolve().parent
DATA=BASE/'data'
SYMBOLS=['SPY','QQQ','IWM','XLK','GLD']
CUTOFF='2026-12-22'
MODELS=['Passive','Trailing risk','Ridge 1','Ridge 10','Ridge 100','Selected Ridge']

def validate(frame,start,end):
    f=frame.copy()
    f.timestamp=pd.to_datetime(f.timestamp.str[:10])
    p=f.pivot(index='timestamp',columns='symbol',values=['open','close']).sort_index()
    if set(f.symbol)!=set(SYMBOLS) or not np.isfinite(p.values).all() or (p.values<=0).any().any():
        raise ValueError('Incomplete or invalid price panel')
    counts=p.groupby(p.index.year).size()
    if list(counts.index)!=list(range(start,end+1)) or counts.min()<240 or counts.max()>254 or (p.index.dayofweek>=5).any():
        raise ValueError('Check calendar coverage')
    return p

def load():
    raw=pd.read_csv(BASE.parent/'logs/sip_etfs.csv')
    p=validate(raw[raw.timestamp.str[:10]<=CUTOFF],2016,2026)
    p=p.loc[:CUTOFF]
    if str(p.index[-1].date())!=CUTOFF: raise ValueError('Missing cutoff')
    if (DATA/'early.csv').exists():
        e=validate(pd.read_csv(DATA/'early.csv'),2006,2016)
        overlap=p.loc['2016']
        if not e.loc['2016'].index.equals(overlap.index): raise ValueError('Calendar mismatch')
        ratio=overlap/e.loc['2016']
        factor=ratio['close'].median()
        for k in ['open','close']:
            if (ratio[k]/factor-1).abs().max().max()>.02: raise ValueError('Price overlap mismatch')
            for s in SYMBOLS:e[k,s]*=factor[s]
        p=pd.concat([e.loc[:'2015'],p])
    return p

def predict(c,dates):
    # Features for opening t end at close t-1. Five-return labels end at close t+4.
    r=pd.Series(np.log(c).diff().mean(axis=1) if isinstance(c,pd.DataFrame) else np.diff(np.log(c),axis=0,prepend=np.nan).mean(axis=1))
    rms=lambda n: np.sqrt(252*r.pow(2).rolling(n).mean())
    X=np.column_stack([rms(h).shift(1) for h in (5,20,60,120)])
    y=rms(5).shift(-4).to_numpy()
    w=np.full((len(c),6),.5)
    folds=[]
    for yr in sorted(set(dates.year))[2:]:
        t=np.flatnonzero(dates.year==yr)[0]
        v=np.flatnonzero(dates.year==yr-1)[0]
        def fit(first,end):
            train=np.arange(121,first-4)
            if len(train)<100:raise ValueError('Short training window')
            x=X[train];mu=x.mean(0);sd=x.std(0).clip(1e-8)
            z=(x-mu)/sd;b=y[train];q=(X[first:end]-mu)/sd
            return np.column_stack([b.mean()+q@np.linalg.solve(z.T@z+a*np.eye(4),z.T@(b-b.mean())) for a in (1,10,100)])
        pred=fit(v,t-4)
        loss=((pred-y[v:t-4,None])**2).mean(0)
        j=loss.argmin()
        end=t+(dates.year==yr).sum()
        test=fit(t,end)
        risk=np.column_stack([X[t:end,1],test,test[:,j]])
        w[t:end,1:]=np.clip(.08/np.maximum(.01,risk),.15,.65)
        folds.append([yr,str(dates[t-5].date()),str(dates[t-1].date()),(1,10,100)[j],*loss])
    return w,folds

def simulate(o,c,w,bp):
    cash=np.full(w.shape[1],1500.);qty=np.zeros((len(cash),o.shape[1]));path=[]
    for i in range(len(o)):
        if i%5==0:
            value=cash+(qty*o[i]).sum(1)
            target=value[:,None]*w[i,:,None]/o.shape[1]/o[i]
            cash=value-(target*o[i]).sum(1)-(abs(target-qty)*o[i]).sum(1)*bp/10000
            qty=target
        path.append(cash+(qty*c[i]).sum(1))
    return np.vstack([np.full(len(cash),1500.),path])

def stats(p):
    r=p[1:]/p[:-1]-1
    return np.column_stack([(p[-1]/1500)**(252/len(r))-1,(1-p/np.maximum.accumulate(p,axis=0)).max(0),np.sqrt(252)*r.mean(0)/np.maximum(r.std(0),1e-10)])

def compare(p):
    x=np.diff(np.log(p),axis=0)
    d=x[:,[5]]-x[:,[0,1]]
    rng=np.random.default_rng(701)
    n=len(d);samples=[]
    for _ in range(50):
        ids=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20))%n
        samples.extend(d[ids.reshape(100,-1)[:,:n]].mean(1)*252)
    return np.vstack([d.mean(0)*252,np.percentile(samples,[2.5,97.5],axis=0)]).T

def main():
    paths=[Path(__file__),DATA/'monthly.csv',BASE.parent/'logs/sip_etfs.csv']
    if (DATA/'early.csv').exists():paths.append(DATA/'early.csv')
    meta=dict(time=dt.datetime.now(dt.timezone.utc).isoformat(),models=MODELS,cutoff=CUTOFF,
              hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out=BASE/'runs'/meta['time'].split('+')[0].replace(':','-')
    out.mkdir(parents=True)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    (out/'run.py.txt').write_bytes(Path(__file__).read_bytes())
    def log(status):
        with (BASE/'registry.jsonl').open('a') as f:f.write(json.dumps(dict(meta,status=status))+'\n')
    log('started')
    p=load();c=p['close'][SYMBOLS].to_numpy();o=p['open'][SYMBOLS].to_numpy()
    w,folds=predict(c,p.index)
    pd.DataFrame(folds,columns=['test','last_fit_feature','last_label_close','alpha','mse1','mse10','mse100']).to_csv(out/'folds.csv',index=False)
    mask=p.index.year>=folds[0][0];dates=p.index[mask]
    tab=pd.DataFrame(index=MODELS)
    for bp in (5,20):
        path=simulate(o[mask],c[mask],w[mask],bp)
        pd.DataFrame(path[1:],index=dates,columns=MODELS).to_csv(out/f'equity{bp}.csv')
        if bp==5:
            tab[['CAGR','Max DD','Sharpe']]=stats(path)
            ci=compare(path)
            for year in (2008,2020,2022):
                idx=np.flatnonzero(dates.year==year)
                if len(idx):tab[str(year)]=path[idx[-1]+1]/path[idx[0]]-1
        else:tab['CAGR at 20 bp']=stats(path)[:,0]
    tab.to_csv(out/'results.csv')
    ref=pd.DataFrame(ci,index=['vs passive','vs trailing risk'],columns=['Annual log gap','Lower 95%','Upper 95%'])
    ref.to_csv(out/'intervals.csv')
    m=pd.read_csv(DATA/'monthly.csv',index_col=0).sp500
    if list(m.index)!=list(pd.period_range('2006-01','2010-12',freq='M').astype(str)):raise ValueError('Monthly coverage')
    proxy=(1+.5*m.pct_change().fillna(0)).cumprod()
    loss=proxy['2008-12']/proxy['2007-12']-1
    dd=(1-proxy/proxy.cummax()).max()
    def table(df):
        return '<div>'+df.to_html(border=0,formatters={k:('{:.2f}'.format if k=='Sharpe' else '{:.2%}'.format) for k in df})+'</div>'
    report=f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ETF research · Risk forecasting</title>
<style>body{{max-width:1040px;margin:auto;padding:5%;font:16px/1.55 system-ui;background:#f1f5f5;color:#17333e}}section{{background:white;padding:22px;margin:18px 0;border-radius:16px}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}th,td{{padding:10px;text-align:right;border-bottom:1px solid #dee7ea}}th:first-child{{text-align:left}}tbody tr:last-child,b,a{{color:#00685b;font-weight:bold}}h2{{margin:0}}h1{{font-size:clamp(30px,5vw,49px);line-height:1.12}}</style>
<b>ETF RESEARCH &nbsp; / &nbsp; OFFLINE SIMULATION</b><h1>Does forecasting risk help?</h1>
{dates[0].date()} – {dates[-1].date()} · {len(dates):,} sessions · $1,500 starting balance
<section><h2>Walk-forward results</h2>{table(tab)}
<p>Five equal sleeves in SPY, QQQ, IWM, XLK and GLD. Passive invests 50%. Other models target 8% annual volatility with 15–65% exposure. Trailing risk uses 20 sessions. Each trades every fifth open using prior closes. Cash earns zero. Costs are 5 basis points per side unless marked. Year columns are calendar returns. Sharpe uses zero interest.</p>
<b>Research targets</b> · 12% annualized growth, at most 15% closing drawdown, Sharpe ≥ 1, positive stressed growth and a lead over passive. Selected Ridge {'met' if (tab.iloc[-1].CAGR>=.12 and tab.iloc[-1]['Max DD']<=.15 and tab.iloc[-1].Sharpe>=1 and tab.iloc[-1,-1]>0 and tab.iloc[-1].CAGR>tab.iloc[0].CAGR) else 'missed'} the combined target.</section>
<section><h2>Selected Ridge versus controls</h2>{table(ref)}
<p>Each year uses the preceding year's five-session volatility prediction error to choose a penalty, then refits on all available completed labels. Earlier years supply the initial fit. Inputs are 5, 20, 60 and 120-session realized risk. Paired 20-session circular bootstrap, 5,000 draws. Intervals spanning zero leave the direction uncertain. Historical research has already used these dates. No untouched test is claimed.</p></section>
<section><h2>2008 stress reference</h2><p>A monthly rebalanced 50% S&amp;P 500 price index and 50% cash proxy returned <b>{loss:.2%}</b> in 2008. Worst month-end drawdown over 2006–2010 was <b>{dd:.2%}</b>. This separate illustration excludes dividends and fees and cannot establish daily ETF or ML performance. Source is the Matplotlib Stocks sample sourced from Yahoo Finance.</p></section>
<a href="folds.csv">Annual selections</a> · <a href="equity5.csv">Daily balances</a> · <a href="manifest.json">Run record</a></html>"""
    (out/'index.html').write_text(report)
    log('complete')
    print(out,tab.round(4),ref.round(4),loss,dd,sep='\n')

if __name__=='__main__':main()
