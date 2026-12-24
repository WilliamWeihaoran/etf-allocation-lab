"""Deterministic synthetic example. No market data, credentials or network."""
import numpy as np
import pandas as pd
from research.allocation import NAMES, signals, replay
from research.run import stats

def main():
    dates = pd.bdate_range('2016-01-01','2023-12-29')
    rng = np.random.default_rng(42)
    common = rng.normal(.0002,.008,(len(dates),1))
    returns = common * np.array([1,1.2,1.1,1.3,.1]) + rng.normal(0,.006,(len(dates),5))
    close = 100*np.exp(returns.cumsum(0))
    opening = np.vstack([np.full(5,100.),close[:-1]])*np.exp(returns*.3)
    weights, folds = signals(opening,close,dates)
    t = dates.year >= folds[0][0]
    print('SYNTHETIC DATA ONLY | 5 basis points per side')
    path = replay(opening[t],close[t],weights[t],5,0)
    print(pd.DataFrame(stats(path),index=NAMES,columns=['CAGR','Drawdown','Sharpe']).round(4))

if __name__=='__main__':
    main()
