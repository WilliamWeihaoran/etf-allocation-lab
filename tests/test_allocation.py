import unittest
from research.allocation import signals,replay
from research.run import simulate
import pandas as pd
import numpy as np

class Allocation(unittest.TestCase):
    def test_timing_caps_and_controls(self):
        dates=pd.bdate_range('2016-01-01','2018-03-01')
        rng=np.random.default_rng(2)
        c=np.exp(rng.normal(0,.01,(len(dates),5)).cumsum(0))
        o=c*np.exp(rng.normal(0,.002,c.shape))
        w,_=signals(o,c,dates)
        t=len(o)-20
        o[t:]*=2
        c[t:]*=3
        alt,_=signals(o,c,dates)
        np.testing.assert_allclose(w[:t+1],alt[:t+1])
        test=w[dates.year==2018]
        np.testing.assert_allclose(test[:,4:6].sum(2),.5)
        self.assertTrue((test>=0).all() and (test.sum(2)<=.650001).all())
        n=len(test)
        np.testing.assert_allclose(replay(o[-n:],c[-n:],test,5,0)[:,:3],
            simulate(o[-n:],c[-n:],test[:,:3].sum(2),5))
