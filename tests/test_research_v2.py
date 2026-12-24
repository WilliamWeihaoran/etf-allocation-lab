import unittest
import numpy as np
import pandas as pd
from research.run import predict, simulate, validate, SYMBOLS, compare

class ResearchTests(unittest.TestCase):
    def test_future_invariance(self):
        days=pd.bdate_range('2016-01-01','2020-12-31')
        c=np.exp(np.random.default_rng(23).normal(0,.02,(len(days),5)).cumsum(0))
        w,folds=predict(c,days)
        for d in ['2018-01-01','2019-01-01','2020-06-01']:
            i=days.get_loc(d)
            x=c.copy()
            x[i:]*=np.linspace(3,7,len(x)-i)[:,None]
            alt,f=predict(x,days)
            np.testing.assert_allclose(w[:i+1],alt[:i+1])
            self.assertEqual(f[:days[i].year-2017],folds[:days[i].year-2017])
    def test_fees(self):
        x=np.ones((10,5))
        p=simulate(x,x,np.full((10,6),.5),5)
        self.assertAlmostEqual(p[1,0],1499.625)
        np.testing.assert_allclose(compare(p),0)
    def test_missing_bar(self):
        frame=pd.DataFrame(dict(symbol=SYMBOLS,timestamp=['2016-01-04']*5,open=[1]*5,close=[1]*5))
        with self.assertRaises(ValueError):validate(frame.iloc[:-1],2016,2016)
