import math
import unittest

from ..response_margin_train import boundaries, log_odds
from ..response_margin_policy import classify


class MarginTest(unittest.TestCase):
    def test_stable_sequence_odds(self):
        self.assertAlmostEqual(log_odds(math.log(2)),0.)
        self.assertAlmostEqual(log_odds(10000.),-10000.)
        self.assertAlmostEqual(log_odds(1.e-18),-math.log(1.e-18))
        with self.assertRaises(ValueError):
            log_odds(0.)

    def test_maximum_separation_and_abstention(self):
        def nll(z):
            return math.log1p(math.exp(-z))
        a=boundaries([nll(15.),nll(8.)],[nll(4.),nll(3.)])
        self.assertAlmostEqual(a['margin'],6.)
        self.assertAlmostEqual(a['zero'],4.)
        self.assertIsNone(boundaries([nll(2.)],[nll(3.)])['margin'])
        self.assertAlmostEqual(boundaries([nll(8.)],[])['margin'],4.)

    def test_arms_differ_only_by_the_declared_check(self):
        train=dict(margin=6.,zero=4.,anchor=4.,negatives=[1.])
        def reject(g):
            raise AssertionError('unnecessary probe')
        result=classify(-2.,5.,3.,True,train,reject)
        self.assertEqual(result['scales'],dict(F=3.,Z=3.,D=1.,W=1.,M=1.))
        self.assertEqual(classify(-2.,8.,3.,False,train,reject)['scales'],
                         dict(F=1.,Z=1.,D=1.,W=3.,M=1.))
        self.assertAlmostEqual(classify(-2.,8.,3.,True,train,lambda g:7.)['scales']['M'],2.6)
        self.assertEqual(classify(-2.,8.,3.,True,train,lambda g:5.)['scales']['M'],3.)
