"""Scalar test oracle for the proposed experiment. Python 3.10+, CPU, no PyTorch.
Run directly to execute its tests. It does not load any weights.
"""
from math import fsum, isclose, isfinite, log
from itertools import product
import unittest

def allowed(valid, segment, i, j, causal):
    """Semantic mask only. Safe padding rows are a backend implementation detail."""
    return bool(valid[i] and valid[j] and segment[i]==segment[j] and (not causal or j<=i))

def objective(ptrue, eligible, hidden, t):
    if not (len(ptrue)==len(eligible)==len(hidden) and 0<t<=1 and sum(eligible)>0):
        raise ValueError('invalid example or t')
    if any(m and not e for m,e in zip(hidden,eligible)):
        raise ValueError('corruption outside target')
    chosen=[p for p,m in zip(ptrue,hidden) if m]
    if not all(0<p<=1 and isfinite(p) for p in chosen): raise ValueError('invalid probability')
    return -fsum(log(p) for p in chosen)/(sum(eligible)*t)

def reverse(prob,t,s):
    """Input is over the clean vocabulary. Output order is clean symbols, then MASK."""
    if not (0<=s<t<=1 and prob and all(0<=p<=1 for p in prob) and
            isclose(fsum(prob),1,rel_tol=0,abs_tol=1e-12)):raise ValueError('invalid reverse step')
    return tuple((t-s)/t*p for p in prob)+(s/t,)

def head(j,shift):
    if shift not in (0,1) or j<shift: raise ValueError('invalid alignment')
    return j-shift

def logical_output(tokens,eos,mask):
    if mask in tokens: raise ValueError('unresolved position')
    if eos in tokens:return tokens[:tokens.index(eos)],False
    return tokens,True

class TestSpecification(unittest.TestCase):
    def test_numeric(self):
        self.assertAlmostEqual(objective([.8,.99,.25,.5],[1]*4,[1,0,1,0],.5),.8047189562170501)
    def test_corruption_always_inside_target(self):
        for i in [0,3]:
            with self.assertRaises(ValueError):objective([.5]*4,[0,1,1,0],[int(i==j) for j in range(4)],.5)
    def test_empty_random_set(self):
        self.assertEqual(objective([.2,.9],[1,1],[0,0],.1),0)
    def test_ineligible_or_zero_time(self):
        for e,t in [(0,.2),(1,0),(1,1.001)]:
            with self.assertRaises(ValueError):objective([.5],[e],[0],t)
    def test_expectation_including_empty_case(self):
        # For a fixed predictor independent of the mask, enumerate all 8 masks.
        p=[.8,.5,.25]
        for t in (.01,.2,.5,.8,1):
            terms=[]
            for m in product([0,1],repeat=len(p)):
                k=sum(m)
                terms.append(t**k*(1-t)**(len(p)-k)*objective(p,[1]*len(p),m,t))
            self.assertAlmostEqual(fsum(terms),-fsum(map(log,p))/len(p),places=12)
    def test_reverse_numeric(self):
        for a,b in zip(reverse([.8,.2],.8,.2),(.6,.15,.25)):self.assertAlmostEqual(a,b)
    def test_reverse_final_and_mass(self):
        for s in (0,.001,.7):
            result=reverse([0,1],.8,s)
            self.assertAlmostEqual(fsum(result),1)
            self.assertEqual(result[0],0)
            if not s:self.assertEqual(result[-1],0)
    def test_probability_still_hidden(self):
        # Product of the conditional probabilities of surviving two steps.
        self.assertAlmostEqual(reverse([1],1,.8)[-1]*reverse([1],.8,.2)[-1],.2)
    def test_invalid_kernel(self):
        for probs,t,s in [([1],1,1),([1],0,0),([.5,.1],1,0),([1.1,-.1],.5,.1)]:
            with self.assertRaises(ValueError):reverse(probs,t,s)
    def test_ar_and_bidirectional(self):
        v=[1,1,1,0];g=[0,0,1,1]
        self.assertFalse(allowed(v,g,0,1,True))
        self.assertTrue(allowed(v,g,0,1,False))
        for c in (True,False):
            self.assertFalse(allowed(v,g,0,2,c))
            self.assertFalse(allowed(v,g,2,3,c))
            self.assertFalse(allowed(v,g,3,2,c))
    def test_alignment(self):
        self.assertEqual((head(2,0),head(2,1)),(2,1))
        with self.assertRaises(ValueError):head(0,1)
    def test_cut_only_at_first_generated_eos(self):
        self.assertEqual(logical_output([1,2,7,3,7],7,8),([1,2],False))
        self.assertEqual(logical_output([1,2],7,8),([1,2],True))
        with self.assertRaises(ValueError):logical_output([7,8],7,8)
    def test_ddp_uneven_partition(self):
        local=[[0.0,1.2],[1.5]]
        total=sum(map(len,local))
        world_size=len(local)
        losses=[world_size*fsum(x)/total for x in local]
        self.assertAlmostEqual(fsum(losses)/world_size,.9)
if __name__=='__main__':unittest.main(verbosity=2)
