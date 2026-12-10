"""Independent edge cases for the extended diagnostics."""
import unittest
import numpy as np
import pandas as pd
from methodology import design, solve, loss, ablation_from_raw, empirical_sensitivities, coreset_sample
from diagnostics import sampling_diagnostics, uniform_replacement, pareto_table, sensitivity_leverage, sufficient_statistics
from test_methodology import fixture

class DiagnosticTests(unittest.TestCase):
    def test_identifiability_and_unknown_reference(self):
        df=fixture(100)
        fit=np.arange(100)<80
        # Change only held-out country to an unknown level versus known modal level.
        unknown,ref=df.copy(),df.copy()
        unknown.loc[~fit,"country_group"]="unseen"
        ref.loc[~fit,"country_group"]="Canada"  # tied, alphabetical reference
        A,names=design(unknown,fit)
        B,other=design(ref,fit)
        self.assertEqual(names,other)
        self.assertEqual(np.linalg.matrix_rank(A[fit]),A.shape[1])
        np.testing.assert_allclose(A,B)
        self.assertTrue(np.isfinite(np.linalg.cond(A[fit])))
        self.assertNotIn("is_weekend",names)

    def test_independent_ablations(self):
        df=fixture(100)
        fit=np.arange(100)<80
        y=np.arange(100,dtype=float)**.5
        r=ablation_from_raw(df,fit,~fit,y).set_index("model")
        self.assertEqual(r.loc["mean only","design_columns"],1)
        self.assertEqual(r.loc["year only","design_columns"],2)
        self.assertEqual(len(r),5)

    def test_duplicate_weight_ess(self):
        d=sampling_diagnostics(np.array([0,0,1,2]),np.ones(4),4,3)
        self.assertEqual(d["unique_rows"],3)
        self.assertAlmostEqual(d["ess_draws"],4)
        self.assertAlmostEqual(d["ess_unique"],16/6)
        self.assertEqual(d["summary_bytes"],160)
        self.assertTrue(np.isnan(sampling_diagnostics(None,None,4,3)["unique_rows"]))

    def test_pareto_ties_and_dominance(self):
        f=pd.DataFrame({"method":["a","b","c","d","e"],"m":[1]*5,
                        "test_rmse":[2.,1.,2.,1.,.5],"t_total":[1.,2.,3.,2.,4.]})
        p=pareto_table(f).set_index("method")
        self.assertTrue(p.loc["c","dominated"])
        self.assertFalse(p.loc[["a","b","d","e"],"dominated"].any())

    def test_gram_objective_and_leverage(self):
        rng=np.random.default_rng(123)
        A=np.c_[np.ones(150),rng.normal(size=(150,5))]
        b=A@np.arange(6)+rng.normal(size=150)
        x=solve(A,b)
        z,G,h,c,rank=sufficient_statistics(A,b)
        self.assertEqual(rank,A.shape[1])
        np.testing.assert_allclose(A@z,A@x,rtol=1e-9,atol=1e-9)
        self.assertAlmostEqual(loss(A,b,z),float(z@G@z-2*h@z+c),places=7)
        s,_=empirical_sensitivities(A,b,np.random.default_rng(42),loss(A,b,x))
        stats,rows=sensitivity_leverage(A,b,s)
        self.assertAlmostEqual(rows.leverage_probability.sum(),1)
        self.assertAlmostEqual(rows.empirical_probability.sum(),1)
        self.assertAlmostEqual(stats.iloc[0].sum_leverage,stats.iloc[0].augmented_rank)
        As,bs,w,idx=coreset_sample(A,b,50,np.random.default_rng(2),s,return_indices=True)
        np.testing.assert_array_equal(As,A[idx])
        np.testing.assert_array_equal(bs,b[idx])
        np.testing.assert_allclose(w,s.sum()/(50*s[idx]))

    def test_uniform_replacement_records(self):
        rng=np.random.default_rng(4)
        A=np.c_[np.ones(80),rng.normal(size=(80,3))]
        b=A@np.arange(4)+rng.normal(size=80)
        x=solve(A[:60],b[:60])
        out=uniform_replacement(A[:60],b[:60],A[60:],b[60:],x,loss(A[:60],b[:60],x),[10,20],5)
        self.assertEqual(len(out),10)
        self.assertTrue((out.unique_rows<=out.m).all())
        self.assertTrue((out.ess_unique<=out.unique_rows+1e-9).all())
        np.testing.assert_allclose(out.ess_draws,out.m)
        np.testing.assert_allclose(out.t_total,out.t_build+out.t_train)

if __name__=="__main__":
    unittest.main()
