"""Synthetic verification; requires no NUFORC data. Run python -m unittest -v test_methodology."""
import unittest
import numpy as np
import pandas as pd
from methodology import (design, solve, loss, metrics, empirical_sensitivities,
                         coreset_sample, validation_size, output_difference, test_gaps)

def fixture(n=30):
    i = np.arange(n)
    return pd.DataFrame({
        "year": 2000+i, "day": i%28+1, "hour": np.where(i%4==0,np.nan,i%24),
        "duration_seconds": np.where(i%3==0,np.nan,5+i),
        "date_precise": i%3==0, "time_ok": i%4!=0, "duration_ok": i%3!=0,
        "shape_missing": i%5==0, "nuforc_hoax": i%7==0, "is_weekend": i%7>=5,
        "shape_clean": np.where(i%2==0,"disk","light"), "country_group": np.where(i%2==0,"USA","Canada"),
        "month": i%12+1, "weekday": i%7, "us_state": np.where(i%2==0,"CA",None),
    })

class MethodologyTests(unittest.TestCase):
    def test_preprocessing_no_heldout_influence(self):
        df = fixture()
        fit = np.arange(len(df)) < 20
        a, names = design(df, fit)
        changed = df.copy()
        changed.loc[~fit,"shape_clean"] = "never-seen"
        changed.loc[~fit,"country_group"] = "unseen-country"
        changed.loc[~fit,"hour"] = 100000
        changed.loc[~fit,"year"] = 1900
        b, new_names = design(changed, fit)
        self.assertEqual(names,new_names)
        np.testing.assert_allclose(a[fit], b[fit])
        self.assertTrue(np.isfinite(b).all())
        self.assertFalse(any("unseen-country" in x for x in names))

    def test_train_only_frequency_threshold(self):
        df = fixture(1200)
        df["shape_clean"] = "disk"
        fit = np.arange(len(df)) < 1000
        df.loc[0,"shape_clean"] = "light"
        # Disk occurs 999 times in fit, 1199 in all; must be grouped as other.
        _, names = design(df, fit)
        self.assertFalse(any("shape_group_disk" == x for x in names))

    def test_weighted_solution(self):
        a = np.array([[1.,0.],[1.,1.],[1.,2.]])
        b = np.array([1.,2.,5.])
        w = np.array([1.,3.,2.])
        np.testing.assert_allclose(solve(a,b,w),solve(np.repeat(a,w.astype(int),axis=0),np.repeat(b,w.astype(int))))
        with self.assertRaises(AssertionError):
            solve(a,b,np.array([1.,0.,2.]))

    def test_sensitivity_formula_and_weights(self):
        rng = np.random.default_rng(10)
        a = np.c_[np.ones(120),rng.normal(size=(120,4))]
        b = a @ np.array([1.,2.,-1.,.5,3.]) + rng.normal(size=120)
        x = solve(a,b)
        opt = loss(a,b,x)
        s, alphas = empirical_sensitivities(a,b,np.random.default_rng(9),opt)
        self.assertEqual(len(alphas),5)
        self.assertTrue(2-1e-9 <= s.sum() <= 6+1e-9)
        self.assertTrue(np.all(s>0))
        p = s/s.sum()
        np.testing.assert_allclose(np.sum(p/(17*p)),len(a)/17)
        As,bs,w = coreset_sample(a,b,17,np.random.default_rng(4),s)
        self.assertEqual(As.shape,(17,5))
        self.assertEqual(bs.shape,(17,))
        self.assertTrue(np.all(w>0))
        # Exact expectation of a single reweighted outer product, summed over m draws.
        D=np.c_[a,b]
        expected=np.einsum("i,ij,ik->jk",p*(17/(17*p)),D,D)
        np.testing.assert_allclose(expected,D.T@D)

    def test_gap_definitions_and_rank_deficiency(self):
        a=np.array([[1.,1.,0.],[1.,0.,1.],[1.,1.,0.],[1.,0.,1.]])
        b=np.array([1.,2.,3.,4.])
        x=solve(a,b)
        y=x+np.array([2.,-2.,-2.])
        self.assertAlmostEqual(output_difference(a,x,y),0.)
        opt=loss(a,b,x)
        mean,raw,same=test_gaps(a[:2],b[:2],x,opt,len(a),x)
        self.assertAlmostEqual(mean,abs(loss(a[:2],b[:2],x)/2/(opt/4)-1))
        self.assertAlmostEqual(raw,abs(loss(a[:2],b[:2],x)/opt-1))
        self.assertAlmostEqual(same,0.)

    def test_validation_selection_is_reproducible(self):
        rng=np.random.default_rng(11)
        a=np.c_[np.ones(150),rng.normal(size=(150,3))]
        b=a@np.array([1.,2.,3.,4.])+rng.normal(size=150)
        args=(a[:100],b[:100],a[100:],b[100:],[20,40,60,80,90])
        m,met,r=validation_size(*args)
        m2,met2,r2=validation_size(*args)
        self.assertEqual((m,met),(m2,met2))
        pd.testing.assert_frame_equal(r,r2)
        self.assertEqual(len(r),25)
        eligible=r.groupby("m")["relative_change"].median()
        expected=eligible[eligible<=.01]
        self.assertEqual(m,int(expected.index.min()) if len(expected) else 90)

if __name__=="__main__":
    unittest.main()
