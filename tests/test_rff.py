"""Dense kernel oracles for the serial RFF permutation evaluator."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from methods.rff import core
from methods.rff.mmd import RFFMMDPreprocessor
from utils.common import make_label_matrix


class RffTests(unittest.TestCase):
    def test_features_match_trigonometric_map(self):
        Z=np.random.default_rng(80).normal(size=(37,3))
        for kernel in ('gaussian','laplace'):
            params={'lambdas':[.6,.9,1.3]} if kernel=='gaussian' else {'sigma':[.6,.9,1.3]}
            pre=RFFMMDPreprocessor(Z,kernel=kernel,num_features=17,**params)
            projected=Z@pre.omegas.T
            expected=np.concatenate((np.cos(projected),np.sin(projected)),axis=1)/np.sqrt(17)
            np.testing.assert_allclose(pre.features,expected,rtol=2e-13,atol=2e-13)

    def test_u_and_v_statistics_match_dense_kernel_sums_for_each_label_row(self):
        for n,m in ((2,3),(7,13),(13,7),(16,16)):
            Z=np.random.default_rng(80+n).normal(size=(n+m,3))
            H=make_label_matrix(n,m,99,rng=29)
            for kernel in ('gaussian','laplace'):
                for stat_type in ('U','V'):
                    with self.subTest(n=n,m=m,kernel=kernel,stat_type=stat_type):
                        pre=RFFMMDPreprocessor(Z,kernel=kernel,num_features=17,stat_type=stat_type)
                        K=pre.features@pre.features.T
                        if stat_type=='U': np.fill_diagonal(K,0.0)
                        expected=[]
                        for labels in H:
                            aa=K[np.ix_(labels,labels)].sum()
                            bb=K[np.ix_(~labels,~labels)].sum()
                            ab=K[np.ix_(labels,~labels)].sum()
                            expected.append(aa/(n*(n-1) if stat_type=='U' else n*n)
                                            +bb/(m*(m-1) if stat_type=='U' else m*m)
                                            -2*ab/(n*m))
                        np.testing.assert_allclose(pre.mmd_permutations(H,n,m)[0],expected,
                                                   rtol=2e-12,atol=2e-14)

    def test_native_entry_point_checks_feature_and_group_dimensions(self):
        features=np.ones((6,4))
        H=make_label_matrix(3,3,2,rng=2).astype(np.uint8)
        for n,m,code in ((0,6,1),(3,2,1),(1,5,0),(3,3,2)):
            with self.assertRaises(ValueError): core.permutation_stats(features,H,n,m,code)
        with self.assertRaises(ValueError): core.permutation_stats(features,H[:,:-1].copy(),3,3,0)


if __name__=='__main__':
    unittest.main()
