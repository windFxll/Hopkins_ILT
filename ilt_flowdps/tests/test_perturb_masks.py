import unittest
import numpy as np
from scipy import ndimage as ndi
from ilt_flowdps.benchmark.perturb_masks import variants,small
from ilt_flowdps.physics.geometry import disk
from ilt_flowdps.benchmark.estimate_timing import wait_count

class PerturbTests(unittest.TestCase):
    def test_connectivity_and_frame(self):
        x=np.zeros((64,64),bool)
        x[10:20,10:20]=True
        x[20,20]=True
        x[0,40]=True
        self.assertEqual(small(x,2,1).sum(),1)
        self.assertEqual(small(x,2,2).sum(),0)

    def test_disk_operations_and_independent_variants(self):
        x=np.random.default_rng(3).random((64,64))>.7
        x[10:45,10:45]=True
        data=dict(variants(x))
        self.assertEqual(len(data),26)
        np.testing.assert_array_equal(data["raw"],x)
        for r in (2,5,10):
            padded=np.pad(x,40,mode="wrap")
            expected=ndi.binary_opening(padded,structure=disk(r))[40:-40,40:-40]
            np.testing.assert_array_equal(expected,data[f"open_{r}"])
        self.assertTrue(np.all(data["open_5"]<=x))
        self.assertTrue(np.all(data["close_5"]>=x))

    def test_wait_counts(self):
        def count(family,k,j,n):
            return wait_count(dict(family=family,nfe=k,inner=j,tv_steps=n))
        self.assertEqual(count("proxy",0,0,150),450)
        self.assertEqual(count("sft",8,3,0),88)
        self.assertEqual(count("sft",8,3,36),197)
        self.assertEqual(count("bbdm",2,0,24),77)
        with self.assertRaises(ValueError):
            count("sft",8,10,0)
