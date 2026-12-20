"""CPU invariants for overlapping shots, upstream compatibility and resolution."""

from dataclasses import replace
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch

from ilt_flowdps.physics.shot_count import ShotConfig,count_shots,rectangles,resize_binary


def exhaustive(mask):
    # Independent minimum cover over ALL foreground-only rectangles on a tiny grid.
    coordinates=list(zip(*np.nonzero(mask)))
    if not coordinates:return 0
    index={p:i for i,p in enumerate(coordinates)}
    boxes=[]
    for y in range(mask.shape[0]):
        for x in range(mask.shape[1]):
            for y1 in range(y+1,mask.shape[0]+1):
                for x1 in range(x+1,mask.shape[1]+1):
                    if mask[y:y1,x:x1].all():
                        boxes.append(sum(1<<index[(r,c)] for r in range(y,y1) for c in range(x,x1)))
    goal=(1<<len(coordinates))-1
    costs={0:0}
    for state in range(goal+1):
        if state not in costs:continue
        for box in boxes:
            combined=state|box
            costs[combined]=min(costs.get(combined,1000),costs[state]+1)
    return costs[goal]


class ShotCountTests(unittest.TestCase):
    def test_resize_matches_authors_torch_nearest(self):
        mask=np.random.default_rng(42).integers(0,2,(17,23)).astype(bool)
        expected=torch.nn.functional.interpolate(torch.tensor(mask,dtype=torch.float32)[None,None],
                                                  size=(8,8),mode="nearest")[0,0].numpy().astype(bool)
        np.testing.assert_array_equal(resize_binary(mask,8),expected)

    def test_all_three_by_three_masks_match_exhaustive_cover(self):
        # 512 small masks exercise holes, diagonal contacts, overlaps and all boundaries.
        for bits in range(512):
            mask=np.array([(bits>>i)&1 for i in range(9)],dtype=bool).reshape(3,3)
            result=count_shots(mask,ShotConfig(size=3,time_limit=5))
            self.assertEqual(result["shot_count"],exhaustive(mask),msg=str(mask))
            self.assertEqual(result["shot_selected_clear_pixels"],0)

    def test_published_span_bug_is_explicit_not_silently_reproduced(self):
        mask=np.array([[1,0,1],[1,1,1],[0,0,0]],dtype=bool)
        valid=count_shots(mask,ShotConfig(size=3))
        upstream=count_shots(mask,ShotConfig(size=3,mode="upstream-code"))
        self.assertEqual(valid["shot_count"],3)
        self.assertEqual(upstream["shot_count"],2)
        self.assertEqual(upstream["shot_selected_clear_pixels"],1)

    def test_time_limit_is_not_reported_as_an_exact_count(self):
        mask=np.ones((2,2),dtype=bool)
        result=SimpleNamespace(status=1,x=np.ones(1),mip_dual_bound=0.,mip_gap=1.)
        with patch("ilt_flowdps.physics.shot_count.milp",return_value=result):
            value=count_shots(mask,ShotConfig(size=2))
        self.assertIsNone(value["shot_count"])
        self.assertEqual(value["shot_upper_bound"],1)
        self.assertEqual(value["shot_status"],"time_limit")

    def test_input_and_configuration_rejection(self):
        for data in (np.array([[.5]]),np.array([[np.nan]]),np.zeros((0,2))):
            with self.assertRaises(ValueError):count_shots(data)
        for args in (dict(size=0),dict(time_limit=0),dict(mode="unknown")):
            with self.assertRaises(ValueError):ShotConfig(**args)


if __name__=="__main__":unittest.main()
