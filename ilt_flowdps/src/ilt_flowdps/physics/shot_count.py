"""CPU minimum overlapping rectangle cover, following LithoGRPO's shot proxy.

Adapted from https://github.com/laiyao1/LithoGRPO at 41fa84a (MIT, Yao Lai).
See third_party/LithoGRPO_LICENSE.txt. Uses existing SciPy/HiGHS instead of
PuLP/CBC. Only a proven optimal integer solution is returned as shot_count.
The optional upstream-code mode retains the published rectangle-span bug;
paper-valid corrects it and verifies that no clear pixel is written.

MIT License

Copyright (c) 2026 Yao Lai

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from dataclasses import dataclass
from time import perf_counter
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class ShotConfig:
    size: int = 256
    time_limit: float = 30.0
    mode: str = "paper-valid"

    def __post_init__(self):
        if type(self.size) is not int or self.size < 1:
            raise ValueError("Shot size must be a positive integer")
        if not math.isfinite(self.time_limit) or self.time_limit <= 0:
            raise ValueError("Shot time limit must be positive and finite")
        if self.mode not in ("paper-valid", "upstream-code"):
            raise ValueError("Shot mode must be paper-valid or upstream-code")


def shot_contract(config):
    return dict(version=1,metric="minimum_overlapping_rectangle_cover",mode=config.mode,
                resolution=[config.size,config.size],resize="nearest_floor_indices",
                foreground="opaque_feature_1",solver="scipy.optimize.milp/HiGHS",
                optimal_only=True,time_limit_seconds=config.time_limit,
                upstream="laiyao1/LithoGRPO@41fa84a0ab7b54b4651c295cf3b554da1f55ba70",
                upstream_eval_resolution=256,
                deviation="rectangle spans corrected" if config.mode=="paper-valid" else "published spans retained")


def resize_binary(mask, size):
    mask=np.asarray(mask)
    if mask.ndim!=2 or not all(mask.shape) or not np.isfinite(mask).all() or not np.isin(mask,[0,1]).all():
        raise ValueError("Shot input must be a nonempty 2D binary feature-high mask")
    y=np.arange(size,dtype=np.int64)*mask.shape[0]//size
    x=np.arange(size,dtype=np.int64)*mask.shape[1]//size
    return mask[np.ix_(y,x)].astype(bool)


def rectangles(mask, mode):
    height=np.zeros(mask.shape[1],dtype=np.int32)
    result=set()
    for row in range(mask.shape[0]):
        height=np.where(mask[row],height+1,0)
        stack=[]
        for col in range(mask.shape[1]+1):
            current=int(height[col]) if col<mask.shape[1] else 0
            start=col
            while stack and current<stack[-1][1]:
                start,h=stack.pop()
                left=(stack[-1][0]+1 if stack else 0) if mode=="upstream-code" else start
                result.add((row-h+1,left,h,col-left))
            if mode=="upstream-code" or (current>0 and (not stack or current>stack[-1][1])):
                stack.append((start,current))
    # Prune contained rectangles in descending area order, with deterministic ties.
    candidates=sorted(result,key=lambda r:(-r[2]*r[3],*r))
    kept=np.empty((len(candidates),4),dtype=np.int32)
    n=0
    for y,x,h,w in candidates:
        previous=kept[:n]
        contained=np.any((previous[:,0]<=y)&(previous[:,1]<=x)
                         &(previous[:,0]+previous[:,2]>=y+h)&(previous[:,1]+previous[:,3]>=x+w))
        if not contained:
            kept[n]=(y,x,h,w);n+=1
    return kept[:n]


def coverage(mask, boxes):
    diff=np.zeros((mask.shape[0]+1,mask.shape[1]+1),dtype=np.int32)
    for y,x,h,w in boxes:
        diff[y,x]+=1;diff[y+h,x]-=1;diff[y,x+w]-=1;diff[y+h,x+w]+=1
    return diff.cumsum(0).cumsum(1)[:-1,:-1]>0


def covering_constraints(mask, boxes):
    row_boxes=[[] for _ in range(mask.shape[0])]
    for i,(y,x,h,w) in enumerate(boxes):
        for row in range(y,y+h):row_boxes[row].append(i)
    groups=set()
    for row,indices in enumerate(row_boxes):
        events={}
        for i in indices:
            x=int(boxes[i,1]);end=x+int(boxes[i,3])
            events.setdefault(x,[]).append((i,True));events.setdefault(end,[]).append((i,False))
        # Include foreground boundaries: background may be spanned in upstream-code mode.
        changes=np.diff(np.r_[False,mask[row],False].astype(np.int8))
        for x in np.flatnonzero(changes):events.setdefault(int(x),[])
        active=set()
        for x in sorted(events):
            for i,add in events[x]:
                if add:active.add(i)
                else:active.remove(i)
            if x<mask.shape[1] and mask[row,x]:
                if not active:raise ValueError("A foreground interval has no covering rectangle")
                groups.add(tuple(sorted(active)))
    groups=sorted(groups)
    counts=np.array([len(group) for group in groups],dtype=np.int32)
    row=np.repeat(np.arange(len(groups),dtype=np.int32),counts)
    col=np.fromiter((i for group in groups for i in group),dtype=np.int32,count=int(counts.sum()))
    matrix=coo_matrix((np.ones(len(col)),(row,col)),shape=(len(groups),len(boxes))).tocsc()
    return matrix


def count_shots(mask, config=ShotConfig()):
    started=perf_counter()
    mask=resize_binary(mask,config.size)
    if not mask.any():
        return dict(shot_count=0,shot_status="optimal",shot_upper_bound=0,shot_lower_bound=0,
                    shot_mip_gap=0.,shot_candidates=0,shot_constraints=0,shot_invalid_candidates=0,
                    shot_selected_clear_pixels=0,shot_seconds=perf_counter()-started)
    boxes=rectangles(mask,config.mode)
    integral=np.pad(mask.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
    y,x,h,w=boxes.T
    pixels=integral[y+h,x+w]-integral[y,x+w]-integral[y+h,x]+integral[y,x]
    invalid=int(np.count_nonzero(pixels!=h*w))
    if config.mode=="paper-valid" and invalid:
        raise AssertionError("Rectangle candidate spans clear pixels")
    if not coverage(mask,boxes)[mask].all():raise AssertionError("Candidates fail to cover the mask")
    matrix=covering_constraints(mask,boxes)
    result=milp(np.ones(len(boxes)),integrality=np.ones(len(boxes),dtype=np.uint8),
                bounds=Bounds(0,1),constraints=LinearConstraint(matrix,1,np.inf),
                options=dict(time_limit=config.time_limit,mip_rel_gap=0.,presolve=True))
    upper=clear=None
    if result.x is not None:
        if not np.allclose(result.x,np.rint(result.x),atol=1e-6,rtol=0):
            raise FloatingPointError("Nonintegral shot incumbent")
        selected=boxes[result.x>.5]
        written=coverage(mask,selected)
        if not written[mask].all():raise AssertionError("Selected shots leave foreground unwritten")
        clear=int(np.count_nonzero(written&~mask))
        if config.mode=="paper-valid" and clear:raise AssertionError("Selected shots write clear pixels")
        upper=len(selected)
    optimal=result.status==0
    if optimal and upper is None:raise RuntimeError("Optimal status without a shot solution")
    lower=getattr(result,"mip_dual_bound",None)
    gap=getattr(result,"mip_gap",None)
    return dict(shot_count=upper if optimal else None,
                shot_status="optimal" if optimal else "time_limit" if result.status==1 else f"solver_status_{result.status}",
                shot_upper_bound=upper,shot_lower_bound=float(lower) if lower is not None else None,
                shot_mip_gap=float(gap) if gap is not None else None,shot_candidates=len(boxes),
                shot_constraints=matrix.shape[0],shot_invalid_candidates=invalid,
                shot_selected_clear_pixels=clear,shot_seconds=perf_counter()-started)
