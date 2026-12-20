"""CPU-only small-grid checks of the experiment design, rollouts, reprints and reports."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from hopkins.config import OpticsConfig
from hopkins.socs.imaging import SocsImaging

from ilt_flowdps.benchmark import paper, paper_report
from ilt_flowdps.benchmark.paper_plan import design, BASE, regression_model
from ilt_flowdps.benchmark.report import save_binary
from ilt_flowdps.data.validation import sha256
from ilt_flowdps.benchmark.validation_config import ValidationConfig as SFTConfig


class Prior(torch.nn.Module):
    def forward(self, x, t):
        return 0.1*x


class Bridge(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.denoise_fn = torch.nn.Identity()


class PaperTests(TestCase):
    def setUp(self):
        self.cfg = json.loads((BASE/"configs/paper.json").read_text())
        self.cfg.update(shot_size=16, bootstrap_repeats=50)

    def test_budgets(self):
        cases = design(self.cfg,["nominal","transfer"],True,True)
        self.assertEqual(len(cases),50)
        main = {v.key:v for v in cases if v.source=="nominal"}
        for key in ("proxy-tv24","socs-tv24","bbdm-1-tv24","regression-1-tv24",
                    "flowdps-8x3","original-8x3","sft-8x3"):
            self.assertEqual(main[key].gradients,24)
        self.assertEqual(main["sft-8x3-tv36"].gradients,60)
        self.assertTrue(all(c.solver=="socs" for c in cases if c.source!="nominal"))

    def test_supervised_contract(self):
        import runpy
        code = paper.parser().parse_args([]).unet
        if not code.is_file():
            self.skipTest("Local supervised baseline checkout unavailable")
        model = runpy.run_path(str(code))["UNet"](base_channels=8).eval()
        x = torch.rand(1,1,32,32)
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"model.pt"
            torch.save(dict(model_config=dict(base_channels=8),model_state=model.state_dict()), file)
            loaded,_ = regression_model(file,code)
            torch.testing.assert_close(loaded(x), model(x))
            wrong = Path(tmp)/"bbdm.pt"
            torch.save(dict(process_type="bbdm_ilt_pixel_v1"),wrong)
            with self.assertRaisesRegex(ValueError,"model_config"):
                regression_model(wrong,code)

    def test_small_study(self):
        self.cfg.update(flow_steps=2,inner_steps=1,transfer_tv=2,trace_cuts=[1],save_every=1,
                        transfer_sources={"A":[0.6,0.9],"B":[0.4,0.9]},
                        nominal=dict(proxy_tv=[2],socs_tv=[2],regression_tv=[0,2],bbdm_nfe=[1],
                                     bbdm_tv=[0,2],sft_nfe=[2],sft_post_tv=[0,2]))
        cases = design(self.cfg,["nominal","transfer"],True,True)
        config = SFTConfig(device="cpu",image_size=64,
                           inner_solver="proxy-tv",flow_steps=2,inner_steps=1)
        optics = OpticsConfig(grid_size=64,pixel_size_nm=1,wavelength_nm=24,
                              source_rings=2,source_points_per_ring=8)
        op = SocsImaging(optics,"cpu",num_orders=8)
        models = dict(bbdm=Bridge(),regression=torch.nn.Identity(),original=Prior(),sft=Prior())
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = torch.zeros(64,64)
            target[10:45,20:50] = 1
            path = out/"target_1.png"
            save_binary(path,target.numpy().astype(bool))
            digest=sha256(path)
            plan=dict(samples=[dict(sample_id="1",noise_seed=2,target_sha256=digest)],
                      settings=self.cfg,bbdm=dict(seed=42),teacher_hashes={"1":digest},
                      saved_target_hashes={"1":digest},scoring={"nominal_abbe_samples":1},
                      cases=[dict(**asdict(c),key=c.key) for c in cases],strict_proxy=True,
                      proxy_checkpoint_sha256=sha256(BASE/"configs/paper.json"))
            with patch.object(paper,"bridge",side_effect=lambda m,y,**kw:y):
                paper.compute(out,(config,plan,cases,{"1":path},{"1":path},models,
                                   dict(proxy=op,socs=op)),torch.device("cpu"))
            with patch.object(paper_report,"load_optics",return_value=dict(proxy=op,socs=op)), \
                    patch.dict(paper_report.WEIGHTS,proxy="paper.json"):
                paper_report.analyze(out,BASE/"configs")
            report=next(out.glob("analysis-*"))
            table=paper_report.records(report/"summary.csv")
            self.assertEqual(len(table),len(cases)+1)
            cut = next(r for r in table if r["method"]=="proxy-tv2-at1")
            self.assertEqual(cut["optical_gradients"],"1")
            self.assertEqual({r["scorer"] for r in table if r["source"]!="nominal"},{"Abbe"})
            self.assertTrue((report/"tradeoffs.png").exists())
            self.assertTrue((report/"paired_ci.csv").exists())
            self.assertTrue((report/"time_matched.csv").exists())
            self.assertTrue((report/"abbe_audit.csv").exists())
            self.assertEqual(len(paper_report.records(out/"nominal/1/sft-2x1/snapshots.csv")),2)
            self.assertTrue((out/"nominal/1/sft-2x1-tv2/best_mask.png").exists())
