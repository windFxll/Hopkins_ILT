"""CPU offline manifest pairing, file integrity, summary and output safeguards."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from contextlib import redirect_stdout
import io
import unittest
import uuid

import numpy as np
from PIL import Image

from ilt_flowdps.benchmark.score_shots import load_manifest,main,summarize


class ScoreShotsTests(unittest.TestCase):
    def setUp(self):
        self.root=Path('work/shot_count_tests')/uuid.uuid4().hex
        (self.root/'masks').mkdir(parents=True)
        self.path=self.root/'input.json'
        records=[]
        for method in ('sft','tv'):
            path=self.root/'masks'/f'{method}.png'
            Image.fromarray(np.array([[0,255,0],[0,0,0],[255,255,255]],dtype=np.uint8)).save(path)
            records.append(dict(sample_id='1',method=method,budget=3,mask_path=f'masks/{method}.png',
                                input_sha256=sha256(path.read_bytes()).hexdigest(),printed_iou=.9,optimization_seconds=1.))
        self.record=dict(cohort_ids=['1'],records=records)
        self.path.write_text(json.dumps(self.record))

    def test_offline_pipeline_reports_exact_paired_counts_and_refuses_overwrite(self):
        args=['--manifest',str(self.path),'--output',str(self.root/'scores'),'--size','3',
              '--modes','paper-valid','upstream-code']
        with redirect_stdout(io.StringIO()):main(args)
        with (self.root/'scores/summary.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),4)
        for row in rows:
            self.assertEqual(float(row['mean_shots']),3 if row['mode']=='paper-valid' else 2)
            self.assertEqual(int(row['optimal_samples']),1)
        self.assertEqual(json.loads((self.root/'scores/run_status.json').read_text())['status'],'complete')
        with self.assertRaisesRegex(ValueError,'fresh'):main(args)

    def test_changed_masks_and_different_cohorts_are_rejected(self):
        self.record['cohort_ids'].append('2')
        self.path.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError,'same cohort'):load_manifest(self.path)
        self.record['cohort_ids']=['1']
        self.record['records'][0]['input_sha256']='wrong'
        self.path.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError,'hash mismatch'):load_manifest(self.path)

    def test_no_mean_is_reported_for_a_missing_or_nonoptimal_target(self):
        row=dict(method='sft',budget=3,mode='paper-valid',shot_status='time_limit',shot_count=None,
                 printed_iou=.9,optimization_seconds=1.,shot_seconds=.1,shot_selected_clear_pixels=0)
        self.assertIsNone(summarize([row],1)[0]['mean_shots'])
        row.update(shot_status='optimal',shot_count=3)
        self.assertIsNone(summarize([row],2)[0]['mean_shots'])


if __name__=='__main__':unittest.main()
