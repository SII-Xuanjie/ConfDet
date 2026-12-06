import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from safetensors.torch import save_file, load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from evaluation import ms_coco_style2_coco_metrics as metrics
from evaluation import inference_text_prompt_score as inference
from evaluation import inference_grounding_dino as teacher
from calibration import conditional_shift_analysis as csa
from calibration import conditioned_calibration as calibration
from calibration import hierarchical_conditioned_calibration as hierarchical
from confdet_model import parser
from confdet_model.tasks import TASK_CONFIGS, TaskType
from tools import patch_score_tokens as patch
from tools import assign_gt_confidence as assign

checks = []
def check(name, condition):
    assert condition, name
    checks.append(name)

def command(script, *args):
    result = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT,
                            text=True, capture_output=True, env=os.environ)
    assert result.returncode == 0, (script, result.stdout, result.stderr)
    return result

def jsonl(path, values):
    path.write_text(''.join(json.dumps(value) + '\n' for value in values))

def run_checks():
    checks.clear()
    check('score_1 is one percent in evaluation', metrics.parse_confidence({'score': 1}, True, .2, 100)[0] == .01)
    check('score_1 is one percent in calibration', csa.normalize_score(1, 100, .2) == .01)
    check('probabilities require explicit scale', csa.normalize_score(.5, 1, .2) == .5)
    check('full inference sentinel keeps all records', inference.select_entries([1, 2, 3], -1, -1) == [1, 2, 3])
    text = '<|object_ref_start|>cat<|object_ref_end|><|box_start|>\n<0><0><999><999><score_1><|box_end|>'
    check('inference parser returns pixel boxes and score tokens', inference.parse_prediction(text, 400, 200)['cat'][0] == {'bbox': [0., 0., 400., 200.], 'score': 1})
    check('wrapper parser agrees with inference', parser.parse_standard_prediction(text, 400, 200)['cat'][0]['score'] == 1)
    check('wrapper default prompt asks for scores', '<score_xx>' in TASK_CONFIGS[TaskType.DETECTION].prompt_template)
    check('isotonic pooled block transforms training samples', np.allclose(hierarchical.fit_isotonic(np.array([.1,.2,.3,.4]),np.array([0,1,0,1])).transform(np.array([.1,.2,.3,.4])), [0,.5,.5,1]))

    with tempfile.TemporaryDirectory(prefix='confdet-eval-test-') as directory:
        tmp = Path(directory)
        records = [
            {'image_name': 'a/shared.jpg', 'annotation': {'boxes': [{'bbox':[0,0,10,10],'phrase':'cat'}]}},
            {'image_name': 'b/shared.jpg', 'annotation': {'boxes': [{'bbox':[0,0,100,100],'phrase':'dog'}]}},
            {'image_name': 'negative.jpg', 'annotation': {'boxes': []}},
        ]
        jsonl(tmp/'target.jsonl', records)
        for record in records:
            path = tmp / 'images' / record['image_name']
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (100, 100)).save(path)
        command('evaluation/prepare_target_format_eval_jsonl.py','--input-jsonl',tmp/'target.jsonl', '--eval-jsonl',tmp/'eval.jsonl','--gt-jsonl',tmp/'gt.jsonl','--dataset-name','synthetic','--image-root-dir',tmp/'images','--strict-images')
        checks.append('relative image checks use the image root')
        prepared = [json.loads(line) for line in (tmp/'eval.jsonl').read_text().splitlines()]
        check('negative images are retained', len(prepared) == 3)
        check('query categories are dataset-wide', all(record['categories'] == ['cat','dog'] for record in prepared))
        meta = metrics.build_instances_from_gt_jsonl(str(tmp/'gt.jsonl'))
        check('colliding basenames do not create ambiguous aliases', 'shared.jpg' not in meta['image_path_to_id'])
        predictions = [{'image_path': row['image_path'], 'extracted_predictions': {name:[{'bbox':bbox, 'score':95} for bbox in boxes] for name, boxes in row['gt'].items()}} for row in prepared]
        jsonl(tmp/'pred.jsonl', predictions)
        command('evaluation/ms_coco_style2_coco_metrics.py', '--pred_jsonl',tmp/'pred.jsonl','--gt_jsonl',tmp/'gt.jsonl','--save_json',tmp/'metrics.json')
        reported = json.loads((tmp/'metrics.json').read_text())
        check('exact path image matching keeps both basename collisions', reported['convert_stats']['images_in_tsv'] == 3)
        check('official COCO small/large metrics do not count other-scale matches as false positives', all(abs(reported['metrics'][name]-1)<1e-8 for name in ['mAP','AP_s','AP_l']))
        check('COCO maxDets default is 100', reported['evaluation_protocol']['max_dets_per_image_category'] == 100)
        command('evaluation/ms_coco_style2_coco_metrics.py', '--pred_jsonl',tmp/'pred.jsonl','--gt_jsonl',tmp/'gt.jsonl','--max_dets',1000,'--save_json',tmp/'metrics1000.json')
        check('maxDets 1000 is selectable', json.loads((tmp/'metrics1000.json').read_text())['evaluation_protocol']['max_dets_per_image_category'] == 1000)
        empty = [dict(record, extracted_predictions={}) for record in predictions]
        jsonl(tmp/'empty.jsonl', empty)
        command('evaluation/ms_coco_style2_coco_metrics.py', '--pred_jsonl',tmp/'empty.jsonl','--gt_jsonl',tmp/'gt.jsonl','--save_json',tmp/'empty_metrics.json')
        check('empty detector predictions evaluate to zero AP', json.loads((tmp/'empty_metrics.json').read_text())['metrics']['mAP'] == 0)

        records = [{'image_path': f'image_{i}.jpg', 'gt': {'cat': [[0,0,10,10]]},
                    'extracted_predictions': {'cat': [{'bbox':[0,0,10,10], 'score':80}, {'bbox':[20,20,30,30], 'score':20}]}} for i in range(20)]
        jsonl(tmp/'calibration.jsonl', records)
        command('calibration/conditioned_calibration.py','--pred_jsonl',tmp/'calibration.jsonl','--output_prefix',tmp/'fit','--output_score_scale','prob')
        summary = json.loads((tmp/'fit.summary.json').read_text())
        check('paper calibration uses 20% fit and 80% held out', summary['num_fit_images'] == 4 and summary['num_eval_images'] == 16)
        output = [json.loads(line) for line in (tmp/'fit.jsonl').read_text().splitlines()]
        check('calibration output contains only held-out images', len(output) == 16)
        independently = csa.summarize_metrics(csa.build_prediction_samples(output,.5,1,.2,[20,50]),10)
        check('probability output ECE uses scale 1', abs(summary['overall_after']['ece']-independently['ece']) < 1e-12)
        no_gt = [{key:value for key,value in row.items() if key != 'gt'} for row in records]
        jsonl(tmp/'no_gt.jsonl', no_gt)
        refused = subprocess.run([sys.executable,str(ROOT/'calibration/conditioned_calibration.py'),'--pred_jsonl',str(tmp/'no_gt.jsonl'),'--output_prefix',str(tmp/'invalid')],capture_output=True,text=True)
        check('calibration cannot silently fit without labels', refused.returncode != 0 and 'requires a gt' in refused.stderr)
        new_data = [dict(records[0], image_path='unseen.jpg')]
        jsonl(tmp/'new.jsonl', new_data)
        command('calibration/conditioned_calibration.py','--mode','apply_only','--pred_jsonl',tmp/'new.jsonl','--model_json',tmp/'fit.model.json','--output_prefix',tmp/'applied')
        check('frozen calibration applies to separate images', (tmp/'applied.jsonl').exists())
        overlap = subprocess.run([sys.executable,str(ROOT/'calibration/conditioned_calibration.py'),'--mode','apply_only','--pred_jsonl',str(tmp/'calibration.jsonl'),'--model_json',str(tmp/'fit.model.json'),'--output_prefix',str(tmp/'overlap')],capture_output=True,text=True)
        check('test evaluation rejects fit image overlap', overlap.returncode != 0 and 'overlaps' in overlap.stderr)
        command('calibration/hierarchical_conditioned_calibration.py','--pred_jsonl',tmp/'calibration.jsonl','--output_prefix',tmp/'hier','--output_score_scale','prob')
        check('optional hierarchical calibration also reports held-out data', json.loads((tmp/'hier.summary.json').read_text())['evaluation_scope'] == 'held_out')

        base_map = {f'<score_{i}>':i for i in range(101)} | {f'<{i}>':101+i for i in range(1000)}
        swapped = dict(base_map); swapped['<score_1>'], swapped['<score_2>'] = swapped['<score_2>'], swapped['<score_1>']
        try:
            patch.ensure_same_mapping(swapped, base_map)
            raise AssertionError('mapping swap not caught')
        except ValueError:
            checks.append('token mapping rejects swapped IDs with the same ID set')
        save_file({'embed':torch.zeros(4,2),'head':torch.zeros(4,2),'unrelated':torch.ones(1)},str(tmp/'base.safetensors'))
        save_file({'embed':torch.full((4,2),2.)},str(tmp/'conf1.safetensors'))
        save_file({'head':torch.full((4,2),3.)},str(tmp/'conf2.safetensors'))
        patch.patch_shard(tmp/'base.safetensors',{'embed':tmp/'conf1.safetensors','head':tmp/'conf2.safetensors'},tmp/'patched.safetensors',[1,2])
        result = load_file(str(tmp/'patched.safetensors'))
        check('score patch supports different source sharding and preserves other rows', result['embed'][1,0] == 2 and result['head'][1,0] == 3 and result['embed'][0,0] == 0 and result['unrelated'][0] == 1)

        class FakeProcessor:
            def __call__(self, **kwargs): return {'input_ids':torch.tensor([[1]]), 'pixel_values':torch.zeros(1,3,10,10)}
            def post_process_grounded_object_detection(self,*args,**kwargs):
                return [{'boxes':torch.tensor([[1.,2.,8.,9.]]),'scores':torch.tensor([.73]),'text_labels':['cat']}]
        class FakeModel(torch.nn.Module):
            def __init__(self): super().__init__(); self.weight=torch.nn.Parameter(torch.zeros(1))
            def forward(self,**kwargs): return object()
        detection,_,_ = teacher.detect_with_grounding_dino(FakeModel(),FakeProcessor(),Image.new('RGB',(10,10)),['cat'],SimpleNamespace(box_threshold=.25,text_threshold=.25))
        check('Grounding DINO teacher output converts probability to score tokens', abs(detection['cat'][0]['score']-73) < 1e-3)
        gt = {'boxes':[{'phrase':'cat','bbox':[1,2,8,9]}, {'phrase':'dog','bbox':[0,0,3,3]}]}
        assigned,matched,unmatched = assign.assign_scores_to_line(gt,{'cat':[{'bbox':[1,2,8,9],'score':73}]},.5,random.Random(42),20,50,0,False,False)
        check('GT matching preserves GT boxes and teacher scores plus low unmatched scores', matched == 1 and unmatched == 1 and assigned['boxes'][0]['score'] == 73 and 20 <= assigned['boxes'][1]['score'] <= 50 and assigned['boxes'][0]['bbox'] == [1,2,8,9])

    return len(checks)


class EvaluationTests(unittest.TestCase):
    def test_evaluation_pipeline(self):
        self.assertGreaterEqual(run_checks(), 28)


if __name__ == "__main__":
    unittest.main()
