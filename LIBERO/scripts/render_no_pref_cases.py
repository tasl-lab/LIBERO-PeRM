#!/usr/bin/env python3
"""Render first recorded success/failure of each supplementary no-pref mission."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import h5py
import render_task_gallery as gallery
from export_gallery_curves import export_one

ROOT = Path(__file__).resolve().parents[2]

def render_case(args):
    report_path, output = map(Path,args)
    report = json.loads(report_path.read_text())
    mid = report['mission']
    result_path = output/f'{mid}.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result['status']=='ok' and result.get('curve_status')=='exported':
            return dict(mission=mid,status='ok',curve_status='exported',cached=True)
    if not report['source']:
        return dict(mission=mid,status='no_recorded_rollouts')
    rows=[]
    for success in (True,False):
        episode=next((e for e in report['episodes'] if e['success']==success),None)
        if episode is None:
            continue
        p=output/'selected'/f'{mid}_{"success" if success else "failure"}.hdf5'
        p.parent.mkdir(exist_ok=True)
        with h5py.File(ROOT/report['source']) as src,h5py.File(p,'w') as dst:
            src.copy(src['data'][episode['demo']],dst.create_group('data'),name='demo_0')
        rows.append(gallery.row('NO PREF: TASK SUCCESS' if success else 'NO PREF: TASK FAILURE',str(p),mid))
    cfg=gallery.info(mid)
    spec=gallery.spec('no_pref',mid,'No-preference rollout outcomes',gallery.task_text(cfg),rows,
                      gallery.metrics_of(mid),note='Recorded task outcome; preference satisfaction is a separate measure.')
    result=gallery.render((spec,str(output)))
    result['generation']=report
    if result['status']=='ok':
        curve_result=export_one((result,str(output/'curves')))
        result['curve_status']=curve_result['status']
    result_path.write_text(json.dumps(result,indent=2))
    return dict(mission=mid,status=result['status'],curve_status=result.get('curve_status'),reason=result.get('reason'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases',type=Path,default=ROOT/'.local/demo_repair/no_pref_cases')
    ap.add_argument('--out',type=Path,default=ROOT/'.local/demo_repair/no_pref_media')
    ap.add_argument('--workers',type=int,default=2)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    paths=[p for p in a.cases.glob('*.json') if p.stem!='progress']
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(render_case,[(str(p),str(a.out)) for p in paths]):
            print(json.dumps(result),flush=True)
