"""Attach explicit no-preference source/outcome evidence to every catalog task."""
import json
import shutil
import hashlib
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def attach_no_pref(catalog,out,cases,media,inspect_h5,probe_video):
    out.mkdir(parents=True,exist_ok=True)
    cache={}

    def baseline(mid,existing=None):
        cache_key=(mid,existing)
        if cache_key in cache:
            return cache[cache_key]
        record=dict(mission=mid,available=False,source=None,episodes=0,
                    successes=None,failures=None,unknown=None,raw_generation_sr=None,
                    video=None,poster=None,curve_data=None)
        report_path=cases/f'{mid}.json'
        report=json.loads(report_path.read_text()) if report_path.is_file() else None
        if report and report.get('source'):
            p=ROOT/report['source']
            record.update(available=p.is_file(),source=str(p.relative_to(ROOT.parent)),
                episodes=report['recorded_attempts'],successes=report['successes'],
                failures=report['failures'],unknown=0,generation=report,
                outcome_evidence='Explicit generation outcome, checked against stored dones.',
                raw_generation_sr=(report['successes']/report['recorded_attempts'] if report['complete'] else None))
            log=ROOT/report['log']
            bddl_match=re.findall(r'\[NaiveAnchor\] Using layout.bddl_file \(skip bddl_path.txt\): (.+)',log.read_text(errors='replace'))
            if bddl_match:
                bddl=Path(bddl_match[-1].strip())
                if not bddl.is_absolute():   # 2026-12-07: a run started inside LIBERO/ logs the bddl relative to it
                    bddl=ROOT/'LIBERO'/bddl
                if bddl.is_file():
                    record['generation_bddl']=dict(source=str(bddl.relative_to(ROOT)),
                        sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),text=bddl.read_text())
        else:
            p=ROOT.parent/existing if existing else ROOT/'VLA_data/SinglePref_naive'/f'Mission_{mid}.hdf5'
            if p.is_file():
                evidence=inspect_h5(str(p))
                record.update(available=True,source=evidence['source'],episodes=evidence['episodes'],
                    successes=evidence['done_positive'],unknown=evidence['done_zero']+evidence['done_missing'],
                    outcome_evidence='Stored done flags only. Zero/missing flags are unknown, not asserted failures.',
                    stored_evidence=evidence)
        rendered_path=media/f'{mid}.json'
        if rendered_path.is_file():
            rendered=json.loads(rendered_path.read_text())
            if rendered['status']=='ok' and probe_video(media/rendered['video'])['valid']:
                for k in ('video','poster'):
                    rel=Path('no_pref_media')/rendered[k]
                    dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(media/rendered[k],dst)
                    record[k]=str(rel)
                curves=media/'curves/no_pref'/f'{mid}.json'
                if curves.exists() and rendered.get('curve_status')=='exported':
                    curve_record=json.loads(curves.read_text())
                    for c in curve_record['curves']:
                        cfg=ROOT/c['config'];src=ROOT.parent/c['source']
                        assert c['endpoint_matches_video'], f'No-pref curve endpoint mismatch: {mid}'
                        assert hashlib.sha256(cfg.read_bytes()).hexdigest()==c['config_sha256'], f'Stale no-pref metric: {mid}'
                        assert src.stat().st_size==c['source_bytes'] and src.stat().st_mtime_ns==c['source_mtime_ns'], f'Stale no-pref source: {mid}'
                    rel=Path('no_pref_curves')/curves.name
                    (out/rel).parent.mkdir(exist_ok=True)
                    shutil.copy2(curves,out/rel);record['curve_data']=str(rel)
                record['displayed_outcomes']=[r['label'] for r in rendered['rows']]
                record['final']=rendered['final']
        cache[cache_key]=record
        return record

    for task in catalog['tasks']:
        rows=task['rows']
        explicit=[r for r in rows if r['label'] in ('WITHOUT PREFERENCE','NO PREFERENCE','NO PREFERENCE GIVEN')]
        if explicit:
            selected=[(r['mission'].split(' (')[0],r['source']) for r in explicit]
        elif task['suite']=='conflict' and task['condition']=='task+P':
            # The corresponding task+null condition uses this same task-following source.
            selected=[(rows[0]['mission'],rows[0]['source'])]
        elif task['suite']=='conflict' and task['condition']=='P1+P2':
            selected=[(r['mission'],None) for r in rows]
        else:
            selected=[(rows[0]['mission'].split(' (')[0],None)] if rows else []
        task['no_preference']=[baseline(mid,p) for mid,p in selected]
        task['no_preference_available']=bool(selected) and all(x['available'] for x in task['no_preference'])
        if task['no_preference_available'] and (task['missing_rows'] or (task.get('note') or '').startswith('No no-preference rollout:')):
            task['gallery_note']=task.get('note')
            task['note']='The main gallery clip retains its original selection. Corresponding no-preference data, including recorded failures, are available in the comparison section.'
    catalog['no_preference_summary']=dict(
        tasks_with_sources=sum(t['no_preference_available'] for t in catalog['tasks']),
        total_tasks=len(catalog['tasks']),
        newly_generated_missions=len({x['mission'] for x in cache.values() if x.get('generation')}),
        interpretation='Baselines may be reused across task conditions. New batches include failures; existing stored counts are not raw generation SR.')
