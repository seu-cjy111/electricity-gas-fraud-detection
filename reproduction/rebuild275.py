"""One entry point: original platform CSV + bundled frozen275 assets -> all inputs."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,required=True,help='Folder containing train/ and test/ originalCSV files.')
    ap.add_argument('--work',type=Path,required=True,help='New output directory, or an unfinished existing build to resume.')
    ap.add_argument('--feature-python',type=Path,default=Path(sys.executable))
    ap.add_argument('--neural-python',type=Path,required=True)
    ap.add_argument('--bundle',type=Path,default=HERE/'bundle')
    ap.add_argument('--workspace',type=Path,help='Development bootstrap only. Omit in standalone distribution.')
    a=ap.parse_args();w=a.work.resolve();a.raw=a.raw.resolve()
    assert a.feature_python.is_file() and a.neural_python.is_file()
    plans=[]
    if not w.exists():
        bootstrap=['--raw',str(a.raw),'--work',str(w),'--bundle',str(a.bundle.resolve())]
        if a.workspace:bootstrap+=['--workspace',str(a.workspace.resolve())]
        plans.append((a.feature_python,'bootstrap.py',bootstrap))
        if a.workspace:plans.append((a.feature_python,'freeze_assets.py',['--workspace',str(a.workspace.resolve()),'--work',str(w)]))
    else:
        boot=json.loads((w/'bootstrap_manifest.json').read_text(encoding='utf-8'));assert Path(boot['raw']).resolve()==a.raw
    common=['--work',str(w)]
    for phase in ['corrected','customer']:plans.append((a.feature_python,'build_customer_features.py',common+['--phase',phase]))
    for role in ['train','test']:
        plans.append((a.feature_python,'build_bill_inputs.py',common+['--role',role]))
        plans.append((a.neural_python,'infer_frozen_representations.py',common+['--role',role,'--kind','attention']))
    plans.append((a.feature_python,'customer_store.py',common))
    for kind in ['tabm222','tabm244']:
        for role in ['train','test']:
            plans.append((a.neural_python,'infer_frozen_representations.py',common+['--role',role,'--kind',kind]))
        plans.append((a.neural_python,'infer_frozen_representations.py',common+['--role','test','--kind',kind,'--corrected-test']))
    plans.extend([(a.feature_python,'predict_frozen.py',common),(a.feature_python,'fuse_predictions.py',common),(a.feature_python,'write_input_catalog.py',common)])
    if (a.bundle/'expected_outputs.json').exists():plans.append((a.feature_python,'verify_build.py',common+['--expected',str((a.bundle/'expected_outputs.json').resolve())]))
    log=w.parent/(w.name+'_pipeline.log');state=w.parent/(w.name+'_pipeline_state.json')
    env=dict(os.environ,PYTHONIOENCODING='utf-8');env.pop('PYTHONPATH',None)
    for number,(python,script,arguments) in enumerate(plans,1):
        status=dict(step=number,total_steps=len(plans),script=script,arguments=arguments,time=time.strftime('%Y-%m-%d %H:%M:%S'),complete=False)
        state.write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'[{number}/{len(plans)}] {script} '+ ' '.join(arguments),flush=True)
        with log.open('a',encoding='utf-8') as stream:
            stream.write('\n'+json.dumps(status,ensure_ascii=False)+'\n');stream.flush()
            proc=subprocess.Popen([str(python),'-X','utf8','-u',str(HERE/script)]+arguments,cwd=HERE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            for line in proc.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
            code=proc.wait()
        if code:
            status.update(failed=True,exit_code=code);state.write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
            raise SystemExit(f'Step failed; safe to resume the same command after correcting the reported issue. Log: {log}')
    status.update(complete=True,finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    state.write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Complete275 inputs:',w/'complete275_inputs')
    print('Rebuilt prediction:',w/'rebuilt_submission/submission_v275_exploratory.csv')


if __name__=='__main__':main()
