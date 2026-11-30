"""Original four platform CSVs + published frozen assets -> complete v275 X/y."""
from pathlib import Path
import argparse,subprocess,sys,os
HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--feature-python',type=Path,default=Path(sys.executable));ap.add_argument('--neural-python',type=Path,required=True)
    a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    checkpoint=HERE/'reproduction/bundle/frozen_assets/outputs/submission_v157/v157_attention_bag/full.pt'
    assert checkpoint.is_file(),'Download v275_frozen_models.zip from this repository Release and extract it in the repository root first.'
    env=dict(os.environ,PYTHONIOENCODING='utf-8');env.pop('PYTHONPATH',None)
    subprocess.run([str(a.feature_python),'-X','utf8','-u',str(HERE/'reproduction/rebuild275.py'),'--raw',str(a.raw.resolve()),'--work',str(out/'work'),
        '--feature-python',str(a.feature_python),'--neural-python',str(a.neural_python)],check=True,env=env)
    subprocess.run([str(a.feature_python),'-X','utf8','-u',str(HERE/'export_inputs.py'),'--work',str(out/'work'),'--output',str(out/'data')],check=True,env=env)


if __name__=='__main__':main()
