"""Original retained275 fusion, exclusively from newly inferred predictions."""
from pathlib import Path
import argparse
import ast
import hashlib
import json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    import numpy as np
    import pandas as pd
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);a=ap.parse_args();w=a.work
    cfg=read(w/'frozen_assets/outputs/submission_v196/candidate_configuration.json')
    ns=dict(np=np,pd=pd)
    for file,name,alias in [
        ('cached_reliability_v177.py','support',None),('cached_dart_reliability_v180.py','gate',None),
        ('cached_conditional_reduction_v193.py','gates','reduction_gates'),('cached_dynamic_pruning_v194.py','row_weights',None),
        ('cached_dynamic_pruning_v194.py','score_standard',None),('cached_dynamic_pruning_v194.py','forward',None),
        ('cached_robust_retune_v196.py','robust',None),('cached_interval_support_v200.py','quality',None)]:
        tree=ast.parse((w/file).read_text(encoding='utf-8-sig'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),file,'exec'),ns)
        if alias:ns[alias]=ns[name]
    folder=w/'frozen_predictions';source_ids=np.load(folder/'client_ids.npy')
    sample=pd.read_csv(w/'SampleSubmission.csv').client_id
    row=pd.Index(source_ids).get_indexer(sample);assert (row>=0).all()
    def rank(key):return pd.Series(np.load(folder/(key+'.npy'))[row]).rank(pct=True).to_numpy()
    foundation=cfg['base193_configuration'];weights=foundation['updated_base_weights'];keys=[k for k,v in weights.items() if v>0]
    f=pd.read_pickle(w/'outputs/v174_cross_fuel/features.pkl').loc[sample]
    u=ns['support'](f,foundation['monthly_shape']);g=ns['gate'](f,foundation['dart_shape'])
    rows=ns['row_weights'](np.array([weights[k] for k in keys]),keys,foundation['conditional_reduction'],u,g)
    original=np.column_stack([rank(k) for k in keys]);repaired=original.copy()
    for key in ['v161_representation_leaves127','v148_monthly_lgb','v159_neural_representation_lgb','v142_balanced_leaves63']:
        repaired[:,keys.index(key)]=rank(key+'_corrected')
    def consensus(matrix):
        s=ns['score_standard'](matrix,rows)
        return s+cfg['robust_recipe']['blend']*(ns['robust'](matrix,rows,'trimmed',cfg['robust_recipe']['rule']['trim'])-s)
    monthly=rank('v175_conditional');dart=rank('v180_conditional')
    old196=ns['forward'](consensus(original),monthly,dart,u,g)
    new196=ns['forward'](consensus(repaired),monthly,dart,u,g)
    out=w/'rebuilt_submission';out.mkdir(exist_ok=True)
    def stage(version,p):
        pd.DataFrame(dict(client_id=sample,target=p)).to_csv(out/f'submission_v{version}.csv',index=False)
        return p
    s196=stage(196,old196)
    cfg200=read(w/'frozen_assets/outputs/submission_v200/candidate_configuration.json')
    q=ns['quality'](pd.read_pickle(w/'outputs/v199_interval_features/features.pkl').loc[sample],cfg200['selected']['rule'])
    s200=stage(200,s196+.1*q*(rank('v200')-s196))
    effective=.3*u*(1-.05*g)*(1-.1*q)
    s204=stage(204,s200+.25*effective*(rank('v204')-monthly));effective*=.75
    later=[rank(k) for k in ['v212','v207','v210']]
    confidence=1/(1+(np.ptp(np.stack(later),axis=0)/.1)**2)
    s215=stage(215,s204+confidence*(.25*effective*(np.sum(later,axis=0)-3*monthly)))
    coeff=.95*effective*(1-.75*confidence)
    r={v:rank(f'v{v}_readout') for v in [222,225,226,244]}
    s222=stage(222,s215+.05*(r[222]-s215));s225=stage(225,s222+coeff*(r[225]-monthly))
    s226=stage(226,s225+.05*(r[226]-r[222]));s244=stage(244,s226+.0125*(r[244]-r[226]))
    corrected={v:rank(f'v{v}_readout_corrected') for v in [225,226,244]}
    s246=s244.copy()
    for v,c in [(225,coeff),(226,.0375),(244,.0125)]:s246+=c*(corrected[v]-r[v])
    stage(246,s246)
    s248=stage(248,s246+.95*(1-.1*q)*(new196-old196))
    p=s248+.05*(rank('v275_leaf')-(.75*corrected[226]+.25*corrected[244]))
    assert p.shape==(58069,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    destination=out/'submission_v275_exploratory.csv';pd.DataFrame(dict(client_id=sample,target=p)).to_csv(destination,index=False)
    (out/'manifest.json').write_text(json.dumps(dict(rows=len(p),sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),from_original_csv_and_frozen_models=True,historical_forecasts_used=False,no_training=True),indent=2),encoding='utf-8')
    print(str(destination.resolve()))


if __name__=='__main__':main()
