"""Deterministic legacy mixed-int/float32 division, without NumExpr execution."""
import ast
import inspect


def install_v5(module):
    import numpy as np
    import pandas as pd
    def divide(delta,total):
        # Pandas' historical accelerator was used only above 1,000,000 rows;
        # NumExpr promoted int64 / float32 to float32 there. NumPy uses float64.
        if len(delta)>1000000:
            return pd.Series(delta.to_numpy(dtype='float32')/total.to_numpy(dtype='float32'),index=delta.index)
        return delta/total
    tree=ast.parse(inspect.getsource(module.additions))
    replaced=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.slice,ast.Constant) and t.slice.value=='reading_delta_vs_consumption' for t in node.targets):
            assert isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Div)
            node.value=ast.Call(func=ast.Name(id='_frozen_divide',ctx=ast.Load()),args=[node.value.left,node.value.right],keywords=[]);replaced+=1
    assert replaced==1
    module.__dict__['_frozen_divide']=divide
    exec(compile(ast.fix_missing_locations(tree),module.__file__,'exec'),module.__dict__)


def repair_existing_original_train(work):
    """Recompute affected aggregates from raw records, no reference values."""
    import numpy as np
    import pandas as pd
    import json
    from pathlib import Path
    work=Path(work);pd.set_option('compute.use_numexpr',False)
    cons=[f'consommation_level_{i}' for i in range(1,5)]
    d=pd.read_csv(work/'train/invoice_train.csv',usecols=['client_id','counter_type','counter_number','invoice_date','old_index','new_index']+cons,dtype={'counter_number':'string'})
    d['date']=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce');d['total']=d[cons].sum(axis=1,min_count=1).astype('float32')
    d=d.sort_values(['client_id','counter_type','counter_number','date'],kind='stable');parts=[]
    for kind in ['ELEC','GAZ']:
        p=d.loc[d.counter_type.eq(kind)];delta=p.new_index-p.old_index;total=p.total.where(p.total>0)
        ratio=delta.astype('float32')/total if len(p)>1000000 else delta/total
        f=ratio.groupby(p.client_id,sort=False).agg(['mean','std','min','max','median']).astype('float32')
        f.columns=[f'{kind}_v5_quality_reading_delta_vs_consumption_{c}' for c in f];parts.append(f)
    corrected=pd.concat(parts,axis=1)
    for path in [work/'outputs/v5_cv/features_train.pkl',work/'outputs/fresh_original_train.pkl']:
        f=pd.read_pickle(path);f[corrected.columns]=corrected.reindex(f.index);f.to_pickle(path)
    (work/'precision_compatibility_receipt.json').write_text(json.dumps(dict(source='raw invoice_train.csv',fields=corrected.columns.tolist(),historical_values_used=False)),encoding='utf-8')


if __name__=='__main__':
    import argparse
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True)
    repair_existing_original_train(ap.parse_args().work)
