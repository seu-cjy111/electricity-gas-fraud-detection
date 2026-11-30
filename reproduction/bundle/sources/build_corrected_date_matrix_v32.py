# -*- coding: utf-8 -*-
"""由日期解释特征构建器复制到隔离输入目录执行，不训练分类器。"""
from pathlib import Path
import gc
import hashlib
import json
import sys
import numpy as np
import pandas as pd


def main():
    original=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]).resolve()
    view=Path(__file__).resolve().parent
    assert view.is_relative_to(out) and out.is_relative_to(original/'outputs')
    # 先使用主环境的numpy/pandas，再提供已有的本地开源依赖。
    sys.path.insert(1,str(original/'.packages'))
    import make_submission_v7 as base
    import meter_peer_features_v13 as peers
    import peer_time_features_v17 as times
    import peer_consumption_features_v20 as consumption
    import reading_continuity_features_v21 as readings
    import account_time_features_v32 as account
    import iterate_v6 as distribution_reference
    for module in [base,peers,times,consumption,readings,account,distribution_reference]:
        assert Path(module.__file__).resolve().parent==view,'误用了原数据目录中的特征模块'
    # 旧的命令行入口会先创建OUT；函数式隔离重建也必须补齐同样的缓存目录。
    for module in list(sys.modules.values()):
        location=getattr(module,'__file__',None)
        if not location or Path(location).resolve().parent!=view:
            continue
        for name,value in vars(module).items():
            if name.upper().startswith(('OUT','CACHE')) and isinstance(value,Path) and not value.suffix:
                assert value.resolve().is_relative_to(view)
                value.mkdir(parents=True,exist_ok=True)
    # 原第7版会核对第6版的22个分布特征；该校验基准也必须从日期副本重建。
    distribution_reference.extra_features()
    train,_=base.full_features('train')
    test,_=base.full_features('test')
    frame=pd.concat([train,test],axis=0)
    del train,test
    gc.collect()
    for label,function in [('共享表计',peers.additions),('共享时间范围',times.additions),
                           ('同类用量',consumption.additions),('读数连续性',readings.additions),
                           ('开户日期关系',account.additions)]:
        print('日期解释对照：重建'+label,flush=True)
        extra=function()
        frame=frame.join(extra,validate='one_to_one')
        del extra
        gc.collect()
    expected=pd.concat([pd.read_csv(view/s/f'client_{s}.csv',usecols=['client_id']) for s in ['train','test']],ignore_index=True).client_id
    assert frame.index.is_unique and frame.index.tolist()==expected.tolist()
    assert frame.shape==(193562,748) and frame.columns.is_unique and 'target' not in frame
    assert not np.isinf(frame.to_numpy()).any()
    columns=frame.columns.tolist()
    renamed=[f'DATE_v32_corrected_date_{i:04d}' for i in range(len(columns))]
    frame.columns=renamed
    frame=frame.astype('float32')
    temporary=out/'features.pkl.part'
    frame.to_pickle(temporary)
    temporary.replace(out/'features.pkl')
    metadata=dict(shape=list(frame.shape),column_map=dict(zip(columns,renamed)),original_columns=columns,
                  versions=dict(numpy=np.__version__,pandas=pd.__version__),
                  builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_code=json.loads((out/'derived_inputs.json').read_text(encoding='utf-8'))['source_code'],
                  target_in_features=False,original_helper_modules_isolated=True)
    (out/'matrix_description.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('新的日期解释特征已构建：'+str(frame.shape),flush=True)


if __name__=='__main__':
    main()
