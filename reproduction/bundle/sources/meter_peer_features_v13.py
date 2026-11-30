# -*- coding: utf-8 -*-
"""仅用比赛提供的客户地区和表计编号，计算无标签共享关系特征。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE/'outputs/v13_peer'


def additions():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [f'{split}/{name}_{split}.csv' for split in ['train', 'test'] for name in ['client', 'invoice']]
    signature = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     inputs={p:dict(size=(BASE/p).stat().st_size, mtime_ns=(BASE/p).stat().st_mtime_ns) for p in inputs})
    cache, guard = OUT/'peer_features.pkl', OUT/'feature_manifest.json'
    if cache.exists():
        assert json.loads(guard.read_text(encoding='utf-8')) == signature, '特征或输入改变，请更换缓存目录'
        return pd.read_pickle(cache)
    clients, parts = [], []
    for split in ['train', 'test']:
        c = pd.read_csv(BASE/split/f'client_{split}.csv', usecols=['client_id', 'region']).set_index('client_id')
        clients.append(c)
        d = pd.read_csv(BASE/split/f'invoice_{split}.csv', usecols=['client_id','counter_type','counter_number','counter_code'],
                        dtype={'counter_number':'string', 'counter_code':'string'})
        d['counter_number'] = d.counter_number.str.strip().str.replace(r'\.0$', '', regex=True)
        d = d.loc[pd.to_numeric(d.counter_number, errors='coerce').gt(0)].drop_duplicates()
        d = d.join(c, on='client_id', validate='many_to_one')
        parts.append(d)
        print(f'读取无标签表计连接：{split}，{len(d):,} 条', flush=True)
    index = pd.concat(clients).index
    assert index.is_unique
    links = pd.concat(parts, ignore_index=True)
    del parts, d
    gc.collect()
    frames, stats = [], []
    for kind in ['ELEC', 'GAZ']:
        for scheme, keys in [('regional', ['region','counter_type','counter_number']),
                             ('code_regional', ['region','counter_type','counter_number','counter_code'])]:
            p = links.loc[links.counter_type.eq(kind)].drop_duplicates(['client_id']+keys).copy()
            degree = p.groupby(keys).client_id.transform('size')
            p['shared'] = degree.between(2,20).astype('float32')
            p['peers'] = (degree-1).where(degree.le(20))
            p['high_degree'] = degree.gt(20).astype('float32')
            f = p.groupby('client_id').agg(valid_meters=('shared','size'), shared_fraction=('shared','mean'),
                                           peer_mean=('peers','mean'), peer_max=('peers','max'),
                                           peer_sum=('peers',lambda x:x.sum(min_count=1)), high_degree_fraction=('high_degree','mean'))
            f = f.reindex(index)
            f['valid_meters'] = f.valid_meters.fillna(0)
            f.columns = [f'{kind}_v13_peer_{scheme}_{c}' for c in f]
            frames.append(f)
            affected = p.loc[p.shared.eq(1),'client_id'].nunique()
            stats.append(dict(kind=kind, scheme=scheme, clients_with_shared_meter=int(affected),
                              fraction_of_all_clients=float(affected/len(index))))
    result = pd.concat(frames, axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.index.is_unique and len(result)==193562
    result.to_pickle(cache)
    guard.write_text(json.dumps(signature,indent=2),encoding='utf-8')
    (OUT/'coverage.json').write_text(json.dumps(dict(clients=len(index),features=len(result.columns),coverage=stats,
                                                  note='仅使用训练/测试输入的地区、表计字段，不读取任何目标标签。区域内同编号不被断言为同一实体，是否有预测价值需验证。'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    additions()
