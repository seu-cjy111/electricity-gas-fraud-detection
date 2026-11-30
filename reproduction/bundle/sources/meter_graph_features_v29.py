# -*- coding: utf-8 -*-
"""无标签客户—表计图的连通分量及两跳关系；编号关联不等同于物理身份。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.sparse.csgraph import connected_components

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v29_meter_graph'
STATS=['component_clients','component_shared_meters','component_edges','component_cycles',
       'component_gaz_client_share','component_elec_client_share','component_multimeter_client_share',
       'direct_share_of_component','own_shared_meters','direct_peer_count','two_hop_new_peer_count',
       'mean_peer_shared_meters','max_peer_shared_meters','more_distant_peer_count',
       'component_edges_per_client','component_over_200']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def from_links(links,index,two_hop_limit=200):
    """links只含整数cid、地区、能源、编号和代码，先按客户及键去重。"""
    n=len(index)
    assert index.is_unique and links.cid.between(0,n-1).all()
    observed={kind:np.zeros(n,dtype='float64') for kind in ['ELEC','GAZ']}
    for kind in observed:
        observed[kind][links.loc[links.counter_type.eq(kind),'cid'].unique()]=1.
    frames,coverage=[],{}
    for scope in ['ELEC','ALL']:
        for scheme in ['regional','code_regional']:
            p=links if scope=='ALL' else links.loc[links.counter_type.eq(scope)]
            keys=['region','counter_type','counter_number']+(['counter_code'] if scheme=='code_regional' else [])
            p=p.drop_duplicates(['cid']+keys).copy()
            meter=pd.factorize(pd.MultiIndex.from_frame(p[keys]),sort=False)[0] if len(p) else np.empty(0,dtype='int32')
            degree=np.bincount(meter)
            keep=degree[meter]>=2
            keep &= degree[meter]<=20
            ids=p.cid.to_numpy(dtype='int32')[keep]
            meter=pd.factorize(meter[keep],sort=False)[0].astype('int32')
            m=int(meter.max()+1) if len(meter) else 0
            incidence=sparse.csr_matrix((np.ones(len(ids),dtype='int32'),(ids,meter)),shape=(n,m))
            row=np.concatenate([ids,n+meter])
            col=np.concatenate([n+meter,ids])
            graph=sparse.csr_matrix((np.ones(len(row),dtype='int8'),(row,col)),shape=(n+m,n+m))
            components,labels=connected_components(graph,directed=False,return_labels=True)
            client_labels=labels[:n]
            clients=np.bincount(client_labels,minlength=components).astype('float64')
            meters=np.bincount(labels[n:],minlength=components).astype('float64')
            edges=np.bincount(client_labels[ids],minlength=components).astype('float64')
            own=np.diff(incidence.indptr).astype('float64')
            projected=incidence@incidence.T
            projected.setdiag(0)
            projected.eliminate_zeros()
            projected.data[:]=1
            direct=np.diff(projected.indptr).astype('float64')
            average=np.divide(projected@own,direct,out=np.zeros(n),where=direct>0)
            maxima=np.zeros(n)
            np.maximum.at(maxima,np.repeat(np.arange(n),np.diff(projected.indptr)),own[projected.indices])
            bounded=clients[client_labels]<=two_hop_limit
            selector=sparse.diags(bounded.astype('int32'),format='csr')
            small=selector@projected@selector
            two=small@small
            two.setdiag(0)
            two.eliminate_zeros()
            two.data[:]=1
            two=two-two.multiply(small)
            two.eliminate_zeros()
            second=np.diff(two.indptr).astype('float64')
            second[~bounded]=np.nan
            f=pd.DataFrame(index=index)
            f['component_clients']=clients[client_labels]
            f['component_shared_meters']=meters[client_labels]
            f['component_edges']=edges[client_labels]
            cycle=edges-clients-meters+1
            assert (cycle>=0).all()
            f['component_cycles']=cycle[client_labels]
            for kind in ['GAZ','ELEC']:
                sums=np.bincount(client_labels,weights=observed[kind],minlength=components)
                fraction=np.divide(sums,clients,out=np.zeros_like(sums),where=clients>0)
                f[f'component_{kind.lower()}_client_share']=fraction[client_labels]
            sums=np.bincount(client_labels,weights=(own>1),minlength=components)
            f['component_multimeter_client_share']=np.divide(sums,clients,out=np.zeros_like(sums),where=clients>0)[client_labels]
            f['direct_share_of_component']=np.divide(direct,clients[client_labels]-1,out=np.zeros(n),where=clients[client_labels]>1)
            f['own_shared_meters']=own
            f['direct_peer_count']=direct
            f['two_hop_new_peer_count']=second
            f['mean_peer_shared_meters']=average
            f['max_peer_shared_meters']=maxima
            f['more_distant_peer_count']=clients[client_labels]-1-direct-second
            f['component_edges_per_client']=(edges/np.maximum(clients,1))[client_labels]
            f['component_over_200']=(~bounded).astype('float64')
            assert list(f)==STATS
            assert (f.more_distant_peer_count.dropna()>=0).all()
            coverage[f'{scope}_{scheme}']=dict(shared_meter_keys=m,edges=int(len(ids)),
                clients_with_shared_meter=int((own>0).sum()),clients_with_two_hop_peers=int(np.nansum(second>0)),
                max_component_clients=int(clients.max()),clients_in_large_components=int((~bounded).sum()))
            f.columns=[f'{scope}_v29_meter_graph_{scheme}_{c}' for c in f]
            frames.append(f.astype('float32'))
            del incidence,projected,graph,two,small,selector,p
            gc.collect()
    result=pd.concat(frames,axis=1)
    assert result.shape==(n,64) and not np.isinf(result.to_numpy()).any()
    return result,coverage


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[f'{s}/{kind}_{s}.csv' for s in ['train','test'] for kind in ['client','invoice']]
    specification=dict(code_sha256=digest(__file__),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                       meter_distinct_client_degree_range=[2,20],two_hop_component_limit=200,
                       inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files})
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    clients=pd.concat([pd.read_csv(BASE/s/f'client_{s}.csv',usecols=['client_id','region']) for s in ['train','test']],ignore_index=True).set_index('client_id')
    assert clients.index.is_unique and len(clients)==193562
    mapping=pd.Series(np.arange(len(clients),dtype='int32'),index=clients.index)
    parts=[]
    columns=['client_id','counter_type','counter_number','counter_code']
    for split in ['train','test']:
        for part in pd.read_csv(BASE/split/f'invoice_{split}.csv',usecols=columns,
                               dtype={'counter_number':'string','counter_code':'string'},chunksize=400000):
            part['counter_number']=part.counter_number.str.strip().str.replace(r'\.0$','',regex=True)
            part=part.loc[pd.to_numeric(part.counter_number,errors='coerce').gt(0)&part.counter_type.isin(['ELEC','GAZ'])].copy()
            part['cid']=part.client_id.map(mapping)
            assert part.cid.notna().all()
            part['cid']=part.cid.astype('int32')
            part['region']=part.client_id.map(clients.region).fillna(-999)
            part['counter_code']=part.counter_code.fillna('-999').str.strip().str.replace(r'\.0$','',regex=True)
            parts.append(part.drop(columns='client_id').drop_duplicates())
    links=pd.concat(parts,ignore_index=True).drop_duplicates()
    del parts
    gc.collect()
    print(f'客户—表计图：{len(links):,} 条无标签去重连接',flush=True)
    result,coverage=from_links(links,clients.index)
    result.to_pickle(cache)
    manifest=dict(specification=specification,features_sha256=digest(cache),coverage=coverage,shape=list(result.shape),
                  note='仅用提供的无标签客户和账单，客户ID仅用于构图索引。地区内同编号关联不被断言为同一物理实体。大连通分量的精确两跳数保留缺失。')
    guard.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(coverage,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    additions()
