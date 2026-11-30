"""Official TabM with train-only quantile embeddings and probability averaging."""
from pathlib import Path
import sys,argparse,time,csv
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.torch_packages219'))
import numpy as np,torch,tabm,rtdl_num_embeddings as numerical
from attention_bag_worker_v157 import read,save,sha,auc,checkpoint

def fit_preprocessing(x,columns,cats):
    numeric=[];category=[];flags=[]
    for j,name in enumerate(columns):
        v=np.asarray(x[:,j]);ok=np.isfinite(v);values=v[ok]
        if name in cats:category.append(dict(index=j,name=name,levels=np.unique(values).tolist()));continue
        if ok.any() and not ok.all():flags.append(j)
        if not len(values) or values.max()==values.min():continue
        lo,hi=np.quantile(values,[.1,.9]);scale=float(hi-lo) if hi-lo>1e-9 else 1.;numeric.append(dict(index=j,name=name,median=float(np.median(values)),scale=scale))
    assert numeric;prep=dict(numeric=numeric,categorical=category,missing_flags=flags,fit_on_training_only=True)
    xn,_=transform(x,prep);bins=numerical.compute_bins(xn,n_bins=12);prep['bins']=[b.tolist() for b in bins];return prep

def transform(x,prep):
    nums=[];cats=[]
    for field in prep['numeric']:
        v=np.asarray(x[:,field['index']],dtype='float64');v=np.where(np.isfinite(v),v,field['median']);nums.append(np.clip((v-field['median'])/field['scale'],-5,5).astype('float32'))
    for field in prep['categorical']:
        v=np.asarray(x[:,field['index']]);levels=np.asarray(field['levels']);pos=np.searchsorted(levels,np.where(np.isfinite(v),v,0));known=np.isfinite(v)&(pos<len(levels))
        if len(levels):known&=levels[np.minimum(pos,len(levels)-1)]==v
        cats.append(np.where(known,pos+1,0).astype('int64'))
    for j in prep['missing_flags']:cats.append((~np.isfinite(np.asarray(x[:,j]))).astype('int64'))
    xn=torch.from_numpy(np.stack(nums,axis=1));xc=torch.from_numpy(np.stack(cats,axis=1)) if cats else torch.empty((len(x),0),dtype=torch.long);assert torch.isfinite(xn).all();return xn,xc

def network(prep,config):
    bins=[torch.tensor(b,dtype=torch.float32) for b in prep['bins']];cards=[len(v['levels'])+1 for v in prep['categorical']]+[2]*len(prep['missing_flags']);embedding=numerical.PiecewiseLinearEmbeddings(bins,d_embedding=config['embedding_dim'],activation=False,version='B');return tabm.TabM.make(n_num_features=len(bins),cat_cardinalities=cards,d_out=1,num_embeddings=embedding,k=config['k'],n_blocks=config['blocks'],d_block=config['hidden'],dropout=config['dropout'],arch_type='tabm')

def predict(model,x,c):
    model.eval();parts=[]
    with torch.no_grad():
        for start in range(0,len(x),2048):parts.append(torch.sigmoid(model(x[start:start+2048],c[start:start+2048] if c.shape[1] else None).squeeze(-1)).numpy())
    heads=np.concatenate(parts);p=heads.mean(axis=1).astype('float64');assert heads.shape[1]==model.k and np.isfinite(p).all();return p,heads

def progress(folder,config,**kw):
    v=dict(tag=config['tag'],updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw);save(folder/'progress.json',v);save(BASE/'outputs/continuous_search/tabm219_worker_state.json',v);text='# 第219轮TabM实时进度\n\n'+v['updated_at']+'（北京时间）\n\n'+f'划分：{config["tag"]}；阶段：{v.get("phase","—")}；轮数：{v.get("epoch","—")}/{config["maximum_epochs"]}。\n\n'+'官方TabM，8个共享参数预测头；数值分箱和类别词表仅用训练客户拟合。直接平均8头欺诈概率。先两折初筛，真实正向后才继续。线上最好215版0.909706986。不自动上传。\n'
    if 'best_auc' in v:text+=f'当前单模型最好验证AUC：{v["best_auc"]:.9f}；尚未代表融合收益。\n'
    (BASE/'训练实时进度.md').write_text(text,encoding='utf-8');print(v,flush=True)

def run(config):
    torch.set_num_threads(config['threads']);torch.set_num_interop_threads(1);torch.manual_seed(config['seed']);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(config['seed']);folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);start=time.monotonic();declared=dict(config,worker_sha256=sha(__file__),tabm_sha256=sha(BASE/'.torch_packages219/tabm.py'),numerical_module_sha256=sha(BASE/'.torch_packages219/rtdl_num_embeddings.py'),torch_version=str(torch.__version__),numpy_version=np.__version__,tabm_version=tabm.__version__);contract=folder/'training_contract.json'
    if contract.exists():assert read(contract)==declared
    else:save(contract,declared)
    mp=folder/'metrics.json';forecast=folder/'prediction.csv';bestpath=folder/'best.pt';lastpath=folder/'last.pt'
    if mp.exists() and forecast.exists():
        m=read(mp);assert sha(forecast)==m['prediction_sha256'] and sha(bestpath)==m['model_sha256'];print('Reused completed TabM '+config['tag'],flush=True);return
    manifest=read(folder/'input_manifest.json');assert sha(folder/'input_manifest.json')==config['input_manifest_sha256']
    for v in manifest['files'].values():assert sha(v['path'])==v['sha256']
    paths=manifest['files'];xa=np.load(paths['train_x']['path'],mmap_mode='r');xb=np.load(paths['valid_x']['path'],mmap_mode='r');ya=np.load(paths['train_y']['path']);yb=np.load(paths['valid_y']['path']);trainids=np.load(paths['train_ids']['path']);validids=np.load(paths['valid_ids']['path']);assert not np.intersect1d(trainids,validids).size;assert np.isin(ya,[0,1]).all() and np.isin(yb,[0,1]).all();prepfile=folder/'preprocessing.json';progress(folder,config,phase='fitting_training_only_preprocessing')
    if prepfile.exists():prep=read(prepfile)
    else:prep=fit_preprocessing(xa,manifest['columns'],manifest['categorical']);save(prepfile,prep)
    x,c=transform(xa,prep);vx,vc=transform(xb,prep);model=network(prep,config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['positive_weight']));y=torch.from_numpy(ya.astype('float32'));best=-1.;best_epoch=0;next_epoch=1;history=[]
    if lastpath.exists():
        last=torch.load(lastpath,map_location='cpu',weights_only=True);assert last['configuration']==declared and last['preprocessing_sha256']==sha(prepfile);model.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);torch.set_rng_state(last['torch_rng']);rng.bit_generator.state=last['numpy_rng'];best=last['best_auc'];best_epoch=last['best_epoch'];history=last['history'];next_epoch=last['epoch']+1
        if last['epoch']-best_epoch>=config['patience']:next_epoch=config['maximum_epochs']+1
    for epoch in range(next_epoch,config['maximum_epochs']+1):
        model.train();order=rng.permutation(len(x));total=0.;count=0;tick=time.monotonic()
        for offset in range(0,len(order),config['batch_size']):
            ix=order[offset:offset+config['batch_size']];optimizer.zero_grad(set_to_none=True);logits=model(x[ix],c[ix] if c.shape[1] else None).squeeze(-1);target=y[ix,None].expand_as(logits);loss=criterion(logits,target);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ix);count+=len(ix)
        p,_=predict(model,vx,vc);value=auc(yb,p);history.append(dict(epoch=epoch,auc=value,loss=total/count,seconds=round(time.monotonic()-tick,2)))
        if value>best:best=value;best_epoch=epoch;checkpoint(bestpath,dict(configuration=declared,model=model.state_dict(),preprocessing=prep,epoch=epoch))
        checkpoint(lastpath,dict(configuration=declared,model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,preprocessing_sha256=sha(prepfile),epoch=epoch,history=history,best_auc=best,best_epoch=best_epoch));progress(folder,config,phase='training_tabm',epoch=epoch,auc=value,best_auc=best,best_epoch=best_epoch,epoch_seconds=history[-1]['seconds'],elapsed_seconds=round(time.monotonic()-start,1))
        if epoch-best_epoch>=config['patience']:break
    saved=torch.load(bestpath,map_location='cpu',weights_only=True);model.load_state_dict(saved['model']);p,heads=predict(model,vx,vc);copy=network(prep,config);copy.load_state_dict(saved['model']);back,_=predict(copy,vx,vc);assert np.array_equal(p,back)
    with forecast.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['client_id','target','prediction']);writer.writerows(zip(validids,yb,p))
    np.save(folder/'head_predictions.npy',heads,allow_pickle=False);m=dict(auc=auc(yb,p),best_epoch=best_epoch,epochs=history,model_sha256=sha(bestpath),prediction_sha256=sha(forecast),head_predictions_sha256=sha(folder/'head_predictions.npy'),preprocessing_sha256=sha(prepfile),saved_model_replay_passed=True,numerical_features=len(prep['numeric']),original_categorical_features=len(prep['categorical']),missing_flags=len(prep['missing_flags']),individual_head_auc=[auc(yb,heads[:,j]) for j in range(heads.shape[1])],elapsed_seconds=round(time.monotonic()-start,1));save(mp,m);progress(folder,config,phase='completed_tabm',epoch=best_epoch,auc=m['auc'],best_auc=best,elapsed_seconds=m['elapsed_seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);args=p.parse_args();run(read(args.config))
