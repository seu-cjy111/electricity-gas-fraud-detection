"""Two fixed fine-tuning epochs on the existing TabM, using strict204 hardness weights."""
from pathlib import Path
import argparse, csv, time
import tabm_worker_v219 as cv
import torch, numpy as np
from attention_bag_worker_v157 import read, save, sha, checkpoint, auc
BASE = Path(__file__).resolve().parent

def progress(folder, config, **kw):
    value = dict(tag=config['tag'], updated_at=time.strftime('%Y-%m-%d %H:%M:%S'), **kw)
    save(folder / 'progress.json', value)
    save(BASE / 'outputs/continuous_search/weighted_tabm244_full_worker_state.json', value)
    print(value, flush=True)

def run(config):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(243)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    folder, source = Path(config['folder']), Path(config['source_folder'])
    folder.mkdir(parents=True, exist_ok=True)
    contract = dict(config, worker_sha256=sha(__file__), base_worker_sha256=sha(BASE/'tabm_worker_v219.py'),
                    torch_version=str(torch.__version__), numpy_version=np.__version__)
    path = folder/'training_contract.json'
    if path.exists():
        assert read(path) == contract
    else:
        save(path, contract)
    if (folder/'metrics.json').exists():
        metrics = read(folder/'metrics.json')
        assert sha(folder/'best.pt') == metrics['model_sha256']
        assert sha(folder/'prediction.csv') == metrics['prediction_sha256']
        print('Reused completed weighted TabM243 ' + config['tag'], flush=True)
        return
    assert sha(source/config['source_model']) == config['source_model_sha256']
    assert sha(source/'input_manifest.json') == config['input_manifest_sha256']
    assert sha(source/'preprocessing.json') == config['preprocessing_sha256']
    manifest = read(source/'input_manifest.json')
    assert sha(source/'training_contract.json') == config['source_training_contract_sha256']
    base_config, prep = read(source/'training_contract.json'), read(source/'preprocessing.json')
    files = manifest['files']
    full = config['tag'] == 'full_train'
    role = 'test' if full else 'valid'
    for f in files.values():
        assert sha(f['path']) == f['sha256']
    xa = np.load(files['train_x']['path'], mmap_mode='r')
    xb = np.load(files[role+'_x']['path'], mmap_mode='r')
    ya = np.load(files['train_y']['path'])
    aids = np.load(files['train_ids']['path'])
    bids = np.load(files[role+'_ids']['path'])
    assert not np.intersect1d(aids,bids).size
    yb = None if full else np.load(files['valid_y']['path'])
    assert sha(folder/'training_weights.npy') == config['weights_sha256']
    weights = np.load(folder/'training_weights.npy')
    assert weights.shape == ya.shape and np.isfinite(weights).all() and (weights>0).all()
    assert np.all(weights[ya==1]==1) and abs(weights[ya==0].mean()-1)<1e-12
    progress(folder,config,phase='loading_existing_fold_specific_model', training_clients=len(ya), query_clients=len(bids))
    x,c = cv.transform(xa,prep)
    vx,vc = cv.transform(xb,prep)
    model = cv.network(prep,base_config)
    old = torch.load(source/config['source_model'], map_location='cpu', weights_only=True)
    model.load_state_dict(old['model'])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=base_config['weight_decay'])
    labels = torch.from_numpy(ya.astype('float32'))
    importance = torch.from_numpy(weights.astype('float32'))
    generator = torch.Generator().manual_seed(243)
    history, average, first_epoch = [], None, 1
    last = folder/'last.pt'
    if last.exists():
        saved = torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        generator.set_state(saved['generator_rng'])
        history,average,first_epoch = saved['history'],saved['average'],saved['epoch']+1
    for epoch in range(first_epoch,3):
        tick = time.monotonic()
        model.train()
        order = torch.randperm(len(x),generator=generator)
        total = 0.
        for offset in range(0,len(x),1024):
            rows = order[offset:offset+1024]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[rows],c[rows] if c.shape[1] else None).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[rows,None].expand_as(logits),
                pos_weight=torch.tensor(float(base_config['positive_weight'])),reduction='none').mean(1)
            loss = (loss*importance[rows]).mean()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            total += float(loss.detach())*len(rows)
            if (offset//1024+1)%25==0:
                progress(folder,config,phase='fine_tuning_weighted_tabm',epoch=epoch,maximum_epochs=2,
                         processed=min(offset+1024,len(x)),total=len(x))
        state = model.state_dict()
        if average is None:
            average = {key:value.detach().clone() for key,value in state.items()}
        else:
            for key,value in state.items():
                if torch.is_floating_point(value):
                    average[key].add_((value.detach()-average[key])/epoch)
                else:
                    assert torch.equal(average[key],value)
        record = dict(epoch=epoch,training_loss=total/len(x),seconds=round(time.monotonic()-tick,2))
        history.append(record)
        checkpoint(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),average=average,
            torch_rng=torch.get_rng_state(),generator_rng=generator.get_state(),epoch=epoch,history=history))
        save(folder/'learning_curve.json',history)
        progress(folder,config,phase='fine_tuning_epoch_complete',**record,maximum_epochs=2)
    assert len(history)==2
    model.load_state_dict(average)
    predictions,heads = cv.predict(model,vx,vc)
    path = folder/'best.pt'
    checkpoint(path,dict(model=model.state_dict(),configuration=contract,preprocessing=prep,
                        averaged_epochs=[1,2],no_query_epoch_selection=True))
    copy = cv.network(prep,base_config)
    copy.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    replay,_ = cv.predict(copy,vx,vc)
    assert np.array_equal(predictions,replay)
    changed = sum(not torch.equal(value,old['model'][key]) for key,value in model.state_dict().items())
    assert changed>0
    with (folder/'prediction.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['client_id','prediction'] if full else ['client_id','target','prediction'])
        writer.writerows(zip(bids,predictions) if full else zip(bids,yb,predictions))
    np.save(folder/'head_predictions.npy',heads,allow_pickle=False)
    metrics=dict(auc=None if full else auc(yb,predictions),model_sha256=sha(path),
        prediction_sha256=sha(folder/'prediction.csv'),head_predictions_sha256=sha(folder/'head_predictions.npy'),
        source_model_sha256=config['source_model_sha256'],changed_state_tensors=changed,
        preprocessing_sha256=config['preprocessing_sha256'],weights_sha256=config['weights_sha256'],
        fixed_epochs=2,averaged_epochs=[1,2],query_labels_used_for_training_or_epoch_selection=False,
        saved_model_replay_passed=True,elapsed_seconds=round(time.monotonic()-start,1),epochs=history)
    assert sha(source/config['source_model'])==config['source_model_sha256']
    save(folder/'metrics.json',metrics)
    progress(folder,config,phase='completed',auc=metrics['auc'],elapsed_seconds=metrics['elapsed_seconds'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    run(read(parser.parse_args().config))
