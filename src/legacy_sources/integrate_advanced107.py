"""Versioned production support; apply only after all advanced native fits close."""
from pathlib import Path
import json,hashlib,argparse
BASE=Path(__file__).resolve().parent;OUT=BASE/'outputs/advanced_integration107'
NAMES=['make_submission_best.py','full_model_cache.py','verify_latest_submission.py','summarize_local_search.py']
LABELS={107:'账单训练上限1500',108:'账单训练上限2200',109:'账单31叶',110:'账单127叶',111:'账单叶子1000',112:'账单叶子2000',113:'账单L2正则20',114:'账单L2正则40',115:'窗口特征转入XGBoost',116:'连续异常账单片段',117:'排序目标步长0.08'}
def sha(x):return hashlib.sha256(x).hexdigest()
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def duplicate(s,start,end):
    a=s.index(start);b=s.index(end,a);block=s[a:b]
    clone=block.replace('structural_bag_signature','advanced_bag_signature').replace('structural_bag_runtime_v103','advanced_bag_runtime_v107')
    return s[:a]+clone+s[a:]
def build(original):
    out={};s=original[NAMES[0]].decode('utf-8-sig').replace('\r\n','\n')
    s=duplicate(s,"    if any(m.get('structural_bag_signature') for m in models.values()):","    if any(m.get('bag_future_signature') for m in models.values()):")
    a=s.index('    for key,spec in models.items():');prefix=s[:a];tail=s[a:]
    tail=duplicate(tail,"        if spec.get('structural_bag_signature'):","        if spec.get('bag_future_signature'):")
    out[NAMES[0]]=(prefix+tail).encode('utf-8')
    s=original[NAMES[1]].decode('utf-8-sig').replace('\r\n','\n')
    s=duplicate(s,"    if spec.get('structural_bag_signature'):","    if spec.get('bag_future_signature'):")
    s=once(s,"'structural_bag_signature','window_client_feature_signature']","'structural_bag_signature','advanced_bag_signature','window_client_feature_signature']")
    out[NAMES[1]]=s.encode('utf-8')
    s=original[NAMES[2]].decode('utf-8-sig').replace('\r\n','\n')
    s=duplicate(s,"        if cfg['models'][key].get('structural_bag_signature'):","        if cfg['models'][key].get('bag_future_signature'):")
    out[NAMES[2]]=s.encode('utf-8')
    s=original[NAMES[3]].decode('utf-8-sig').replace('\r\n','\n')
    add=','.join(f'({n},{label!r})' for n,label in LABELS.items())
    s=once(s,"(106,'长窗口汇总迁移CatBoost')]","(106,'长窗口汇总迁移CatBoost'),"+add+"]")
    s=once(s,'for number in [95,96,97,98,99,100,101,102,103,104,105,106]:','for number in '+str(list(range(95,118)))+':')
    anchor='def branch_weights(config):'
    helper='''def online_score(row):
    value=row['public_auc']
    if row.get('public_auc_is_approximate'):
        return f"约{value:.{row.get('reported_decimal_places',4)}f}"
    return f"{value:.9f}"


'''
    s=once(s,anchor,helper+anchor)
    s=s.replace("{confirmed_online['public_auc']:.9f}","{online_score(confirmed_online)}")
    s=s.replace("{r['public_auc']:.9f}","{online_score(r)}")
    s=s.replace('已知线上最高 AUC 为','已记录线上最高 AUC 为').replace('已确认的线上成绩：','已记录的线上成绩：')
    out[NAMES[3]]=s.encode('utf-8')
    for n,payload in out.items():compile(payload,n,'exec')
    return out

def main(apply=False,summary_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    full=OUT/'applied.json';summary=OUT/'summary_applied.json'
    if full.exists():
        receipt=json.loads(full.read_text(encoding='utf-8'))
        assert all(sha((BASE/n).read_bytes())==h for n,h in receipt['after'].items())
        print('Advanced integration already verified.');return
    if summary.exists() and summary_only:
        receipt=json.loads(summary.read_text(encoding='utf-8'))
        assert sha((BASE/NAMES[3]).read_bytes())==receipt['after'][NAMES[3]]
        print('Advanced summary registration already verified.');return
    old={n:(BASE/n).read_bytes() for n in NAMES}
    if summary.exists():
        receipt=json.loads(summary.read_text(encoding='utf-8'))
        assert sha(old[NAMES[3]])==receipt['after'][NAMES[3]]
        old[NAMES[3]]=(OUT/'before'/NAMES[3]).read_bytes()
    prior=json.loads((BASE/'outputs/structural_integration102/applied.json').read_text(encoding='utf-8'))['after']
    assert all(sha(old[n])==prior[n] for n in NAMES[:3])
    expected=json.loads((BASE/'outputs/cat_transfer_integration106/applied.json').read_text(encoding='utf-8'))['after_sha256']
    assert sha(old[NAMES[3]])==expected
    prepared=build(old);preview=OUT/'preview';preview.mkdir(exist_ok=True)
    for n,payload in prepared.items():(preview/n).write_bytes(payload)
    receipt=dict(before={n:sha(b) for n,b in old.items()},after={n:sha(b) for n,b in prepared.items()},integration_sha256=sha(Path(__file__).read_bytes()),uploaded_by_agent=False)
    (OUT/'preview.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    if not apply:print('Advanced production preview compiled; active sources unchanged.');return
    assert any((BASE/f'outputs/v{n}_search/report.json').exists() for n in range(107,118))
    selected=[NAMES[3]] if summary_only else NAMES
    receipt['after']={n:receipt['after'][n] for n in selected};receipt['summary_only']=summary_only
    archive=OUT/'before';archive.mkdir(exist_ok=True)
    for n,b in old.items():
        dest=archive/n
        if dest.exists():assert dest.read_bytes()==b
        else:dest.write_bytes(b)
    for n in selected:
        temp=BASE/(n+'.advanced_tmp');temp.write_bytes(prepared[n]);temp.replace(BASE/n)
    target=summary if summary_only else full
    target.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print('Applied advanced support at a completed stage; previous source bytes archived.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--summary-only',action='store_true');a=p.parse_args();main(a.apply,a.summary_only)

