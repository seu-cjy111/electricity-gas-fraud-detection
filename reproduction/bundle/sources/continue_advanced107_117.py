"""Run the five authorized directions sequentially with stage-level verified files."""
from pathlib import Path
import os,sys,json,time,hashlib,subprocess,msvcrt,argparse
BASE=Path(__file__).resolve().parent;PYTHON=r'C:\Users\86158\anaconda3\python.exe'
STATE=BASE/'outputs/continuous_search/advanced107_117_state.json'
STOP=BASE/'outputs/continuous_search/advanced107_117.stop'
NUMBERS=list(range(107,118))
def read(p):return json.loads((BASE/p).read_text(encoding='utf-8-sig'))
def save(p,v):
    p=BASE/p;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def sha(p):return hashlib.sha256((BASE/p).read_bytes()).hexdigest()
def update(**kw):
    s=read(STATE) if STATE.exists() else {}
    s.update(kw,owner_pid=os.getpid(),updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False);save(STATE,s)
def call(script,*args):
    if STOP.exists():raise RuntimeError('Explicit stop file present')
    command=[PYTHON,'-u','-X','utf8',script,*map(str,args)]
    child=subprocess.Popen(command,cwd=BASE,stdout=sys.stdout,stderr=sys.stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    update(child_pid=child.pid,child_script=script,child_arguments=list(map(str,args)))
    print('Running',script,list(args),flush=True)
    while child.poll() is None:
        if STOP.exists():
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            update(phase='stopped_by_user',child_pid=None);raise RuntimeError('Stopped by explicit request')
        time.sleep(5)
    child.wait();update(child_pid=None)
    if child.returncode:raise subprocess.CalledProcessError(child.returncode,command)
def finished(n):return (BASE/f'outputs/v{n}_search/report.json').exists()
def pick(source,ns):
    choices=[source]
    for n in ns:
        if finished(n) and read(f'outputs/v{n}_search/report.json')['promoted']:choices.append(f'v{n}_candidate_config.json')
    return max(choices,key=lambda p:read(p)['cv']['mean_auc'])
def run_native(n,source,phase='all'):
    if phase=='all' and finished(n):return
    update(phase='training' if phase!='reject' else 'recording_screen',active_round=n,baseline_source=source)
    call('advanced_bag_search107.py','--round',n,'--source',source,'--phase',phase)
def verified(source):
    n=int(source.split('_')[0][1:]);root=BASE/f'outputs/submission_v{n}'
    files=['submission_metadata.json','training_manifest.json','verification.json','history_verification.json']
    if not all((root/p).exists() for p in files):return False
    m,t,v,h=[read(root/p) for p in files];cfg=read(source)
    return m['config']==t['config']==cfg and t['source_sha256']==sha(source) and all(sha(p)==z for p,z in t['code'].items()) and sha(root/f'submission_v{n}.csv')==m['sha256']==v['sha256']==h['sha256'] and v['all_test_clients_present'] and v['component_blend_recomputed'] and v['models_hash_checked'] and h['old_results_unchanged']
def commit(source,stage):
    checkpoint=BASE/f'outputs/continuous_search/advanced107_stage_{stage}.json'
    if checkpoint.exists():
        receipt=read(checkpoint)
        assert receipt['best_candidate']==source
        if verified(source):
            print(f'Reused verified stage checkpoint: {stage}',flush=True)
            return
    update(phase='preparing_stage_submission',active_round=None,retained_candidate=source,stage=stage)
    args=['--apply']+(['--summary-only'] if source=='v104_candidate_config.json' else [])
    call('integrate_advanced107.py',*args)
    call('summarize_local_search.py')
    assert read('best_cv_config.json')['source_candidate']==source
    if source!='v104_candidate_config.json':
        if not verified(source):
            call('make_submission_best.py');call('verify_latest_submission.py');call('verify_submission_history.py','--round',int(source.split('_')[0][1:]))
        call('check_advanced_cache107.py')
    latest=read('latest_submission.json');assert sha(latest['file'])==latest['sha256']
    assert verified(source)
    cfg=read(source)
    receipt=dict(stage=stage,best_candidate=source,mean_auc=cfg['cv']['mean_auc'],alternative_auc=cfg['fresh_split']['selected_auc'],submission=latest,uploaded_by_agent=False)
    save(f'outputs/continuous_search/advanced107_stage_{stage}.json',receipt)
    update(phase='stage_completed',retained_candidate=source,last_completed_stage=stage,last_verified_submission=latest,mean_auc=cfg['cv']['mean_auc'],alternative_auc=cfg['fresh_split']['selected_auc'])
    print('Stage ready:',json.dumps(receipt,ensure_ascii=False),flush=True)
def historical(name,h):return any(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h for p in [BASE/name]+[d/'before'/name for d in (BASE/'outputs').glob('*integration*')])
def complete(source):
    rows=[]
    for n in NUMBERS:
        r=read(f'outputs/v{n}_search/report.json');c=read(f'v{n}_candidate_config.json');m=read(f'outputs/v{n}_search/runner_manifest.json')
        assert c['cv']==r['cv'] and c['fresh_split']==r['fresh_split']
        assert all(sha(p)==h for p,h in m['preserved_files'].items()) and all(historical(p,h) for p,h in m['code'].items())
        if n!=115:
            native=read(f'outputs/v{n}_advanced_probe/runner_manifest.json')
            assert all(sha(p)==h for p,h in native['preserved_files'].items()) and all(sha(p)==h for p,h in native['code'].items())
        rows.append(dict(round=n,promoted=r['promoted'],mean_auc=c['cv']['mean_auc'],alternative_auc=c['fresh_split']['selected_auc'],baseline=r['baseline_candidate']))
    for p in (BASE/'outputs').glob('submission_v*/training_manifest.json'):
        assert all(historical(name,h) for name,h in read(p)['code'].items()),str(p)
    assert verified(source);latest=read('latest_submission.json');cfg=read(source)
    result=dict(completed=True,best_candidate=source,mean_auc=cfg['cv']['mean_auc'],alternative_auc=cfg['fresh_split']['selected_auc'],results=rows,submission=latest,all_old_files_and_sources_verified=True,remaining_training_tasks=[],uploaded_by_agent=False,completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    save('outputs/continuous_search/advanced107_117_completion.json',result)
    lines=['# 第107至117轮后续优化记录','','| 轮次 | 方向/参数 | 是否纳入本轮候选 | 保留方案五折平均 | 保留方案另一划分 |','|---|---|---|---:|---:|']
    labels={107:'上限1500',108:'上限2200',109:'31叶',110:'127叶',111:'叶子1000',112:'叶子2000',113:'L2=20',114:'L2=40',115:'窗口字段XGBoost迁移',116:'连续异常片段',117:'排序步长0.08与更高上限'}
    for r in rows:lines.append(f'| {r["round"]} | {labels[r["round"]]} | {"是" if r["promoted"] else "否"} | {r["mean_auc"]:.9f} | {r["alternative_auc"]:.9f} |')
    lines+=['',f'最终保留{source}，文件{latest["file"]}。','',
        '容量组预先比较六个单参数改动，初筛最佳两组补齐完整验证，其余仅完成初筛并沿用基准。',
        '只有输入、参数、划分、实现和版本一致且真正提前早停的拟合，才复用至更高上限；无独立新模型时不归因于延长上限。',
        '验证为反复使用的两套历史划分，不是独立新测试；线上成绩需提交确认。旧版保留，未自动上传。']
    (BASE/'第107至117轮后续优化记录.md').write_text('\n'.join(lines),encoding='utf-8')
    update(phase='completed',active_round=None,retained_candidate=source,remaining_training_tasks=[],completion='outputs/continuous_search/advanced107_117_completion.json')
    print(json.dumps(result,ensure_ascii=False),flush=True)
def main(wait107):
    lockpath=BASE/'outputs/continuous_search/advanced107_117.lock'
    with lockpath.open('a+b') as lock:
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        update(phase='waiting_for_external107' if wait107 else 'starting',active_round=107,initial_baseline='v104_candidate_config.json',planned_rounds=NUMBERS)
        source='v104_candidate_config.json'
        if wait107 and not finished(107):
            print('Waiting for already running round107; no duplicate fit launched.',flush=True)
            while True:
                try:
                    p=BASE/'outputs/v107_advanced_probe/progress.json'
                    if finished(107) and p.exists() and read(p).get('status')=='completed':break
                except json.JSONDecodeError:pass
                if STOP.exists():raise RuntimeError('Explicit stop requested while waiting for external107')
                time.sleep(10)
        if not finished(107):run_native(107,source)
        source=pick(source,[107]);commit(source,'cap1500')
        run_native(108,source);source=pick(source,[108]);commit(source,'cap2200')
        plan_path=BASE/'outputs/continuous_search/capacity109_114_plan.json'
        plan=dict(baseline_source=source,baseline_sha256=sha(source),candidates=[109,110,111,112,113,114],
            variants={'109':{'num_leaves':31},'110':{'num_leaves':127},'111':{'min_data_in_leaf':1000},'112':{'min_data_in_leaf':2000},'113':{'lambda_l2':20.},'114':{'lambda_l2':40.}},
            maximum_iterations=2200,screen_folds=[1,2],maximum_fully_confirmed_branches=2,minimum_screen_gain=1e-5,
            selection='Top two positive screening gains, then select highest complete mean subject to alternate-split and four-win gates')
        if plan_path.exists():assert read(plan_path)==plan
        else:save(plan_path,plan)
        for n in plan['candidates']:
            if not (BASE/f'outputs/v{n}_advanced_probe/screening.json').exists():run_native(n,source,'screen')
        ranks=[]
        for n in plan['candidates']:
            score=max(r['screening_gain'] for r in read(f'outputs/v{n}_advanced_probe/screening.json'));ranks.append(dict(round=n,screening_gain=score))
        ranks.sort(key=lambda r:(-r['screening_gain'],r['round']));selected=[r['round'] for r in ranks if r['screening_gain']>1e-5][:2]
        save('outputs/continuous_search/capacity109_114_selection.json',dict(ranking=ranks,selected_for_full=selected))
        for n in plan['candidates']:
            if not finished(n):run_native(n,source,'all' if n in selected else 'reject')
        source=pick(source,plan['candidates']);commit(source,'capacity')
        if not finished(115):
            update(phase='training',active_round=115,baseline_source=source);call('iterate_v115.py','--source',source)
        source=pick(source,[115]);commit(source,'xgboost')
        run_native(116,source);source=pick(source,[116]);commit(source,'episodes')
        run_native(117,source);source=pick(source,[117]);commit(source,'ranking')
        complete(source)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait107',action='store_true');a=p.parse_args()
    try:main(a.wait107)
    except Exception as e:
        update(phase='failed',error=repr(e));raise
