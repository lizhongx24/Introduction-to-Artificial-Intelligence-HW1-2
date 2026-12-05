"""网页/CLI 共用入口。学习算法在 alphazero.py；本文件只组织结果与回放。"""
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
import numpy as np
from env.go.go_env import GoGame
from model.linear_model import NumpyLinearModel
from model.linear_model_trainer import NumpyLinearModelTrainer, NumpyModelTrainingConfig
from mcts.config import MCTSConfig
from mcts.puct_mcts import PUCTMCTS
from alphazero import AlphaZero, AlphaZeroConfig, play_match, match_summary

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'

class Cancelled(Exception):
    pass

def load_config(path=None):
    c=json.loads((Path(path) if path else ROOT/'configs/default.json').read_text(encoding="utf-8"))
    if c['n'] not in [5,7] or c['obs_mode'] not in ['board','extra_feature']:
        raise ValueError('支持 7×7 主实验；5×5 仅供可选调试。')
    for k in ['iterations','self_play_games','update_games','eval_pairs','epochs','batch_size','n_search','max_queue_length']:
        limit = 1000000 if k == 'max_queue_length' else 10000
        if type(c[k]) is not int or not 1 <= c[k] <= limit: raise ValueError('配置非法：'+k)
    if c['update_games']%2 or not 0 < c['lr'] <= 1 or not 0 <= c['weight_decay'] < 1:
        raise ValueError('比较局数须为偶数，学习率/衰减须合法。')
    return c

def json_write(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)

def new_model(c):
    env=GoGame(c['n'],c['obs_mode'])
    net=NumpyLinearModel(env.observation_size,env.action_space_size)
    return NumpyLinearModelTrainer(env.observation_size,env.action_space_size,net,
        NumpyModelTrainingConfig(lr=c['lr'],epochs=c['epochs'],batch_size=c['batch_size'],weight_decay=c['weight_decay']))

def model_hash(model):
    # UI fingerprint of parameters; the search/AlphaZero core never accesses these weights.
    return hashlib.sha256(b''.join(getattr(model.net,k).tobytes() for k in ['w_pi','b_pi','w_v','b_v'])).hexdigest()

def load_stage(stage):
    c=load_config()
    if stage=='initial': return new_model(c)
    if stage not in ['round_1','round_10','round_20','round_30','round_40','final']: raise ValueError('未知模型阶段。')
    path=RESULTS/'training.json'
    if not path.exists(): raise ValueError('请先完成迭代自博弈训练。')
    log=json.loads(path.read_text(encoding="utf-8"))
    if log['config']!=c: raise ValueError('配置已改变，请重新训练。')
    model=new_model(c)
    iteration=c['iterations'] if stage=='final' else int(stage.split('_')[1])
    if iteration>len(log['rounds']): raise ValueError('尚未完成所选轮次。')
    model.load_checkpoint(RESULTS/log['run_id'],f'iter_{iteration:04}.pth.tar')
    if model_hash(model)!=log['rounds'][iteration-1]['model_hash']: raise ValueError('保留模型与训练记录不一致。')
    return model

def emit(callback,message,**kwargs):
    if callback: callback(dict(message=message,**kwargs))

def training(c,callback=None,cancel=None):
    started=time.perf_counter(); RESULTS.mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='run-',dir=RESULTS))
    env=GoGame(c['n'],c['obs_mode'])
    model=new_model(c)
    cfg=AlphaZeroConfig(n_train_iter=c['iterations'],n_match_train=c['self_play_games'],
        n_match_update=c['update_games'],n_match_eval=2*c['eval_pairs'],max_queue_length=c['max_queue_length'],
        update_threshold=c['update_threshold'],n_search=c['n_search'],temperature=c['temperature'],C=c['C'],checkpoint_path=str(folder),seed=c['seed'])
    learner=AlphaZero(env,model,cfg); learner.progress=callback; learner.cancel=cancel
    committed=False
    try:
        rounds=learner.learn()
        for row in rounds:
            previous=new_model(c); candidate=new_model(c); retained=new_model(c)
            i=row['iteration']
            previous.load_checkpoint(folder,'initial.pth.tar' if i==1 else f'iter_{i-1:04}.pth.tar')
            candidate.load_checkpoint(folder,f'candidate_{i:04}.pth.tar')
            retained.load_checkpoint(folder,f'iter_{i:04}.pth.tar')
            row.update(source_model_hash=model_hash(previous),candidate_model_hash=model_hash(candidate),model_hash=model_hash(retained))
        result=dict(kind='training',config=c,run_id=folder.name,rounds=rounds,seconds=time.perf_counter()-started,model_hash=model_hash(model))
        if cancel: cancel()
        json_write(RESULTS/'training.json',result)
        committed=True
        for name in ['evaluation.json','case.json']: (RESULTS/name).unlink(missing_ok=True)
        emit(callback,'迭代自博弈训练完成',result=result)
        return result
    except BaseException:
        if not committed: shutil.rmtree(folder,ignore_errors=True)
        raise

def make_case(model,env,c,stage='custom',prefix=None,cancel=None):
    prior,value=model.predict(env.get_canonical_form_obs())
    tree=PUCTMCTS(env,model,MCTSConfig(n_search=c['n_search'],C=c['C']),cancel=cancel)
    policy=tree.search(trace=True); action=int(np.argmax(policy))
    after=env.fork(); _,reward,done=after.step(action)
    return dict(format='AI2026_HW2_case',version=c['version'],config=c,stage=stage,model_hash=model_hash(model),
        board=env.board_array.tolist(),player=env.current_player,mask=env.action_mask.tolist(),raw_policy=prior.tolist(),
        prior=tree.root.child_priors.tolist(),value=float(value[0]),policy=policy.tolist(),visits=tree.root.child_N_visit.tolist(),
        action=action,events=tree.events,prefix=prefix or [],after_board=after.board_array.tolist(),reward=reward,done=done)

def load_fixed_case(metadata_path=None,obs_mode='extra_feature'):
    d=json.loads((Path(metadata_path) if metadata_path else ROOT/'data/metadata.json').read_text(encoding="utf-8"))
    spec=d['teaching_case']; episode=d['episodes'][0]
    if d['n'] != 7 or type(spec['prefix_length']) is not int or not 0 < spec['prefix_length'] < len(episode['moves']):
        raise ValueError('固定案例棋盘或截取手数非法。')
    digest=hashlib.sha256(json.dumps(episode['moves'],separators=(',',':')).encode()).hexdigest()
    if digest != spec['moves_sha256']: raise ValueError('固定案例源对局校验失败。')
    env=GoGame(d['n'],obs_mode); env.reset()
    prefix=episode['moves'][:spec['prefix_length']]
    for action in prefix:
        if env.ended or not 0 <= action < env.action_space_size or not env.action_mask[action]: raise ValueError('案例落子非法。')
        env.step(action)
    if env.ended: raise ValueError('固定案例不应终局。')
    return env,prefix,dict(case_id=spec['case_id'],dataset_version=d['version'],path='code/mcts/data/metadata.json',
        generator=d['generator'],episode_id=episode['id'],seed=episode['seed'],prefix_length=len(prefix),moves_sha256=digest,review=spec['review'])

def evaluation(c,callback=None,cancel=None):
    if c['n']!=7: raise ValueError('固定案例使用 7×7，请恢复默认配置后完成正式实验。')
    models={s:load_stage(s) for s in ['initial','round_1','final']}
    log=json.loads((RESULTS/'training.json').read_text(encoding="utf-8")); started=time.perf_counter(); rows=[]
    cfg=MCTSConfig(C=c['C'],n_search=c['n_search'])
    for stage,model in models.items():
        if stage=='initial':
            games=[]
            emit(callback,f'初始模型对 Random 评测：0/{2*c["eval_pairs"]}')
            for pair in range(c['eval_pairs']):
                for color in [1,-1]:
                    if cancel: cancel()
                    games.append(play_match(GoGame(c['n'],c['obs_mode']),model,None,color,cfg,c['seed']+4000+pair,cancel))
                    emit(callback,f'初始模型对 Random 评测：{len(games)}/{2*c["eval_pairs"]}')
        else:
            row=log['rounds'][0 if stage=='round_1' else -1]
            if row['model_hash']!=model_hash(model): raise ValueError('检查点与训练记录不一致。')
            games=row['baseline']['details']
        rows.append(dict(stage=stage,model_hash=model_hash(model),seconds=sum(g['seconds'] for g in games),**match_summary(games),
            black=match_summary([g for g in games if g['color']==1]),white=match_summary([g for g in games if g['color']==-1]),details=games))
    env,prefix,source=load_fixed_case(obs_mode=c['obs_mode'])
    case_models=dict(models)
    for iteration in [10,20,30,40]:
        if iteration<=c['iterations']: case_models[f'round_{iteration}']=load_stage(f'round_{iteration}')
    cases={}
    emit(callback,f'生成固定案例：0/{len(case_models)}')
    for stage,model in case_models.items():
        cases[stage]={**make_case(model,env,c,stage,prefix,cancel),'source':source}
        emit(callback,f'生成固定案例：{len(cases)}/{len(case_models)}')
    result=dict(kind='evaluation',config=c,run_id=log['run_id'],rows=rows,seconds=time.perf_counter()-started)
    if cancel: cancel()
    json_write(RESULTS/'case.json',dict(format='AI2026_HW2_cases',run_id=log['run_id'],cases=cases))
    json_write(RESULTS/'evaluation.json',result)
    emit(callback,'模型比较与固定案例已生成',result=result)
    return result
