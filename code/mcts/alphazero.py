"""迭代自博弈训练入口：AlphaZero(env, trainer, config).learn()。"""
from pathlib import Path
import copy
import time
import numpy as np
from mcts.config import MCTSConfig
from mcts.puct_mcts import PUCTMCTS
from players.puct_player import PUCTPlayer
from self_play import execute_episode, augment_examples, winner_from_step


class AlphaZeroConfig:
    def __init__(self, n_train_iter=2, n_match_train=2, n_match_update=4,
                 n_match_eval=4, max_queue_length=8000, update_threshold=.5,
                 n_search=32, temperature=1., C=1., checkpoint_path='checkpoint', seed=2026):
        self.__dict__.update(locals()); del self.self
        if n_match_update < 2 or n_match_update % 2 or n_match_eval < 2 or n_match_eval % 2:
            raise ValueError('模型比较和评测局数必须为正偶数，以交换黑白。')
        if n_train_iter < 1 or n_match_train < 1 or max_queue_length < 1 or n_search < 1:
            raise ValueError('轮数、局数、队列长度与搜索次数必须为正。')
        if not 0 <= update_threshold <= 1 or temperature < 0 or C < 0:
            raise ValueError('阈值、温度或 C 非法。')


def comparison_openings(env, pairs, seed, plies=4):
    """Generate distinct legal openings independently of either model."""
    rng = np.random.default_rng(seed)
    openings, seen = [], set()
    for _ in range(max(100, pairs * 100)):
        game = env.fork(); game.reset(); prefix = []
        for _ in range(plies):
            legal = np.flatnonzero(game.action_mask[:-1])
            if not len(legal) or game.ended: break
            action = int(rng.choice(legal)); prefix.append(action); game.step(action)
        key = game.board_array.tobytes()
        if len(prefix) == plies and not game.ended and key not in seen:
            seen.add(key); openings.append(prefix)
            if len(openings) == pairs: return openings
    raise ValueError('无法生成足够的不同合法开局。')


def play_match(env, model, opponent, color, config, seed, cancel=None, opening=None):
    """opponent=None 表示 Random；奖励按黑方表示，记录完整轨迹。"""
    game=env.fork(); game.reset(); rng=np.random.default_rng(seed)
    opening = list(opening or [])
    for action in opening:
        if game.ended or not 0 <= action < game.action_space_size or not game.action_mask[action]:
            raise ValueError('比较开局包含非法动作或已终局。')
        game.step(action)
    players={color: PUCTPlayer(config,model,deterministic=True),
             -color: PUCTPlayer(config,opponent,deterministic=True) if opponent is not None else None}
    moves=opening.copy(); started=time.perf_counter()
    while not game.ended:
        if cancel: cancel()
        actor=game.current_player
        player=players[actor]
        if player is None:
            action=int(rng.choice(np.flatnonzero(game.action_mask)))
        else:
            action=int(player.play(game))
        moves.append(action)
        _, reward, done=game.step(action)
        other=players[-actor]
        if other is not None: other.opp_play(action)
        if done:
            winner=winner_from_step(actor,reward)
            return dict(color=color, seed=seed, opening=opening, winner=winner, outcome=winner*color, moves=moves, seconds=time.perf_counter()-started)


def match_summary(games):
    return dict(games=len(games), wins=sum(g['outcome']==1 for g in games), draws=sum(g['outcome']==0 for g in games), losses=sum(g['outcome']==-1 for g in games))


class AlphaZero:
    def __init__(self, env, net, config):
        self.env, self.net, self.config = env, net, config
        self.last_net=net.copy()
        self.mcts_config=MCTSConfig(C=config.C,n_search=config.n_search,temperature=config.temperature)
        self.train_eamples_queue=[]
        self.progress=self.cancel=None
        self.rounds=[]; self.episodes=[]; self.episode_index=0

    def emit(self, message, **extra):
        if self.cancel: self.cancel()
        if self.progress: self.progress(dict(message=message, **extra))

    def execute_episode(self):
        cfg=copy.copy(self.mcts_config); cfg.with_noise=True
        seed=self.config.seed+1000+self.episode_index
        examples, record=execute_episode(self.env,self.net,cfg,seed,self.cancel)
        self.episode_index+=1; self.episodes.append(record)
        return augment_examples(examples)

    def compare(self):
        games=[]
        seed=self.config.seed+3000+100*len(self.rounds)
        openings=comparison_openings(self.env,self.config.n_match_update//2,seed)
        for pair, opening in enumerate(openings):
            for color in [1,-1]:
                games.append(play_match(self.env,self.net,self.last_net,color,self.mcts_config,seed+pair,self.cancel,opening))
                self.emit(f'候选模型与旧模型比较：{len(games)}/{self.config.n_match_update}')
        return games

    def evaluate_games(self, iteration=None):
        label=f'第 {iteration}/{self.config.n_train_iter} 轮 · 保留模型对 Random 评测' if iteration is not None else '对 Random 评测'
        games=[]
        self.emit(f'{label}：0/{self.config.n_match_eval}')
        for pair in range(self.config.n_match_eval//2):
            for color in [1,-1]:
                games.append(play_match(self.env,self.net,None,color,self.mcts_config,self.config.seed+4000+pair,self.cancel))
                self.emit(f'{label}：{len(games)}/{self.config.n_match_eval}')
        return games

    def evaluate(self, show_log=True):
        """返回 (总计, 执黑, 执白)，每项为 [胜,负,和]。"""
        games=self.evaluate_games()
        def counts(items):
            r=match_summary(items)
            return np.array([r['wins'],r['losses'],r['draws']])
        result=(counts(games),counts([g for g in games if g['color']==1]),counts([g for g in games if g['color']==-1]))
        if show_log: self.emit('Random 评测完成：'+str(result[0].tolist()))
        return result

    def round_robin(self, K=20, window_size=None):
        """为 HW1_3 保留的可选 Elo 输入接口；本次作业不要求运行。"""
        if K < 2 or K % 2: raise ValueError('K 必须为正偶数。')
        folder=Path(self.config.checkpoint_path)
        checkpoints=sorted(folder.glob('iter_*.pth.tar'),key=lambda p:int(p.name.split('_')[1].split('.')[0]))
        window_size=len(checkpoints) if window_size is None else window_size
        if window_size < 1: raise ValueError('window_size 必须为正。')
        results=[]
        def compare_files(p1,p2):
            first=self.net.copy();first.load_checkpoint(folder,p1.name)
            second=None
            if p2 is not None:
                second=self.net.copy();second.load_checkpoint(folder,p2.name)
            openings=comparison_openings(self.env,K//2,self.config.seed+5000) if second is not None else [[] for _ in range(K//2)]
            games=[play_match(self.env,first,second,color,self.mcts_config,self.config.seed+5000+pair,self.cancel,opening)
                   for pair,opening in enumerate(openings) for color in [1,-1]]
            for color in [1,-1]:
                r=match_summary([g for g in games if g['color']==color])
                a,b=p1.name,p2.name if p2 else 'baseline'
                results.append(dict(p1=a if color==1 else b,p2=b if color==1 else a,
                    p1_win=r['wins'] if color==1 else r['losses'],p2_win=r['losses'] if color==1 else r['wins'],draw=r['draws']))
        for i,p1 in enumerate(checkpoints):
            for p2 in checkpoints[max(0,i-window_size):i]: compare_files(p1,p2)
            compare_files(p1,None)
        return results

    def learn(self):
        c=self.config; folder=Path(c.checkpoint_path); folder.mkdir(parents=True,exist_ok=True)
        np.random.seed(c.seed)
        self.net.save_checkpoint(folder,'initial.pth.tar')
        self.net.save_checkpoint(folder,'iter_0000.pth.tar')
        for iteration in range(1,c.n_train_iter+1):
            started=time.perf_counter(); first=len(self.episodes)
            for i in range(c.n_match_train):
                self.emit(f'第 {iteration}/{c.n_train_iter} 轮：自博弈 {i+1}/{c.n_match_train}')
                self.train_eamples_queue += self.execute_episode()
            self.train_eamples_queue=self.train_eamples_queue[-c.max_queue_length:]
            self.net.save_checkpoint(folder,'temp.pth.tar')
            # 新旧模型比较前，显式加载训练前的模型参数。
            self.last_net=self.net.copy()
            self.last_net.load_checkpoint(folder,'temp.pth.tar')
            if hasattr(self.net,'seed'): self.net.seed=c.seed+2000+iteration
            if hasattr(self.net,'cancel'): self.net.cancel=self.cancel
            if hasattr(self.net,'progress'):
                self.net.progress=lambda row:self.emit(f'第 {iteration} 轮训练：epoch {row["epoch"]}',metrics=row)
            self.emit(f'第 {iteration} 轮：训练 {len(self.train_eamples_queue)} 个样本')
            history=self.net.train(self.train_eamples_queue)
            self.net.save_checkpoint(folder,f'candidate_{iteration:04}.pth.tar')
            games=self.compare(); stats=match_summary(games)
            decisive=stats['wins']+stats['losses']
            win_rate=stats['wins']/decisive if decisive else 1.
            accepted=bool(win_rate > c.update_threshold)
            if not accepted: self.net.load_checkpoint(folder,'temp.pth.tar')
            self.net.save_checkpoint(folder,f'iter_{iteration:04}.pth.tar')
            self.net.save_checkpoint(folder,'best.pth.tar')
            # 每轮评测择优后的保留模型，包括候选被拒绝的轮次。
            baseline=self.evaluate_games(iteration)
            row=dict(iteration=iteration,episodes=self.episodes[first:],samples=sum(e['positions'] for e in self.episodes[first:]),
                     augmented_samples=sum(e['positions'] for e in self.episodes[first:])*8,queue_samples=len(self.train_eamples_queue),
                     history=history if isinstance(history,list) else [],training_seed=c.seed+2000+iteration,
                     comparison=dict(**stats,win_rate=win_rate,all_draws=not bool(decisive),details=games),accepted=accepted,
                     baseline=dict(**match_summary(baseline),details=baseline),seconds=time.perf_counter()-started)
            self.rounds.append(row)
            # Save completed round metadata for recovery.
            import json
            (folder / "progress.json").write_text(json.dumps(dict(rounds=self.rounds),ensure_ascii=False),encoding="utf-8")
            self.emit(f'第 {iteration} 轮完成：'+('接受候选模型' if accepted else '保留旧模型'),round=row)
        return self.rounds


if __name__ == '__main__':
    import argparse
    from workflow import load_config, training
    p=argparse.ArgumentParser(); p.add_argument('--config'); a=p.parse_args()
    training(load_config(a.config),lambda e:print(e['message'],flush=True))
