"""公开检查：已知数值、梯度、视角、历史状态、完整对局与模型协议。"""
from pathlib import Path
import sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from env.go.go_env import GoGame
from mcts.node import MCTSNode
from mcts.config import MCTSConfig
from mcts.puct_mcts import PUCTMCTS,legal_policy,terminal_value
from model.linear_model import NumpyLinearModel
from model.linear_model_trainer import NumpyLinearModelTrainer,NumpyModelTrainingConfig
from self_play import capture_sample,value_targets,execute_episode,winner_from_step,get_symmetries

def model(n=7,mode='board'):
    e=GoGame(n,mode)
    return NumpyLinearModelTrainer(e.observation_size,e.action_space_size,NumpyLinearModel(e.observation_size,e.action_space_size))

def test_known_loss_and_no_broadcast():
    m=model().net
    assert m.loss_v(np.array([[.5],[-.5]]),np.array([[1.],[-1.]]))==.25
    try: m.loss_v(np.zeros((2,1)),np.zeros(2))
    except ValueError: pass
    else: raise AssertionError('必须拒绝隐式广播')

def test_gradient_finite_difference():
    m=model(2).net; rng=np.random.default_rng(9)
    m.w_v[:]=rng.normal(size=4)*.2; m.b_v[:]=.1
    for count in [1,4]:
        x=rng.normal(size=(count,4)); z=rng.uniform(-1,1,(count,1))
        dw,db=m.grad_v(x,z)
        for name,grad in [('w_v',dw),('b_v',db)]:
            a=getattr(m,name)
            assert a.shape==grad.shape
            for idx in np.ndindex(a.shape):
                v=float(a[idx]);h=1e-6
                try:
                    a[idx]=v+h; plus=m.loss_v(m.forward_v(x),z)
                    a[idx]=v-h; minus=m.loss_v(m.forward_v(x),z)
                finally: a[idx]=v
                assert np.isclose(grad[idx],(plus-minus)/(2*h),atol=1e-6,rtol=1e-4)

def test_extreme_logits_and_tail_batch():
    t=model(2);t.net.b_pi[0]=1000
    pi,v=t.predict(np.zeros((2,2)))
    assert np.isfinite(pi).all() and np.isclose(pi.sum(),1)
    examples=[(np.ones((2,2)),np.eye(5)[1],1.)]*3
    t.config=NumpyModelTrainingConfig(epochs=2,batch_size=128)
    before=t.net.w_v.copy(); history=t.train(examples)
    assert history[-1]['updates']==2 and not np.array_equal(before,t.net.w_v)
    assert np.isfinite(history[0]['train']['policy_loss'])

def test_copy_and_checkpoint():
    t=model();t.net.w_v[:]=.2;t.config.lr=.04
    c=t.copy();c.net.w_v[0]=3;c.config.lr=.1
    assert t.net.w_v[0]==.2 and t.config.lr==.04
    with tempfile.TemporaryDirectory() as d:
        t.save_checkpoint(d,'test.pth.tar');c.load_checkpoint(d,'test.pth.tar')
        for a,b in zip(t.predict(np.ones((7,7))),c.predict(np.ones((7,7)))): assert np.array_equal(a,b)

def test_hw1_environment_and_extra_features():
    a=GoGame(7);b=GoGame(7,'extra_feature');a.reset();b.reset()
    for action in [16,32,18,30,24]:
        a.step(action);b.step(action)
        assert np.array_equal(a.observation,b.board_array) and np.array_equal(a.action_mask,b.action_mask)
    obs=b.observation.copy();p=b.current_player
    canonical=b.compute_canonical_form_obs(obs,p)
    assert canonical.shape==(247,) and np.array_equal(canonical[:49],a.observation.reshape(-1)*p)
    b.step(10)
    assert np.array_equal(canonical,b.compute_canonical_form_obs(obs,p))
    c=b.fork();assert c.obs_mode=='extra_feature' and np.array_equal(c.observation,b.observation)

def test_single_state_model_protocol():
    e=GoGame(7);e.reset();e.step(16)
    class Spy:
        def predict(self,x):
            assert x.shape==(7,7) and np.array_equal(x,-e.observation)
            return np.ones(50)/50,np.array([.3])
    t=PUCTMCTS(e,Spy(),MCTSConfig(n_search=1))
    pi,v=t.evaluate_leaf(t.root)
    assert pi.shape==(50,) and np.isclose(v,.3)

def test_puct_prior_and_legal_visits():
    e=GoGame(7);e.reset();e.step(16);before=e.observation.copy()
    class Prior:
        def predict(self,x):
            p=np.zeros(50);p[24]=1
            return p,np.zeros(1)
    t=PUCTMCTS(e,Prior(),MCTSConfig(n_search=12))
    pi=t.search(trace=True)
    assert t.events[0]['path'][0]==24 and pi[16]==0 and np.isclose(pi.sum(),1)
    assert t.root.child_N_visit.sum()==12 and np.array_equal(e.observation,before)
    sub=t.get_subtree(int(np.argmax(pi)));n=sub.root.child_N_visit.sum();sub.search()
    assert sub.root.child_N_visit.sum()==n+12

def test_terminal_and_backup_perspective():
    e=GoGame(7);e.reset();e.step(0);e.step(49)
    root=MCTSNode(None,e,0);leaf=root.add_child(49)
    assert leaf.done and terminal_value(leaf)==-1
    PUCTMCTS.backup(leaf,terminal_value(leaf))
    assert root.child_V_total[49]==1 and root.child_N_visit[49]==1
    e=GoGame(7);e.reset();e.step(49);root=MCTSNode(None,e,0);leaf=root.add_child(49)
    assert terminal_value(leaf)==0

def test_sample_copy_and_value_targets():
    e=GoGame(7,'extra_feature');e.reset();e.step(16)
    p=legal_policy(np.ones(50),e.action_mask);obs=e.get_canonical_form_obs().copy()
    sample=capture_sample(e,p);p[:]=0;e.step(32)
    assert np.array_equal(sample['obs'],obs) and np.isclose(sample['policy'].sum(),1)
    assert np.array_equal(value_targets([{'player':1},{'player':-1}],-1),[[-1],[1]])
    assert np.array_equal(value_targets([{'player':1},{'player':-1}],0),[[0],[0]])

def test_eight_symmetries_and_extra_feature_alignment():
    e=GoGame(7,'extra_feature');e.reset();e.step(16);e.step(32);e.step(17)
    x=e.get_canonical_form_obs();p=np.zeros(50);p[10]=.7;p[-1]=.3
    pairs=get_symmetries(x,p)
    assert len(pairs)==8 and len({a.tobytes() for a,b in pairs})==8
    for a,b in pairs:
        assert a.shape==(247,) and b[-1]==.3 and np.isclose(b.sum(),1)
        assert a[-1]==1 and a[196]==1
        # The target and the legal-action feature are transformed together.
        assert a[197+np.argmax(b[:-1])]==1

def test_complete_episode_labels_and_replay():
    e=GoGame(7,'extra_feature');t=model(7,'extra_feature')
    examples,record=execute_episode(e,t,MCTSConfig(n_search=4),seed=87)
    e.reset()
    for (obs,pi,z),action in zip(examples,record['moves']):
        assert np.array_equal(obs,e.get_canonical_form_obs())
        assert np.isclose(pi.sum(),1) and np.all(pi[e.action_mask==0]==0)
        assert z==record['winner']*e.current_player
        actor=e.current_player;_,reward,done=e.step(action)
    assert done and winner_from_step(actor,reward)==record['winner']
