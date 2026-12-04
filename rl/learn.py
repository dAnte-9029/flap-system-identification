"""SB3 PPO on one frozen model with synchronized physical-time budgets."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv
from actions import HERE,OUT
from block_dynamics import load
from environment import Environment

LOCAL=HERE/'.local'
class Batch(VecEnv):
    def __init__(self,env):
        self.sim=env
        obs=env.observe()
        super().__init__(env.n,spaces.Box(-20.,20.,shape=(obs.shape[-1],),dtype=np.float32),
                         spaces.Box(-1.,1.,shape=(env.decoder.dim,),dtype=np.float32))
    def reset(self):
        return self.sim.reset().cpu().numpy()
    def step_async(self,actions):self.actions=actions
    def step_wait(self):
        obs,reward,done,flags=self.sim.step(torch.as_tensor(self.actions,device=self.sim.device))
        mask=done.cpu().numpy()
        infos=[{} for _ in mask]
        for j in np.flatnonzero(mask):
            infos[j]={'terminal_observation':obs[j].cpu().numpy(),'TimeLimit.truncated':bool(flags['truncated'][j]),
                      'failed':bool(flags['failed'][j])}
        self.sim.replace(mask)
        return self.sim.observe().cpu().numpy(),reward.cpu().numpy(),mask,infos
    def close(self):pass
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
    def get_attr(self,attr_name,indices=None):
        if attr_name=='render_mode':return [None for _ in self._get_indices(indices)]
        return [getattr(self.sim,attr_name) for _ in self._get_indices(indices)]
    def set_attr(self,attr_name,value,indices=None):setattr(self.sim,attr_name,value)
    def env_method(self,method_name,*args,indices=None,**kwargs):
        raise NotImplementedError(method_name)

class Curve(BaseCallback):
    def __init__(self,kind):
        super().__init__();self.rows=[];self.kind=kind
    def _on_rollout_start(self):self.rewards=[];self.failed=0;self.ended=0
    def _on_step(self):
        self.rewards.append(self.locals['rewards'].mean())
        self.failed+=sum(x.get('failed',False) for x in self.locals['infos'])
        self.ended+=self.locals['dones'].sum()
        return True
    def _on_rollout_end(self):
        self.rows.append([len(self.rows)+1,self.num_timesteps,np.mean(self.rewards)/.2,self.failed,self.ended])
        pd.DataFrame(self.rows,columns=['rollout','decisions','reward_per_s','failures','episodes']).to_csv(OUT/f'curve_{self.kind}.csv',index=False)

def train(kind):
    torch.set_num_threads(2);torch.manual_seed(17);np.random.seed(17)
    env=Batch(Environment(load('Full',17),'train',128,kind))
    ppo=PPO('MlpPolicy',env,n_steps=20,batch_size=512,n_epochs=4,learning_rate=3e-4,
            gamma=np.exp(-.2/4),gae_lambda=np.exp(-.2/2),clip_range=.2,ent_coef=0.,max_grad_norm=.5,
            policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),log_std_init=-.8),seed=17,device='cpu',verbose=0)
    LOCAL.mkdir(exist_ok=True)
    ppo.save(LOCAL/f'{kind}_initial')
    ppo.learn(128*20*48,callback=Curve(kind))
    ppo.save(LOCAL/kind)
    print('completed',kind,ppo.num_timesteps,flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('kind',choices=['A','B','C'])
    train(arg.parse_args().kind)
