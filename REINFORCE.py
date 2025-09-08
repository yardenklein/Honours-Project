import torch
import gymnasium as gym
from gridworld import GridWorldEnv

max_steps = 50_000
max_episode_steps = 70
episode_number = 0
step = 0
lr = 0.001
gamma = 0.99

env = GridWorldEnv(render_mode=None,size=5)

nn = torch.nn.Sequential(
    torch.nn.Linear(env.observation_space.shape[0], 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, env.action_space.n),
    torch.nn.Softmax(dim=-1)
)
optim = torch.optim.Adam(nn.parameters(), lr=lr)

while step <= max_steps:
    
    env.episode_number = episode_number
    obs = torch.tensor(env.reset()[0], dtype=torch.float)    
    done = False
    Actions, States, Rewards = [], [], []
    step_in_episode = 0

    while not done and step_in_episode < max_episode_steps:
        probs = nn(obs)
        dist = torch.distributions.Categorical(probs=probs)        
        action = dist.sample().item()
        obs_, rew, done, truncated, _ = env.step(action)
        
        Actions.append(torch.tensor(action, dtype=torch.int))
        States.append(obs)
        Rewards.append(rew)

        obs = torch.tensor(obs_, dtype=torch.float)

        step += 1
        step_in_episode += 1
        
    print(step_in_episode)

    step_in_episode = 0
    episode_number += 1
        
    DiscountedReturns = []
    for t in range(len(Rewards)):
        G = 0.0
        for k, r in enumerate(Rewards[t:]):
            G += (gamma**k)*r
        DiscountedReturns.append(G)
    
    for State, Action, G in zip(States, Actions, DiscountedReturns):
        probs = nn(State)
        dist = torch.distributions.Categorical(probs=probs)    
        log_prob = dist.log_prob(Action)
        
        loss = - log_prob*G
        
        optim.zero_grad()
        loss.backward()
        optim.step()

    
        


# %% Play

for _ in range(5):
    Rewards = []
    
    obs = torch.tensor(env.reset()[0], dtype=torch.float)    
    done = False
    env.render()
    
    while not done:
        probs = nn(obs)
        c = torch.distributions.Categorical(probs=probs)        
        action = c.sample().item()
        
        obs_, rew, done, terminated, _info = env.step(action)
        env.render()

        obs = torch.tensor(obs_, dtype=torch.float)

        Rewards.append(rew)
    

    print(f'Reward: {sum(Rewards)}')
env.close()