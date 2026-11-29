"""One transition with the explicit action scaling and raw reward recorded."""
import time
import numpy as np


def transition(env, agent, observation, step):
    before = np.array(env.unwrapped.state, copy=True)
    start = time.perf_counter()
    inp, policy_action, env_action = agent.act(observation)
    after_obs, reward, terminated, truncated, _ = env.step(env_action)
    duration = time.perf_counter() - start
    after = np.array(env.unwrapped.state, copy=True)
    row = dict(step=step, elapsed_steps=env._elapsed_steps,
               obs_before=np.asarray(observation).tolist(), obs_after=after_obs.tolist(),
               state_before=before.tolist(), state_after=after.tolist(),
               theta_before=before[0], theta_dot_before=before[1],
               theta_after=after[0], theta_dot_after=after[1],
               policy_input=inp.tolist(), policy_action=policy_action.tolist(), env_action=env_action.tolist(),
               reward=float(reward), terminated=bool(terminated), truncated=bool(truncated),
               duration_seconds=duration)
    return after_obs, row
