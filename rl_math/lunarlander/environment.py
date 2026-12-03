"""Default LunarLander-v3 physics/rewards with observed ending events."""
import gymnasium as gym

OUTCOMES = ('landed', 'crash', 'out_of_bounds', 'timeout', 'other_termination')


def classify_outcome(*, terminated, truncated, body_contact, outside, asleep):
    """Exclusive ending labels. True termination takes precedence over a cap.

    A body collision wins even if the body is also asleep: in Gymnasium's
    source the final +100 assignment can override -100, so reward is no oracle.
    `landed` means non-crashing rest, including landings outside the pad.
    """
    if terminated:
        if body_contact:
            return 'crash'
        if outside:
            return 'out_of_bounds'
        return 'landed' if asleep else 'other_termination'
    return 'timeout' if truncated else None


class OutcomeEvents(gym.Wrapper):
    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        raw = self.unwrapped
        events = dict(body_contact=bool(raw.game_over), outside=abs(float(observation[0])) >= 1,
                      asleep=not raw.lander.awake)
        outcome = classify_outcome(terminated=terminated, truncated=truncated, **events)
        return observation, reward, terminated, truncated, dict(info, events=events, outcome=outcome)


def make_env(*, training=False, cap=1000, render_mode=None):
    """No training TimeLimit; separate evaluation has an external cap.

    Keep gravity, wind, observations, actions and all rewards at their defaults.
    All learners receive the actual successor before any caller-owned reset.
    """
    if type(cap) is not int or cap < 1:
        raise ValueError('cap must be a positive integer')
    return OutcomeEvents(gym.make('LunarLander-v3', continuous=False,
                                 max_episode_steps=-1 if training else cap,
                                 render_mode=render_mode))
