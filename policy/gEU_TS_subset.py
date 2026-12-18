"""Subset Thompson sampling for the stochastic MASA model with known logit responses.

Put this file in policy/ and use the following Hydra policy target:

    _target_: policy.TS_subset.TS_Subset
    num_optimiser: 16

The existing runner supplies the model argument from its logit config.
"""

import numpy as np
from scipy.optimize import minimize


class TS_Subset:
    """Learn independent Bernoulli success probabilities for realised subsets."""

    def __init__(self, model, num_optimiser=16, prior_alpha=1.0, prior_beta=1.0,**kwargs):
        if model.name != "logit":
            raise ValueError("Use the existing logit model configuration.")
        if not isinstance(num_optimiser, int) or num_optimiser < 1:
            raise ValueError("num_optimiser must be a positive integer.")
        if not np.all(np.isfinite([prior_alpha, prior_beta])) or min(prior_alpha, prior_beta) <= 0:
            raise ValueError("Beta prior parameters must be finite and positive.")

        self.alg = {"model": model}  # MASA uses this for its parameter diagnostics.
        self.is_model_known = True
        self.is_reward_known = False
        self.num_optimiser = num_optimiser
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

    def update_data(self, player):
        """Receive the MASA environment through the existing policy interface."""
        self.player = player

    def _reset(self):
        num_agent = self.player.num_agent
        agent = self.player.agent_policy
        self.location = np.broadcast_to(np.asarray(agent.para_loc, dtype=float), (num_agent,))
        self.scale = np.broadcast_to(np.asarray(agent.para_shape, dtype=float), (num_agent,))
        if not np.all(np.isfinite(self.location)):
            raise ValueError("True logit locations must be finite.")
        if not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError("True logit scales must be finite and positive.")
        # The runner reads these fields for diagnostics. No acceptance model is fitted.
        self.alg["model"].para_loc = self.location.copy()
        self.alg["model"].para_shape = self.scale.copy()

        # Agent i is bit i in the subset index. Subset 0 has known zero reward.
        self.subset_bits = 1 << np.arange(num_agent, dtype=np.int64)
        self.alpha = np.full(1 << num_agent, self.prior_alpha, dtype=float)
        self.beta = np.full(1 << num_agent, self.prior_beta, dtype=float)
        self.success_value = float(self.player.reward_generator.r)
        if not np.isfinite(self.success_value) or self.success_value <= 0:
            raise ValueError("The Bernoulli reward generator must have a positive success value.")

        self.bounds = [(0.0, 1.0)] * num_agent
        self.previous_c = np.clip(self.location, 0.0, 1.0)
        self.last_observed_round = 0

    def _record_reward(self, agent_response, reward):
        response = np.asarray(agent_response)
        if response.shape != self.subset_bits.shape or not np.all((response == 0) | (response == 1)):
            raise ValueError("Expected one binary acceptance indicator per agent.")
        subset = int(response @ self.subset_bits)
        if subset == 0:
            if reward != 0:
                raise ValueError("The empty subset must have zero project reward.")
            return
        if reward == self.success_value:
            self.alpha[subset] += 1
        elif reward == 0:
            self.beta[subset] += 1
        else:
            raise ValueError("Expected the gross Bernoulli project reward before payments.")

    def run(self, curr_round, max_round, previous_agent_response=None,
            previous_incentive=None, previous_reward=None):
        """Update from the previous round and return the current payment vector."""
        if curr_round == 1:
            self._reset()
        elif self.last_observed_round < curr_round - 1:
            self._record_reward(previous_agent_response, previous_reward)
            self.last_observed_round = curr_round - 1

        sampled_reward = np.zeros_like(self.alpha)
        sampled_reward[1:] = self.success_value * np.random.beta(self.alpha[1:], self.beta[1:])
        self.previous_c = self._optimise(sampled_reward)
        return self.previous_c.copy()

    @staticmethod
    def _expected_reward(probabilities, reward):
        """Return expected reward and its derivatives in acceptance probability."""
        # Pair values for accepting and rejecting the current agent, then average.
        # Eliminating agents in bit order sums over every possible subset.
        levels = [reward]
        for probability in probabilities:
            without = levels[-1][::2]
            with_agent = levels[-1][1::2]
            levels.append((1.0 - probability) * without + probability * with_agent)

        # Propagate the probabilities of agents that have yet to be averaged out.
        derivative = np.empty_like(probabilities)
        weights = np.ones(1)
        for agent in range(len(probabilities) - 1, -1, -1):
            values = levels[agent]
            derivative[agent] = weights @ (values[1::2] - values[::2])
            if agent > 0:
                probability = probabilities[agent]
                next_weights = np.empty_like(values)
                next_weights[::2] = weights * (1.0 - probability)
                next_weights[1::2] = weights * probability
                weights = next_weights
        return float(levels[-1][0]), derivative

    def _objective(self, cost, reward):
        probabilities = np.asarray(self.player.agent_policy.prob_accept(cost), dtype=float)
        project_reward, marginal_reward = self._expected_reward(probabilities, reward)
        # Only agents who accept are paid. Differentiate the true logit response.
        dp_db = probabilities * (1.0 - probabilities) / self.scale
        expected_payments = probabilities @ cost
        gradient = (marginal_reward - cost) * dp_db - probabilities
        return expected_payments - project_reward, -gradient

    def EU_value(self, cost, reward):
        """Return negative expected utility, matching the existing policy convention.

        reward[mask] is the sampled gross project reward for that subset.
        """
        return self._objective(np.asarray(cost, dtype=float), np.asarray(reward, dtype=float))[0]

    def _optimise(self, reward):
        best_cost = np.zeros_like(self.previous_c)
        best_value = self.EU_value(best_cost, reward)
        for start in range(self.num_optimiser):
            if start == 0:
                initial = self.previous_c
            elif start == 1:
                initial = np.clip(self.location, 0.0, 1.0)
            else:
                initial = np.clip(
                    self.location + self.scale * np.random.uniform(-1.0, 1.0, self.location.size),
                    0.0, 1.0,
                )

            initial_value = self.EU_value(initial, reward)
            if initial_value < best_value:
                best_value, best_cost = initial_value, initial
            result = minimize(
                self._objective, initial, args=(reward,), jac=True,
                method="L-BFGS-B", bounds=self.bounds,
            )
            if np.isfinite(result.fun) and result.fun < best_value:
                best_value, best_cost = result.fun, result.x
        return best_cost
