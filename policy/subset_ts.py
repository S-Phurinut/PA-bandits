"""Subset Thompson sampling for the deterministic MABA experiment.

Place this file next to IPA_full.py in the policy directory and use the
Hydra target policy.subset_ts.SubsetTS with type_arm: subset-based.
The policy assumes participation costs in (0, 1], so a zero offer excludes
an agent under MABA_model's acceptance rule. Each nonempty subset has its
own Beta(1, 1) prior. As in Count-TS, the empty set has known reward zero.
Time and memory scale exponentially with the number of agents.
"""

import math

import numpy as np


class SubsetTS:
    """Explore costs by parallel binary search, then sample rewards by subset."""

    def __init__(
        self,
        type_arm="subset-based",
        num_cost_learning="log2T",
        cost_alg="MultiBinSearch",
        bandit_alg="TS",
        name="Subset-TS",
        is_reward_known=False,
        is_cost_known=False,
        min_sample_required=0,
        include_arm0=True,
        **options,
    ):
        if type_arm != "subset-based" or bandit_alg != "TS":
            raise ValueError("SubsetTS requires type_arm='subset-based' and bandit_alg='TS'.")
        if cost_alg != "MultiBinSearch" or is_reward_known:
            raise ValueError("SubsetTS uses MultiBinSearch and unknown Bernoulli rewards.")
        unused_ts_options = {
            "bandit_alg_paras",
            "max_resampling_inc",
            "max_resampling_concave",
            "stopping_criteria",
            "filtering_arm0_criteria",
            "prior",
        }
        unsupported = [
            key for key, value in options.items()
            if key not in unused_ts_options or value is not None
        ]
        if unsupported:
            raise ValueError(f"Unsupported SubsetTS options: {', '.join(sorted(unsupported))}")

        self.name = name
        self.num_cost_learning = num_cost_learning
        self.is_reward_known = is_reward_known
        self.is_cost_known = is_cost_known
        self.min_sample_required = min_sample_required
        self.include_arm0 = include_arm0

    def update_data(self, player):
        self.player = player

    def _start(self, max_round):
        num_agents = self.player.num_agent
        self.agent_bits = 1 << np.arange(num_agents, dtype=np.int64)
        self.num_subsets = 1 << num_agents
        self.successes = np.zeros(self.num_subsets, dtype=np.int64)
        self.failures = np.zeros_like(self.successes)
        self.best_incentive = np.zeros(num_agents)

        self.lower_cost = np.zeros(num_agents)
        self.upper_cost = np.ones(num_agents)
        if self.is_cost_known:
            self.upper_cost = np.array(self.player.cost, dtype=float, copy=True)
            if np.any((self.upper_cost <= 0) | (self.upper_cost > 1)):
                raise ValueError("SubsetTS expects participation costs in (0, 1].")
            self.cost_rounds = 0
        else:
            cost_schedules = {
                "log2T": math.ceil(math.log2(max_round)),
                "num_agent": num_agents,
                "T": max_round,
            }
            self.cost_rounds = cost_schedules.get(self.num_cost_learning, self.num_cost_learning)
            if not isinstance(self.cost_rounds, (int, np.integer)) or self.cost_rounds < 0:
                raise ValueError("num_cost_learning must be nonnegative or a supported schedule.")

    def _observe(self, response, incentive, reward, during_cost_learning):
        accepted = np.asarray(response, dtype=bool)
        if during_cost_learning:
            offers = np.asarray(incentive)
            self.lower_cost[~accepted] = offers[~accepted]
            self.upper_cost[accepted] = offers[accepted]

        # Use the realised participants, including during cost exploration.
        subset = int(self.agent_bits[accepted].sum())
        if subset == 0:
            return
        if reward == 1:
            self.successes[subset] += 1
        elif reward == 0:
            self.failures[subset] += 1
        else:
            raise ValueError("previous_reward must be the gross Bernoulli outcome (0 or 1).")

    def _set_subset_costs(self):
        self.subset_costs = np.zeros(self.num_subsets)
        for bit, cost in zip(self.agent_bits, self.upper_cost):
            # Adding this agent copies every subset of the preceding agents.
            self.subset_costs[bit:2 * bit] = self.subset_costs[:bit] + cost

    def _contract(self, subset):
        return np.where((subset & self.agent_bits) != 0, self.upper_cost, 0.0)

    def run(
        self,
        *,
        curr_round,
        max_round,
        previous_agent_response=None,
        previous_incentive=None,
        previous_reward=None,
    ):
        if curr_round == 1:
            self._start(max_round)
        else:
            self._observe(
                previous_agent_response,
                previous_incentive,
                previous_reward,
                during_cost_learning=curr_round - 1 <= self.cost_rounds,
            )

        if curr_round <= self.cost_rounds:
            return (self.lower_cost + self.upper_cost) / 2
        if curr_round == self.cost_rounds + 1:
            self._set_subset_costs()

        # Mask zero is the empty set. Learn only the nonempty arms.
        successes = self.successes[1:]
        failures = self.failures[1:]
        observations = successes + failures
        costs = self.subset_costs[1:]

        if observations.min() < self.min_sample_required:
            selected_subset = int(np.argmin(observations)) + 1
        else:
            sampled_net_rewards = np.random.beta(1 + successes, 1 + failures) - costs
            selected_subset = int(np.argmax(sampled_net_rewards)) + 1
            if self.include_arm0 and sampled_net_rewards[selected_subset - 1] < 0:
                selected_subset = 0

        # The simulator logs the value of the recommended contract separately.
        empirical_means = np.full(costs.shape, -np.inf)
        np.divide(successes, observations, out=empirical_means, where=observations > 0)
        empirical_net_rewards = empirical_means - costs
        recommended_subset = int(np.argmax(empirical_net_rewards)) + 1
        if self.include_arm0 and empirical_net_rewards[recommended_subset - 1] <= 0:
            recommended_subset = 0
        elif not np.any(observations):
            recommended_subset = int(np.argmin(costs)) + 1
        self.best_incentive = self._contract(recommended_subset)
        return self._contract(selected_subset)
