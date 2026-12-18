import numpy as np
import scipy.signal
import scipy.signal.windows
from scipy.stats import beta as beta_dist
import cvxpy as cp

# Patch older import name for PyMC compatibility
if not hasattr(scipy.signal, "gaussian"):
    scipy.signal.gaussian = scipy.signal.windows.gaussian
import pymc as pm
import pytensor.tensor as pt

import scipy as sc
import math
from poibin import PoiBin


class TS_Gibbs_Monotone_EU():  # EU with agent approx model
    def __init__(self, type_arm,
                 num_burnin_sweeps=0, num_sweeps=100, random_scan=True, eps=1e-12, init_sweep_appr='once', **alg):
        self.type_arm = type_arm
        self.alg = alg
        self.num_cost_learning = self.alg['num_cost_learning']
        if "cost_alg" in self.alg:
            self.cost_alg = self.alg['cost_alg']
        else:
            self.cost_alg = None
            self.num_cost_learning = 0

        if 'is_reward_known' in alg:
            self.is_reward_known = alg['is_reward_known']
        else:
            self.is_reward_known = False

        if 'is_model_known' in alg:
            self.is_model_known = alg['is_model_known']
        else:
            self.is_model_known = False

        self.num_optimiser = alg['num_optimiser']
        self.is_cost_learning_done = False
        self.is_model_training_done = False
        self.reset = True
        self.need_model_training = True
        self.num_burnin_sweeps = num_burnin_sweeps
        self.num_sweeps = num_sweeps
        self.random_scan = random_scan
        self.eps = eps
        self.init_sweep_appr = init_sweep_appr
        self.init_Gibb_sample = True
        self.best_incentive = None

        # -------- KL smoothing config --------
        self.kl_lambda = self.alg.get("kl_lambda", 0.0)
        self.kl_mode = self.alg.get("kl_mode", "forward")
        self.kl_decay = self.alg.get("kl_decay", None)

    def update_data(self, player):
        self.player = player

    def get_map_model_para(self):
        model = self.alg['model']

        if model.name == "logit":
            if model.para_type == "loc-shape":
                return {
                    "loc": np.array(model.para_loc, copy=True),
                    "shape": np.array(model.para_shape, copy=True),
                }

        elif model.name == "bayes-logit":
            if model.para_type == "loc-shape":
                loc = np.zeros((self.player.num_agent,))
                shape = np.zeros((self.player.num_agent,))
                for i in range(self.player.num_agent):
                    loc[i], shape[i] = model.get_MAP_estimator(agent_id=i)
                return {
                    "loc": loc,
                    "shape": shape,
                }

        raise ValueError("Unsupported model type for MAP parameter extraction")

    def optimize_incentive(self, est_reward, model_para, x0_first=None):
        eps = 0
        bnds = [(float(0 - eps), float(1 + eps)) for _ in range(self.player.num_agent)]

        best_EU = -math.inf
        best_cost = np.ones((self.player.num_agent,))

        for i in range(self.num_optimiser):
            if i == 0 and x0_first is not None:
                x0 = np.clip(np.array(x0_first, copy=True), 1e-6, 1 - 1e-6)
            elif i == 0:
                x0 = np.clip(self.previous_c, 1e-6, 1 - 1e-6)
            else:
                x0 = np.clip(np.random.rand(self.player.num_agent,), 0.01, 0.9)

            opt = sc.optimize.minimize(
                self.EU_value_with_model_para,
                x0=x0,
                bounds=bnds,
                args=(est_reward, model_para)
            )

            cost = opt.x
            EU = -opt.fun

            if cost is not None and EU > best_EU:
                best_EU = float(EU)
                best_cost = np.array(cost, copy=True)

        return best_cost, best_EU

    def run(self, **info):
        self.curr_round = info['curr_round']

        if info['curr_round'] == 1 and self.reset:
            self.is_cost_learning_done = False
            self.is_model_training_done = False
            self.need_model_training = True
            self.previous_c = np.ones((self.player.num_agent,)) / self.player.num_agent
            self.previous_p = np.ones((self.player.num_agent,)) / self.player.num_agent
            self.sum_reward = np.zeros((self.player.num_agent,))
            self.num_reward = np.zeros((self.player.num_agent,))
            self.posterior = np.zeros((self.num_sweeps, self.player.num_agent))
            self.first_init_Gibbs = True
            self.init_Gibb_sample = True

            if self.num_cost_learning == 'log2T':
                self.num_cost_learning = math.ceil(np.log2(info['max_round']))
            elif self.num_cost_learning == 'logT':
                self.num_cost_learning = math.ceil(np.log(info['max_round']))
            elif self.num_cost_learning == 'T1/2':
                self.num_cost_learning = math.ceil(np.sqrt(info['max_round']))

            if self.cost_alg == "uniformly-space":
                self.cost_list = list(np.linspace(1E-12, 1 - (1E-12), int(self.num_cost_learning)))

            if self.alg['prior'] is not None:
                if self.alg['prior'][0] == 'beta':
                    if self.alg['prior'][1][0] == 'fixed':
                        self.alpha = np.ones((self.player.num_agent,)) * self.alg['prior'][1][1]
                    elif self.alg['prior'][1][0] == 'linear':
                        self.alpha = np.linspace(self.alg['prior'][1][1], self.alg['prior'][1][2], num=self.player.num_agent)

                    if self.alg['prior'][2][0] == 'fixed':
                        self.beta = np.ones((self.player.num_agent,)) * self.alg['prior'][2][1]
                    elif self.alg['prior'][2][0] == 'linear':
                        self.beta = np.linspace(self.alg['prior'][2][1], self.alg['prior'][2][2], num=self.player.num_agent)
            else:
                self.alpha = np.ones((self.player.num_agent,)) * 1
                self.beta = np.ones((self.player.num_agent,))

        else:
            self.reset = False
            self.alg['model'].update_data(
                X=self.player.incentive_array[:(info['curr_round'] - 1), :],
                Y=self.player.agent_response_array[:(info['curr_round'] - 1), :]
            )

            # ----------Update agent model learning----------
            if info['curr_round'] > 1 and self.is_model_known is False and self.need_model_training is True:
                train_model = False
                if type(self.alg['model_training_appr']) == int:
                    if (info['curr_round'] - 1) % self.alg['model_training_appr'] == 0 or info['curr_round'] <= self.alg['model_training_max_round_1step']:
                        train_model = True
                else:
                    if self.alg['model_training_appr'] == 'once' and self.is_model_training_done is False:
                        train_model = True
                    elif self.alg['model_training_appr'] == 'T':
                        train_model = True
                    elif self.alg['model_training_appr'] == "adaptive-log10":
                        refit_step = max(int(10**(math.floor(np.log10(info['curr_round'])))), 1)
                        if info['curr_round'] % min(refit_step, self.alg['model_training_max_round_step']) == 0 or info['curr_round'] <= self.alg['model_training_max_round_1step']:
                            train_model = True
                        else:
                            train_model = False

                if train_model:
                    self.alg['model'].fit()

                if info['curr_round'] == self.num_cost_learning:
                    self.is_model_training_done = True

            # -----------Update Reward Data---------
            n = np.sum(info['previous_agent_response']) - 1
            if n >= 0:
                self.sum_reward[n] += info['previous_reward']
                self.num_reward[n] += 1

                if info['previous_reward'] > 0:
                    self.alpha[n] += 1
                else:
                    self.beta[n] += 1

        if info['curr_round'] <= self.num_cost_learning:
            if self.cost_alg == "uniformly-space":
                best_cost = np.ones((self.player.num_agent,)) * self.cost_list[int(info['curr_round'] - 1)]
                self.need_model_training = False
            elif self.cost_alg == "approx-D-optimal":
                best_cost = np.clip(self.approx_D_optimal(info['curr_round']), 0, 1)
                print("D-optimal next point=", best_cost)
                self.need_model_training = False

            self.best_incentive = np.array(best_cost, copy=True)

            if info['curr_round'] == self.num_cost_learning:
                self.is_cost_learning_done = True
                self.need_model_training = True
        else:
            self.need_model_training = True
            self.is_cost_learning_done = True

            # ====================Contracting Part============================
            if self.type_arm == 'participation-based':

                # ---------------Reward estimator -----------------
                if self.is_reward_known:
                    est_reward = np.array(self.player.reward_generator.mean)
                else:
                    if self.init_sweep_appr == "T":
                        self.init_Gibb_sample = True
                    elif self.init_sweep_appr == 1:
                        if self.first_init_Gibbs:
                            self.init_Gibb_sample = True
                        else:
                            self.init_Gibb_sample = False
                            self.gibb_sample = self.posterior[-1, :]

                    # ------------init Gibbs sample by Monotone regression-----------------
                    if self.init_Gibb_sample:
                        n = self.player.num_agent
                        f = cp.Variable(n)

                        cons = []
                        cons += [f[0] >= 0]
                        cons += [f[i + 1] - f[i] >= 0 for i in range(n - 1)]
                        cons += [f[n - 1] <= 1]

                        weights = np.zeros((n,))
                        TS_sample = np.zeros((n,))
                        for n in range(self.player.num_agent):
                            TS_sample[n] = np.random.beta(self.alpha[n], self.beta[n])
                            var = (self.alpha[n] * self.beta[n]) / (((self.alpha[n] + self.beta[n]) ** 2) * (self.alpha[n] + self.beta[n] + 1))
                            weights[n] = 1.0 / max(var, 1e-12)

                        weights = weights / np.max(weights)
                        obj = cp.Minimize(cp.sum(cp.multiply(weights, cp.square(TS_sample - f))))

                        prob = cp.Problem(obj, cons)
                        prob.solve(solver=cp.OSQP)

                        self.gibb_sample = np.array(f.value)
                        self.first_init_Gibbs = False
                        self.init_Gibb_sample = False

                    for k in range(int(self.num_burnin_sweeps + self.num_sweeps)):
                        if self.random_scan:
                            order = np.random.permutation(self.player.num_agent)
                        else:
                            order = range(self.player.num_agent)

                        for i in order:
                            L = 0.0 if i == 0 else self.gibb_sample[i - 1]
                            U = 1.0 if i == self.player.num_agent - 1 else self.gibb_sample[i + 1]

                            L = float(np.clip(L, 0.0, 1.0))
                            U = float(np.clip(U, 0.0, 1.0))
                            if U < L:
                                L, U = U, L

                            if U - L <= self.eps:
                                self.gibb_sample[i] = 0.5 * (L + U)
                                continue

                            a_i, b_i = float(self.alpha[i]), float(self.beta[i])

                            FL = beta_dist.cdf(L, a_i, b_i)
                            FU = beta_dist.cdf(U, a_i, b_i)

                            FL = float(np.clip(FL, 0.0, 1.0))
                            FU = float(np.clip(FU, 0.0, 1.0))

                            if FU - FL <= self.eps:
                                self.gibb_sample[i] = 0.5 * (L + U)
                                continue

                            u = np.random.uniform(FL + self.eps, FU - self.eps) if (FU - FL) > 2 * self.eps else np.random.uniform(FL, FU)
                            self.gibb_sample[i] = float(beta_dist.ppf(u, a_i, b_i))

                            if self.gibb_sample[i] < L:
                                self.gibb_sample[i] = L
                            elif self.gibb_sample[i] > U:
                                self.gibb_sample[i] = U

                        if self.alg['est_reward'] == 'BayesUCB-Gibbs-monotone':
                            if k >= self.num_burnin_sweeps:
                                self.posterior[int(k - self.num_burnin_sweeps), :] = self.gibb_sample

                    if self.alg['est_reward'] == 'BayesUCB-Gibbs-monotone':
                        if self.alg['conf_bound'] == '1/T':
                            q = 1.0 - 1.0 / max(2, info['curr_round'])
                        est_reward = np.quantile(self.posterior, q=q, axis=0)
                    elif self.alg['est_reward'] == 'TS-Gibbs-monotone':
                        est_reward = np.array(self.gibb_sample)

                self.model_para_sample = self.alg['model'].get_sample()
                print(self.model_para_sample)

                # action used this round
                best_cost, best_EU = self.optimize_incentive(
                    est_reward=est_reward,
                    model_para=self.model_para_sample,
                    x0_first=self.previous_c
                )

                self.previous_c = np.array(best_cost, copy=True)

                if self.is_model_known:
                    self.previous_p = np.array(self.player.agent_policy.prob_accept(best_cost))
                    self.best_incentive = np.array(best_cost, copy=True)
                else:
                    self.previous_p = np.array(
                        self.alg['model'].prob_accept(best_cost, **self.model_para_sample)
                    )

                    # MAP-based best incentive for simple regret
                    self.map_model_para = self.get_map_model_para()
                    self.best_incentive, self.best_incentive_EU = self.optimize_incentive(
                        est_reward=est_reward,
                        model_para=self.map_model_para,
                        x0_first=best_cost
                    )

            if info['curr_round'] % 1000 == 0:
                print("num reward=", self.num_reward)

            print("round=", info['curr_round'])
            print("est reward=", np.round(est_reward, 4))
            print("cost=", np.round(best_cost, 4))
            print("best_incentive=", np.round(self.best_incentive, 4))

            if info['curr_round'] == info['max_round']:
                print("final incentive=", np.round(best_cost, 4))
                print("final MAP best incentive=", np.round(self.best_incentive, 4))
                print("num reward=", self.num_reward)

        return best_cost

    def EU_value(self, cost, reward):
        if self.is_model_known:
            return self.EU_value_with_model_para(cost, reward, None)
        else:
            return self.EU_value_with_model_para(cost, reward, self.model_para_sample)

    def EU_value_with_model_para(self, cost, reward, model_para):
        if self.is_model_known:
            p = np.array(self.player.agent_policy.prob_accept(cost))
        else:
            p = np.array(self.alg['model'].prob_accept(cost, **model_para))

        EU = 0.0

        if np.sum(p <= 1E-4) >= self.player.num_agent:
            EU += 0.0
        elif np.sum(p >= 1 - 1E-12) >= self.player.num_agent:
            EU += reward[self.player.num_agent - 1] - np.dot(p, cost)
        else:
            pb = PoiBin(p)
            num_offered_agent = int(np.sum(p > 1E-6))
            num_guaranteed_agent = int(np.sum(p >= 1 - 1E-6))
            for arm in range(max(num_guaranteed_agent, 1), num_offered_agent + 1):
                EU += reward[arm - 1] * np.clip(pb.pmf(arm), 0, 1)
            EU += -np.dot(p, cost)

        lam = self.get_kl_lambda()
        if lam > 0:
            smooth_penalty = self.kl_smoothing_penalty(
                p_current=p,
                p_reference=self.previous_p
            )
            EU = EU - lam * smooth_penalty

        return -EU

    def get_kl_lambda(self):
        lam = float(self.kl_lambda)
        if self.kl_decay is None:
            return lam

        t = max(int(getattr(self, "curr_round", 1)), 1)

        if self.kl_decay == "1/t":
            return lam / t
        elif self.kl_decay == "1/sqrt_t":
            return lam / np.sqrt(t)
        else:
            return lam

    def bernoulli_kl(self, p, q):
        p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
        q = np.clip(np.asarray(q, dtype=float), 1e-12, 1 - 1e-12)
        return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

    def kl_smoothing_penalty(self, p_current, p_reference):
        p_current = np.clip(np.asarray(p_current, dtype=float), 1e-12, 1 - 1e-12)
        p_reference = np.clip(np.asarray(p_reference, dtype=float), 1e-12, 1 - 1e-12)

        if self.kl_mode == "forward":
            return float(np.sum(self.bernoulli_kl(p_current, p_reference)))
        elif self.kl_mode == "reverse":
            return float(np.sum(self.bernoulli_kl(p_reference, p_current)))
        elif self.kl_mode == "symmetric":
            return float(
                np.sum(self.bernoulli_kl(p_current, p_reference)) +
                np.sum(self.bernoulli_kl(p_reference, p_current))
            )
        else:
            raise ValueError("kl_mode must be 'forward', 'reverse', or 'symmetric'")

    def approx_D_optimal(self, curr_round):
        if self.reset:
            self.count = 0

        if curr_round == 0:
            return np.ones((self.player.num_agent,)) / self.player.num_agent
        else:
            if self.count % 2 == 0:
                if self.alg['model'].name == "logit":
                    if self.alg['model'].para_type == "loc-shape":
                        self.x_mid = self.alg['model'].para_loc
                        self.b = self.alg['model'].para_shape
                elif self.alg['model'].name == "bayes-logit":
                    if self.alg['model'].para_type == "loc-shape":
                        self.x_mid = self.alg['model'].u_mean
                        self.b = self.alg['model'].s_mean

                        for i in range(self.player.num_agent):
                            self.x_mid[i], self.b[i] = self.alg['model'].get_MAP_estimator(agent_id=i)

                x = self.x_mid + (1.543 * self.b)
            else:
                x = self.x_mid - (1.543 * self.b)
            self.count += 1
        return x