import numpy as np
import scipy as sc
import math
from scipy.special import expit
from scipy.stats import chi2


class Laplace_Logit:
    def __init__(self, num_agent, **model):
        self.num_agent = num_agent
        self.para_loc = np.ones((self.num_agent,)) / num_agent
        self.para_shape = np.ones((self.num_agent,)) * 0.01

        self.reset = True
        self.name = "logit"
        self.para_type = "loc-shape"
        self.model = model

        # ---- NEW: UCB parameters ----
        self.c_mode = self.model.get("c_mode", "chisq")   # "chisq" or "fixed"
        self.c_value = self.model.get("c_value", 0.95)    # confidence level or constant
        self.ridge = self.model.get("ridge", 1e-6)

        # covariance (per agent, 2x2)
        self.cov = np.array([np.eye(2) for _ in range(self.num_agent)])

    # -------------------------------
    # FIT (same optimization + add covariance)
    # -------------------------------
    def fit(self, X, Y):
        if self.reset:
            self.para_loc = np.ones((self.num_agent,)) / self.num_agent
            self.para_shape = np.ones((self.num_agent,)) * 0.01
            self.reset = False

        for agent in range(self.num_agent):
            best_loss = math.inf

            for i in range(4):
                if i == 0:
                    x0 = np.array([self.para_loc[agent], self.para_shape[agent]])
                else:
                    x0 = np.random.random(2,) / 10

                eps = 1e-12
                x0 = np.clip(x0, eps, 1 - eps)
                bnds = [(eps, 1 - eps), (eps, 1.0)]

                opt = sc.optimize.minimize(
                    self.CE_loss,
                    x0=x0,
                    bounds=bnds,
                    args=(np.array(X[:, agent], dtype=float),
                          np.array(Y[:, agent], dtype=float))
                )

                if opt.x is not None and opt.fun < best_loss:
                    best_loss = opt.fun
                    self.para_loc[agent] = opt.x[0]
                    self.para_shape[agent] = opt.x[1]

            # ---- NEW: compute Laplace covariance ----
            self.cov[agent] = self.compute_covariance(
                self.para_loc[agent],
                self.para_shape[agent],
                np.array(X[:, agent], dtype=float),
                np.array(Y[:, agent], dtype=float)
            )

        self.para_loc = np.clip(self.para_loc, 1e-8, 1 - 1e-8)
        self.para_shape = np.clip(self.para_shape, 1e-8, 1)


    def CE_loss(self, para, X, y):
        y_pred = expit((X - para[0]) / para[1])
        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1 - eps)
        loss = np.sum(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))

        if self.model['est_appr'] == 'MLE':
            penalty = 0
        elif self.model['est_appr'] == 'MAP':
            if self.model['shape_prior'][0] == "gamma":
                penalty = (
                    self.model['shape_prior'][2] * para[1]
                    - (self.model['shape_prior'][1] - 1.0) * np.log(para[1])
                )

        return -loss + penalty


    def compute_covariance(self, u, s, X, y):
        """
        Laplace covariance for (u, s)
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        eps = 1e-8

        z = (X - u) / s
        p = expit(z)
        w = p * (1 - p)

        # derivatives
        du = -1.0 / s
        ds = -(X - u) / (s**2)

        J = np.vstack([du * np.ones_like(X), ds]).T  # Jacobian

        H = J.T @ (J * w[:, None]) + self.ridge * np.eye(2)

        return np.linalg.inv(H + eps * np.eye(2))

    def prob_accept(self, incentive):
        # 100x faster: Completely vectorized, no loops!
        z = (incentive - self.para_loc) / self.para_shape
        p = expit(z)
        return p

    def prob_accept_ucb(self, incentive, curr_round=None, delta=None):
        c_t = self.get_c_t(curr_round, delta)
        
        # 1. Vectorize the arrays
        u = self.para_loc
        s = self.para_shape
        x = incentive
        
        mean_logit = (x - u) / s
        
        # 2. Vectorize the Gradients. Shape becomes (num_agent, 2)
        grad_u = -1.0 / s
        grad_s = -(x - u) / (s**2)
        grads = np.stack([grad_u, grad_s], axis=1)
        
        # 3. Einstein Summation: Multiply the (N,2) gradients with the (N,2,2) covariance matrices instantly!
        var = np.einsum('ni,nij,nj->n', grads, self.cov, grads)
        
        # 4. Safe standard deviation
        std = np.sqrt(np.maximum(var, 1e-12))
        
        # Optional: If you want to print stats for ALL agents, you can do it like this:
        # print(f"x: {x}\nu: {u}\ns: {s}\nmean_logit: {mean_logit}\nstd: {std}\nbonus: {c_t * std}")
        
        # 5. Calculate and clip probabilities
        p = expit(mean_logit + c_t * std)
        return np.clip(p, 1e-12, 1 - 1e-12)


    def get_c_t(self, curr_round=None, delta=None):
        if self.c_mode == "fixed":
            return float(self.c_value)

        # chi-square based
        if delta is not None:
            conf = 1.0 - delta
        else:
            conf = self.c_value

        conf = np.clip(conf, 1e-6, 1 - 1e-6)
        gamma = chi2.ppf(conf, df=2)

        return float(np.sqrt(gamma))