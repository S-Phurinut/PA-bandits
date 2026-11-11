import numpy as np
import scipy as sc
import math
from scipy.special import expit
from joblib import Parallel, delayed  # <-- Added joblib import

class Logit():
    def __init__(self,num_agent,**model):
        self.num_agent=num_agent
        self.para_loc=np.ones((self.num_agent,))/num_agent
        self.para_shape=np.ones((self.num_agent,))*0.01
        self.reset=True
        self.name="logit"
        self.para_type="loc-shape"
        self.model=model
        
    def fit(self, X, Y):
        if self.reset:
            self.para_loc = np.ones((self.num_agent,)) / self.num_agent
            self.para_shape = np.ones((self.num_agent,)) * 0.01
            self.reset = False

        # --- NEW: Nested function to handle a single agent's optimization ---
        def fit_single_agent(agent):
            best_loss = math.inf
            best_u = self.para_loc[agent]
            best_s = self.para_shape[agent]
            
            # Extract data for this specific agent
            X_agent = np.array(X[:, agent], dtype=float)
            Y_agent = np.array(Y[:, agent], dtype=float)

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
                    args=(X_agent, Y_agent)
                )

                if opt.x is not None and opt.fun < best_loss:
                    best_loss = opt.fun
                    best_u = opt.x[0]
                    best_s = opt.x[1]
            
            # Return the best results for this agent
            return agent, best_u, best_s

        # --- NEW: Run all agents simultaneously across your CPU cores ---
        # backend="threading" prevents memory crashes when passing 'self'
        results = Parallel(n_jobs=-1, backend="threading")(
            delayed(fit_single_agent)(agent) for agent in range(self.num_agent)
        )

        # Unpack the parallel results back into the class variables
        for agent, best_u, best_s in results:
            self.para_loc[agent] = best_u
            self.para_shape[agent] = best_s
            
        # Final safety clipping
        self.para_loc = np.clip(self.para_loc, 1e-8, 1 - 1e-8)
        self.para_shape = np.clip(self.para_shape, 1e-8, 1)

    def CE_loss(self, para, X, y):
        # Parameters
        u = para[0]
        s = para[1]

        # Prevent invalid scale
        if s <= 0:
            return np.inf

        # Binary cross-entropy log-likelihood
        y_pred = expit((X - u) / s)

        eps = 1e-12
        y_pred = np.clip(y_pred, eps, 1 - eps)

        loss = np.sum(
            y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred)
        )

        if self.model['est_appr'] == 'MLE':
            penalty = 0

        elif self.model['est_appr'] == 'MAP':

            if self.model['shape_prior'][0].lower() == "gamma":
                alpha = self.model['shape_prior'][1]
                rate = self.model['shape_prior'][2]

                penalty = rate * s - (alpha - 1.0) * np.log(s)

            elif self.model['shape_prior'][0].lower() == "lognormal":
                median = self.model['shape_prior'][1]  # e.g. 0.01
                sigma = self.model['shape_prior'][2]   # e.g. 1.25

                mu = np.log(median)

                penalty = (
                    np.log(s)
                    + ((np.log(s) - mu) ** 2) / (2 * sigma ** 2)
                )

            else:
                penalty = 0

        return -loss + penalty

    # --- NEW: Fully vectorized to eliminate the slow for-loop ---
    def prob_accept(self, incentive): 
        z = (incentive - self.para_loc) / self.para_shape
        p = expit(z)
        return p