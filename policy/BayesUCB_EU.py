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
from joblib import Parallel, delayed

class BayesUCB_EU(): #EU with agent approx model
    def __init__(self,type_arm,obj_style='UCB-mean',num_burnin_sweeps=0,
                 num_sweeps=10,random_scan=True,eps=1e-12,init_sweep_appr='once',**alg):
        self.obj_style=obj_style
        self.type_arm=type_arm
        self.alg=alg
        self.num_cost_learning=self.alg['num_cost_learning']
        if "cost_alg" in self.alg :
            self.cost_alg=self.alg['cost_alg']
        else:
            self.cost_alg=None
            self.num_cost_learning=0

        if 'is_reward_known' in alg:
            self.is_reward_known=alg['is_reward_known']
        else:
            self.is_reward_known=False

        if 'is_model_known' in alg:
            self.is_model_known=alg['is_model_known']
        else:
            self.is_model_known=False

        self.num_optimiser=alg['num_optimiser']
        self.is_cost_learning_done=False
        self.need_model_training=True
        self.is_model_training_done=False
        self.reset=True

        self.num_sweeps=num_sweeps #Number of full Gibbs sweeps
        self.random_scan=random_scan #If True, update indices in a random permutation each sweep
        self.eps=eps #Numerical safety margin for CDF inversion and interval clamping.
        self.num_burnin_sweeps=num_burnin_sweeps
        self.init_sweep_appr=init_sweep_appr
        self.init_Gibb_sample=True
        self.sub_sample_size=self.alg.get("sub_sample_size", None)

    def update_data(self,player):
        self.player=player

    def run(self,**info):
        self.curr_round = info['curr_round']
        if info['curr_round']==1 and self.reset:
            self.is_cost_learning_done=False
            self.is_model_training_done=False
            self.need_model_training=True
            self.previous_c=np.ones((self.player.num_agent,))/self.player.num_agent
            self.sum_reward=np.zeros((self.player.num_agent,))
            self.num_reward=np.zeros((self.player.num_agent,))
            self.init_Gibb_sample=True
            self.posterior=np.zeros((self.num_sweeps,self.player.num_agent))
            self.first_init_Gibbs=True

            if self.num_cost_learning=='log2T': 
                self.num_cost_learning=math.ceil(np.log2(info['max_round']))
            elif self.num_cost_learning=='logT': 
                self.num_cost_learning=math.ceil(np.log(info['max_round']))
            elif self.num_cost_learning=='T1/2': 
                self.num_cost_learning=math.ceil(np.sqrt(info['max_round']))
            
            
            if self.cost_alg=="uniformly-space":
                self.cost_list=list(np.linspace(1E-12,1-(1E-12),int(self.num_cost_learning)))
            
            if self.alg['prior'] is not None:
                if self.alg['prior'][0]=='beta':
                    if self.alg['prior'][1][0]=='fixed':
                        self.alpha=np.ones((self.player.num_agent,))*self.alg['prior'][1][1]
                    elif self.alg['prior'][1][0]=='linear':
                        self.alpha=np.linspace(self.alg['prior'][1][1],self.alg['prior'][1][2],num=self.player.num_agent)

                    if self.alg['prior'][2][0]=='fixed':
                        self.beta=np.ones((self.player.num_agent,))*self.alg['prior'][2][1] 
                    elif self.alg['prior'][2][0]=='linear':
                        self.alpha=np.linspace(self.alg['prior'][2][1],self.alg['prior'][2][2],num=self.player.num_agent)
            else:
                self.alpha=np.ones((self.player.num_agent,))*1
                self.beta=np.ones((self.player.num_agent,))


            
        else:
            self.reset=False
            self.alg['model'].update_data(X=self.player.incentive_array[:(info['curr_round']-1),:],Y=self.player.agent_response_array[:(info['curr_round']-1),:])
            #----------Update agent model learning----------
            if info['curr_round']>1 and self.is_model_known==False and self.need_model_training==True:
                train_model=False
                if type(self.alg['model_training_appr'])==int:
                    if (info['curr_round']-1)%self.alg['model_training_appr']==0 or info['curr_round']<=self.alg['model_training_max_round_1step'] :
                        train_model=True
                else:
                    if self.alg['model_training_appr']=='once' and self.is_model_training_done==False : #and self.is_cost_learning_done==True:
                        train_model=True
                    elif self.alg['model_training_appr']=='T':
                        train_model=True
                    elif self.alg['model_training_appr']=="adaptive-log10":
                        refit_step=max(int(10**(math.floor(np.log10(info['curr_round'])))),1)
                        if info['curr_round']%min(refit_step,self.alg['model_training_max_round_step'])==0  or info['curr_round']<=self.alg['model_training_max_round_1step'] :
                            train_model=True
                        else:
                            train_model=False

                if train_model:
                     self.alg['model'].fit()
                
                if info['curr_round']==self.num_cost_learning:
                    # print("logit model_para=",self.alg['model'].para_loc,self.alg['model'].para_shape)
                    self.is_model_training_done=True

            #-----------Update Reward Data---------
            n=np.sum(info['previous_agent_response'])-1
            if n>=0:
                self.sum_reward[n]+=info['previous_reward']
                self.num_reward[n]+=1

                if info['previous_reward']>0:
                    self.alpha[n]+=1
                else:
                    self.beta[n]+=1


        if info['curr_round']<=self.num_cost_learning:
            if self.cost_alg=="uniformly-space":
                best_cost=np.ones((self.player.num_agent,))*self.cost_list[int(info['curr_round']-1)]
            elif self.cost_alg=="approx-D-optimal":
                best_cost=np.clip(self.approx_D_optimal(info['curr_round']),0,1)
                self.need_model_training=False
                print("D-optimal next point=",best_cost)

            if info['curr_round']==self.num_cost_learning:
                self.is_cost_learning_done=True
                self.need_model_training=True  

        else: 
            self.need_model_training=True   
            self.is_cost_learning_done=True      

            #====================Contracting Part============================
            if self.type_arm=='participation-based':

                #---------------Reward estimator ----------------- 
                if self.is_reward_known:
                    est_reward=np.array(self.player.reward_generator.mean)
                else:
                    if self.init_sweep_appr=="T":
                        self.init_Gibb_sample=True
                    elif self.init_sweep_appr==1:
                        if self.first_init_Gibbs:
                            self.init_Gibb_sample=True
                        else:
                            self.init_Gibb_sample=False
                            self.gibb_sample=self.posterior[-1,:]

                    #------------init Gibbs sample by Monotone regression-----------------
                    if self.init_Gibb_sample:
                        n=self.player.num_agent
                        f = cp.Variable(n)
                        # constraints
                        cons = []
                        cons += [ f[0]>=0 ]
                        # isotonic: f[i+1] >= f[i]
                        cons += [f[i+1] - f[i] >= 0 for i in range(n-1)]
                        # maximum prob <=1
                        cons += [f[n-1] <= 1]

                        # objective: least squares
                        weights = np.zeros((n,))
                        # weights[0] = 1.0

                        TS_sample = np.zeros((n,))
                        for n in range(self.player.num_agent):
                            # Draw a sample from the Beta(alpha_i, beta_i) distribution
                            TS_sample[n] = np.random.beta(self.alpha[n], self.beta[n])
                            # posterior variance of Beta(a,b)
                            var = (self.alpha[n] * self.beta[n]) / (((self.alpha[n] + self.beta[n]) ** 2) * (self.alpha[n] + self.beta[n] + 1))

                            # inverse-variance weight
                            weights[n] = 1.0 / max(var, 1e-12)

                        # normalize weights for numerical stability
                        weights = weights / np.max(weights)
                        obj = cp.Minimize(cp.sum(cp.multiply(weights, cp.square(TS_sample - f))))

                        prob = cp.Problem(obj, cons)
                        prob.solve(solver=cp.OSQP)

                        self.gibb_sample=np.array(f.value)
                        self.init_Gibb_sample=False


                    for k in range(int(self.num_burnin_sweeps+self.num_sweeps)):
                        if self.random_scan:
                            order = np.random.permutation(self.player.num_agent)
                        else:
                            order = range(self.player.num_agent)
                        
                        for i in order:
                            L = 0.0 if i == 0 else self.gibb_sample[i - 1]
                            U = 1.0 if i == self.player.num_agent - 1 else self.gibb_sample[i + 1]

                            # Clamp interval into [0,1] and ensure nonempty numerically
                            L = float(np.clip(L, 0.0, 1.0))
                            U = float(np.clip(U, 0.0, 1.0))
                            if U < L:
                                # This should not happen if mu is monotone, but guard anyway.
                                L, U = U, L

                            # If interval is essentially a point, just set to midpoint
                            if U - L <=self.eps:
                                self.gibb_sample[i] = 0.5 * (L + U)
                                continue

                            a_i, b_i = float(self.alpha[i]), float(self.beta[i])

                            # Truncated Beta via inverse CDF sampling:
                            # u ~ Uniform(F(L), F(U)), mu_i = F^{-1}(u)
                            FL = beta_dist.cdf(L, a_i, b_i)
                            FU = beta_dist.cdf(U, a_i, b_i)

                            # Numerical safety: keep within [0,1] and avoid FL==FU issues
                            FL = float(np.clip(FL, 0.0, 1.0))
                            FU = float(np.clip(FU, 0.0, 1.0))

                            if FU - FL <=self.eps:
                                self.gibb_sample[i] = 0.5 * (L + U)
                                continue

                            u = np.random.uniform(FL +self.eps, FU -self.eps) if (FU - FL) > 2 *self.eps else np.random.uniform(FL, FU)
                            self.gibb_sample[i] = float(beta_dist.ppf(u, a_i, b_i))

                            # Final clamp (rarely needed) and enforce local monotonicity
                            if self.gibb_sample[i] < L:
                                self.gibb_sample[i] = L
                            elif self.gibb_sample[i] > U:
                                self.gibb_sample[i] = U

                        if  self.alg['est_reward']=='BayesUCB-Gibbs-monotone':
                            if k>= self.num_burnin_sweeps:
                                self.posterior[int(k-self.num_burnin_sweeps),:]=self.gibb_sample    

                    if  self.alg['est_reward']=='BayesUCB-Gibbs-monotone':
                        if self.alg['conf_bound']=='1/T':
                            q = 1.0 - 1.0 / max(2, info['curr_round'])
                        est_reward=np.quantile(self.posterior,q=q, axis=0)
                    elif self.alg['est_reward']=='TS-Gibbs-monotone':
                        est_reward=np.array(self.gibb_sample) 

                eps = 0 #float(1E-1)
                bnds = [(float(0 - eps), float(1 + eps)) for _ in range(self.player.num_agent)]
                best_EU=-math.inf
                best_cost=np.ones((self.player.num_agent,))

                if self.alg['model_conf_bound']=='1/T':
                    self.q = 1.0 - 1.0 / max(2, info['curr_round'])

                
                # ---------------- NEW PARALLELIZED OPTIMIZER BLOCK ----------------
                def run_single_opt(i):
                    if i == 0:
                        x0 = np.clip(self.previous_c, 1e-6, 1 - (1e-6))
                    else:
                        x0 = np.clip(np.array(self.alg['model'].u_mean)+(2*(np.random.rand(self.player.num_agent,)-0.5)*np.array(self.alg['model'].s_mean)),1e-7,0.99)

                    # Note: Added a comma in args=(est_reward,) to ensure it passes as a tuple!
                    if self.obj_style == 'UCB-mean':
                        opt = sc.optimize.minimize(self.EU_value, x0=x0, bounds=bnds, args=(est_reward,), tol=1E-12)
                    elif self.obj_style == 'UCB-UCB':
                        opt = sc.optimize.minimize(self.opt_EU_value, x0=x0, bounds=bnds, args=(est_reward,), tol=1E-12)
                    elif self.obj_style == 'LCB-LCB':
                        opt = sc.optimize.minimize(self.pes_EU_value, x0=x0, bounds=bnds, args=(est_reward,), tol=1E-12)
                    
                    return opt

                # Run all restarts simultaneously
                # We use backend="threading" here because we are just evaluating math functions,
                # not spawning new PyMC chains. Threading shares memory perfectly!
                results = Parallel(n_jobs=-1, backend="threading")(
                    delayed(run_single_opt)(i) for i in range(self.num_optimiser)
                )

                best_EU = -math.inf
                best_cost = np.ones((self.player.num_agent,))

                # Evaluate the parallel results
                for opt in results:
                    if opt is not None and (opt.success or opt.x is not None):
                        EU = -opt.fun
                        if EU > best_EU:
                            best_EU = float(EU)
                            best_cost = np.array(opt.x)

                self.previous_c = np.array(best_cost)
                # ------------------------------------------------------------------


            # print("round=",self.curr_round)
            # print("est reward=",np.round(est_reward,4))
            # print("cost=",np.round(best_cost,4))
            # print("prob ucb=",np.round(self.alg['model'].prob_accept_ucb(best_cost,self.q,self.sub_sample_size, self.curr_round),4))
            # print("prob mean=",np.round(self.alg['model'].prob_accept(best_cost,loc=self.alg['model'].u_mean,shape=self.alg['model'].s_mean),4))
            # print("prob lcb=",np.round(self.alg['model'].prob_accept_ucb(best_cost,1-self.q,self.sub_sample_size, self.curr_round),4))
            # print("num reward=",self.num_reward)

            # if info['curr_round']%1000==0: 
            
            if info['curr_round']==info['max_round']:
                print("final incentive=",np.round(best_cost,4))
                print("num reward=",self.num_reward)

        return best_cost   

    def opt_EU_value(self, cost, reward):
        cost = np.asarray(cost, dtype=float)

        if self.is_model_known:
            p = np.array(self.player.agent_policy.prob_accept(cost))
        else: 
            # Parametric UCB probability instead of plain MLE probability
            p= np.array(self.alg['model'].prob_accept_ucb(cost,self.q,self.sub_sample_size, self.curr_round))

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

        return -EU
    
    def pes_EU_value(self, cost, reward):
        cost = np.asarray(cost, dtype=float)

        if self.is_model_known:
            p = np.array(self.player.agent_policy.prob_accept(cost))
        else: 
            # Parametric UCB probability instead of plain MLE probability
            p= np.array(self.alg['model'].prob_accept_ucb(cost,1-self.q,self.sub_sample_size, self.curr_round))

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

        return -EU

    def EU_value(self, cost, reward):
        cost = np.asarray(cost, dtype=float)

        if self.is_model_known:
            p_reward = np.array(self.player.agent_policy.prob_accept(cost))
            p_pay = p_reward.copy()
        else:
            p_reward = np.array(self.alg['model'].prob_accept_ucb(cost,self.q,self.sub_sample_size, self.curr_round))
            p_pay = np.array(self.alg['model'].prob_accept(cost,loc=self.alg['model'].u_mean,shape=self.alg['model'].s_mean))

        EU = 0.0

        if np.sum(p_reward <= 1E-4) >= self.player.num_agent:
            EU += 0.0
        elif np.sum(p_reward >= 1 - 1E-12) >= self.player.num_agent:
            EU += reward[self.player.num_agent - 1] - np.dot(p_pay, cost)
        else:
            pb = PoiBin(p_reward)
            num_offered_agent = int(np.sum(p_reward > 1E-6))
            num_guaranteed_agent = int(np.sum(p_reward >= 1 - 1E-6))
            for arm in range(max(num_guaranteed_agent, 1), num_offered_agent + 1):
                EU += reward[arm - 1] * np.clip(pb.pmf(arm), 0, 1)
            EU += -np.dot(p_pay, cost)

        return -EU

    def approx_D_optimal(self,curr_round):
        if self.reset:
            self.count=0

        if curr_round==0:
            return np.ones((self.player.num_agent,))
        else:
            if self.count%2==0:
                if self.alg['model'].name=="logit" :
                    if self.alg['model'].para_type=="loc-shape":
                        self.x_mid=self.alg['model'].para_loc
                        self.b=self.alg['model'].para_shape
                elif self.alg['model'].name=="bayes-logit":
                    if self.alg['model'].para_type=="loc-shape":
                        self.x_mid=self.alg['model'].u_mean
                        self.b=self.alg['model'].s_mean

                        for i in range(self.player.num_agent):
                            self.x_mid[i],self.b[i]=self.alg['model'].get_MAP_estimator(agent_id=i)

                x=self.x_mid+(1.543*self.b)
            else:
                x=self.x_mid-(1.543*self.b)
            self.count+=1
        return x