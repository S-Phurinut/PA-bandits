import os
import uuid

# 1. Safe WandB HPC settings
os.environ["WANDB__SERVICE"] = "wandb-core"
os.environ["WANDB_START_METHOD"] = "thread"

# 2. Generate a unique string for this specific job's PyTensor cache
unique_id = uuid.uuid4().hex

# 3. Set PyTensor flags safely
os.environ["PYTENSOR_FLAGS"] = (
    f"base_compiledir=/tmp/pytensor_{unique_id},"
    "verbosity=low"
    # Note: I removed linker=py and optimizer=fast_compile 
    # to let PyTensor use its default, highly-optimized C compiler.
)
import time
import wandb
import hydra
from omegaconf import OmegaConf
import pandas as pd
import sys
import numpy as np
# import warnings
# warnings.filterwarnings('ignore')  # Suppress all warnings
# warnings.warn("This warning will be hidden")

@hydra.main(version_base=None,config_path="config", config_name="main")
def main(config):

    #Instantitate wandb and log info of configurations 
    log_config=pd.json_normalize(OmegaConf.to_object(config),sep='/')
    log_config=log_config.to_dict(orient='records')[0]
    wandb.init(project ="PA_bandits",config=log_config, mode=config.wandb_mode, entity="s_phurinut", settings=wandb.Settings(init_timeout=120))
    
    M=config.num_sim
    T=config.max_round
    N=config.setting.num_agent

    regret_array=np.zeros((M,T))
    simple_regret_array=np.zeros((M,T))
    num_agent_response_array=np.zeros((M,T))
    num_agent_response_regret_array=np.zeros((M,T))

    offered_incentive_array=np.zeros((M,T,N))
    l1_dist_incentive_array=np.zeros((M,T))
    l2_dist_incentive_array=np.zeros((M,T))
    linf_dist_incentive_array=np.zeros((M,T))

    total_incentive_array=np.zeros((M,T))
    l1_dist_total_incentive_array=np.zeros((M,T))
    reset=True
    num_optimal_array=np.ones((N+1))
    try:
        #Set environment of the simulations from YAML files
        for sim in range(0,M):
            seed=sim+config.setting['init_seed_id']
            np.random.seed(seed=seed)
            print("sim=",sim,' game_seed=',seed)

            Policy=hydra.utils.instantiate(config.policy)
            Reward_generator=hydra.utils.instantiate(config.reward_generator,num_agent=N)
            Setting=hydra.utils.instantiate(config.setting,
                                    principal_policy=Policy,
                                    Reward_generator=Reward_generator)

            resampling=True
            while resampling:
                if config.reward_generator['type']=='random':
                    if "uniform" in list(config.reward_generator['mean_prob_constraint']):
                        if "increasing" in list(config.reward_generator['mean_prob_constraint']):
                            if "concave" in list(config.reward_generator['mean_prob_constraint']):
                                g = np.random.dirichlet([1]*(N+1))[:-1]
                                slopes = np.sort(g)[::-1]
                                sampled_reward = np.cumsum(slopes)
                            else:
                                sampled_reward=np.random.rand(N,)
                                sampled_reward=np.sort(sampled_reward)
                        else:
                            sampled_reward=np.random.rand(N,)
                    elif "dirichlet-gap" in list(config.reward_generator['mean_prob_constraint']):
                        g = np.random.dirichlet([config.reward_generator.alpha]*(N+1))     # gaps sum to 1
                        b = config.reward_generator.get('endpoint_bound',1)        
                        sampled_reward=np.cumsum(g[:-1]*b)  # f in [0,1], monotone
                    elif "dirichlet-gap-endpoint" in list(config.reward_generator['mean_prob_constraint']):
                        g = np.random.dirichlet([config.reward_generator.alpha]*(N))     # gaps sum to 1       
                        if config.reward_generator['endpoint_dist'][0]=='Uniform':
                            E=np.random.uniform(low=config.reward_generator['endpoint_dist'][1],high=config.reward_generator['endpoint_dist'][2])
                        if config.reward_generator['endpoint_dist'][0]=='fixed':
                            E=config.reward_generator['endpoint_dist'][1]
                        sampled_reward=np.cumsum(g*E)  # f in [0,1], monotone

                    elif "dirichlet-concave" in list(config.reward_generator['mean_prob_constraint']):
                        g = np.random.dirichlet([config.reward_generator.alpha]*(N+1))[:-1]
                        slopes = np.sort(g)[::-1]
                        b = config.reward_generator.get('endpoint_bound',1)        
                        sampled_reward = np.cumsum(slopes*b)
                    elif "dirichlet-concave-endpoint" in list(config.reward_generator['mean_prob_constraint']):
                        g = np.random.dirichlet([config.reward_generator.alpha]*(N))
                        if config.reward_generator['endpoint_dist'][0]=='Uniform':
                            E=np.random.uniform(low=config.reward_generator['endpoint_dist'][1],high=config.reward_generator['endpoint_dist'][2])
                        if config.reward_generator['endpoint_dist'][0]=='fixed':
                            E=config.reward_generator['endpoint_dist'][1]
                        slopes = np.sort(g)[::-1]*E
                        sampled_reward = np.cumsum(slopes)

                    elif "uniform-first-increasing" in list(config.reward_generator['mean_prob_constraint']):
                        first = np.random.uniform(0.0, 1.0)
                        later = np.sort(np.random.uniform(first, 1.0, size=N-1))
                        sampled_reward = np.concatenate(([first], later))
                    elif "uniform-first-concave" in list(config.reward_generator['mean_prob_constraint']):
                        sampled_reward = np.empty(N)
                        sampled_reward[0] = np.random.uniform(0.0, 1.0)
                        previous_slope = sampled_reward[0]  # f_0 = 0
                        for k in range(1, N):
                            max_slope = max(0.0, min(previous_slope, 1.0 - sampled_reward[k-1]))
                            slope = np.random.uniform(0.0, max_slope)
                            sampled_reward[k] = sampled_reward[k-1] + slope
                            previous_slope = slope
                    elif "uniform-endpoint-increasing" in list(config.reward_generator['mean_prob_constraint']):
                        endpoint = np.random.uniform(0.0, 1.0)
                        earlier = np.sort(np.random.uniform(0.0, endpoint, size=N-1))
                        sampled_reward = np.concatenate((earlier, [endpoint]))
                    elif "uniform-endpoint-concave" in list(config.reward_generator['mean_prob_constraint']):
                        endpoint = np.random.uniform(0.0, 1.0)
                        slopes = np.sort(np.random.dirichlet(np.ones(N)))[::-1] * endpoint
                        sampled_reward = np.cumsum(slopes)
                        sampled_reward[-1] = endpoint 

                    sampled_reward=np.clip(sampled_reward,0,1)
                    Reward_generator.set_mean(mean=list(sampled_reward))

                if type(config.setting['agent_cost'])==str:
                    if config.setting['agent_cost']=='random':
                        if config.setting['agent_cost_dist'][0]=='Uniform':
                            low=np.ones(N,)*config.setting['agent_cost_dist'][1]
                            high=np.ones(N,)*config.setting['agent_cost_dist'][2]
                            cost=np.random.uniform(low=low,high=high)
                        elif config.setting['agent_cost_dist'][0]=='Dirichlet':
                            alpha=[config.setting['agent_cost_dist'][1]]*N
                            H = np.random.rand()
                            cost = H*np.random.dirichlet(alpha)
                        elif config.setting['agent_cost_dist'][0]=='Beta':
                            a = np.ones(N,)*config.setting['agent_cost_dist'][1]
                            b = np.ones(N,)*config.setting['agent_cost_dist'][2]
                            cost = np.random.beta(a,b)
                        elif config.setting['agent_cost_dist'][0]=='linear':
                            end_point= np.random.rand()*config.setting['agent_cost_dist'][1]
                            cost = np.ones(N,)*end_point/N
                    Setting.cost=cost

                if config.setting['type'] is not None:
                    if  config.setting['type']=="beneficial-game":
                        _, optimal_utility,_,_ = Setting.optimal_solution()
                        if optimal_utility>0: resampling=False
                    elif config.setting['type']=="non-beneficial-game":
                        _, optimal_utility,_,_ = Setting.optimal_solution()
                        if optimal_utility<=0: resampling=False
                    elif config.setting['type']=="fixed-best-arm":
                        _, _ , optimal_number,_ = Setting.optimal_solution()
                        if optimal_number==config.setting.best_arm: resampling=False
                    elif config.setting['type']=="uniform-best-arm":
                        if reset:
                            # best_arm=np.random.randint(0,N+1,size=M)
                            # num_optimal=np.bincount(np.random.randint(0,N+1,size=M))
                            num_optimal=np.ceil(np.ones((N+1))*M/(N+1))
                            print("best-arm dist=",num_optimal)
                            reset=False
                        _, _ , optimal_number,_= Setting.optimal_solution()
                        num_optimal[int(optimal_number)]+=-1
                        if num_optimal[int(optimal_number)]>=0: resampling=False
                else:
                    resampling=False
                    
            if config.reward_generator['type']=='random': print("Random Reward func=",sampled_reward)
            
            # if config.setting['type']=='pre-defined':
            
            optimal_incentive, optimal_utility,optimal_number,true_net_reward = Setting.optimal_solution()
            print("true_net_reward=",true_net_reward)
            print("optimal_num_agent=",optimal_number," with incentive=",optimal_incentive)
            reward_array, agent_response_array, incentive_array,pred_best_reward_array = Setting.run_fixed_budget(max_round=T)
            
            if config.reward_generator['type']=='random': print("Random Reward func=",sampled_reward)
            print("true_net_reward=",true_net_reward)
            print("optimal_num_agent=",optimal_number," with incentive=",optimal_incentive)

            num_optimal_array[int(optimal_number)]+=1

            #--------Store data for each run--------
            wandb.log({"seed":seed,"optimal_utility": optimal_utility})
            
            offered_incentive_array[sim,:,:]=incentive_array
            incentive_regret=optimal_incentive-incentive_array
            l1_dist_incentive_array[sim,:]=np.linalg.norm(incentive_regret,ord=1,axis=1)
            l2_dist_incentive_array[sim,:]=np.linalg.norm(incentive_regret,ord=2,axis=1)
            linf_dist_incentive_array[sim,:]=np.linalg.norm(incentive_regret,ord=np.inf,axis=1)

            total_incentive_array[sim,:]=np.sum(incentive_array,axis=1).reshape(-1,)
            l1_dist_total_incentive_array[sim,:]=np.abs(total_incentive_array[sim,:]-np.sum(optimal_incentive))
            num_agent_response_array[sim,:]=np.sum(agent_response_array,axis=1).reshape(-1,)
            num_agent_response_regret_array[sim,:]=np.sum(optimal_incentive>0)-num_agent_response_array[sim,:]
            regret_array[sim,:]=optimal_utility-reward_array
            simple_regret_array[sim,:]=optimal_utility-pred_best_reward_array

        # #-------log mean and variance of data-------
        # mean_offered_incentive_array=np.mean(offered_incentive_array,axis=0)
        # sum_offered_incentive_array=np.sum(offered_incentive_array,axis=0)
        # sqsum_offered_incentive_array=np.sum(offered_incentive_array**2,axis=0)
        # mean_l1_dist_incentive_array=np.mean(l1_dist_incentive_array,axis=0)
        # sum_l1_dist_incentive_array=np.sum(l1_dist_incentive_array,axis=0)
        # sqsum_l1_dist_incentive_array=np.sum(l1_dist_incentive_array**2,axis=0)
        # mean_l2_dist_incentive_array=np.mean(l2_dist_incentive_array,axis=0)
        # sum_l2_dist_incentive_array=np.sum(l2_dist_incentive_array,axis=0)
        # sqsum_l2_dist_incentive_array=np.sum(l2_dist_incentive_array**2,axis=0)
        # mean_linf_dist_incentive_array=np.mean(linf_dist_incentive_array,axis=0)
        # sum_linf_dist_incentive_array=np.sum(linf_dist_incentive_array,axis=0)
        # sqsum_linf_dist_incentive_array=np.sum(linf_dist_incentive_array**2,axis=0)

        # mean_total_incentive_array=np.mean(total_incentive_array,axis=0)
        # sum_total_total_incentive_array=np.sum(total_incentive_array,axis=0)
        # sqsum_total_incentive_array=np.sum(total_incentive_array**2,axis=0)
        # mean_l1_dist_total_incentive_array=np.mean(l1_dist_total_incentive_array,axis=0)
        # sum_l1_dist_total_incentive_array=np.sum(l1_dist_total_incentive_array,axis=0)
        # sqsum_l1_dist_total_incentive_array=np.sum(l1_dist_total_incentive_array**2,axis=0)

        
        mean_regret_array=np.mean(regret_array,axis=0)
        sum_regret_array=np.sum(regret_array,axis=0)
        sqsum_regret_array=np.sum(regret_array**2,axis=0)
        cum_regret_array=np.cumsum(regret_array,axis=1)
        mean_cum_regret_array=np.mean(cum_regret_array,axis=0)
        sum_cum_regret_array=np.sum(cum_regret_array,axis=0)
        sqsum_cum_regret_array=np.sum(cum_regret_array**2,axis=0)

        mean_simple_regret_array=np.mean(simple_regret_array,axis=0)
        sum_simple_regret_array=np.sum(simple_regret_array,axis=0)
        sqsum_simple_regret_array=np.sum(simple_regret_array**2,axis=0)

        mean_num_agent_response_array=np.mean(num_agent_response_array,axis=0)
        mean_num_agent_response_regret_array=np.mean(num_agent_response_regret_array,axis=0)
        sum_num_agent_response_regret_array=np.sum(num_agent_response_regret_array,axis=0)
        sqsum_num_agent_response_regret_array=np.sum(num_agent_response_regret_array**2,axis=0)

        num_agent_response_l1_regret_array=np.abs(num_agent_response_regret_array)
        mean_num_agent_response_l1_regret_array=np.mean(num_agent_response_l1_regret_array,axis=0)
        sum_num_agent_response_l1_regret_array=np.sum(num_agent_response_l1_regret_array,axis=0)
        sqsum_num_agent_response_l1_regret_array=np.sum(num_agent_response_l1_regret_array**2,axis=0)
        print("num_optimal_arm_array=",num_optimal_array," for ",M," sims")
        if T>1000:
            log=10
        else:
            log=1
        for t in range(T):
            if t % log != 0 and t<T-1:
                continue

            wandb.log({"round":t,"mean_num_agent_response":mean_num_agent_response_array[t],
                    "mean_num_agent_response_regret":mean_num_agent_response_regret_array[t],"sum_num_agent_response_regret":sum_num_agent_response_regret_array[t],"sqsum_num_agent_response_regret":sqsum_num_agent_response_regret_array[t],
                    "mean_num_agent_response_l1_regret":mean_num_agent_response_l1_regret_array[t],"sum_num_agent_response_l1_regret":sum_num_agent_response_l1_regret_array[t],"sqsum_num_agent_response_l1_regret":sqsum_num_agent_response_l1_regret_array[t],
                        # "mean_offered_incentive":mean_offered_incentive_array[t],"sum_offered_incentive":sum_offered_incentive_array[t],"sqsum_offered_incentive":sqsum_offered_incentive_array[t],
                        # "mean_l1_dist_incentive":mean_l1_dist_incentive_array[t],"sum_l1_dist_incentive":sum_l1_dist_incentive_array[t],"sqsum_l1_dist_incentive":sqsum_l1_dist_incentive_array[t],
                        # "mean_l2_dist_incentive":mean_l2_dist_incentive_array[t],"sum_l2_dist_incentive":sum_l2_dist_incentive_array[t],"sqsum_l2_dist_incentive":sqsum_l2_dist_incentive_array[t],
                        # "mean_linf_dist_incentive":mean_linf_dist_incentive_array[t],"sum_linf_dist_incentive":sum_linf_dist_incentive_array[t],"sqsum_linf_dist_incentive":sqsum_linf_dist_incentive_array[t],
                        # "mean_total_incentive":mean_total_incentive_array[t],"sum_total_incentive":sum_total_total_incentive_array[t],"sqsum_total_incentive":sqsum_total_incentive_array[t],
                        # "mean_l1_dist_total_incentive":mean_l1_dist_total_incentive_array[t],"sum_l1_dist_total_incentive":sum_l1_dist_total_incentive_array[t],"sqsum_l1_dist_total_incentive":sqsum_l1_dist_total_incentive_array[t],
                        "mean_regret":mean_regret_array[t],"sum_regret":sum_regret_array[t],"sqsum_regret":sqsum_regret_array[t],
                        "mean_cum_regret":mean_cum_regret_array[t],"sum_cum_regret":sum_cum_regret_array[t],"sqsum_cum_regret":sqsum_cum_regret_array[t],
                        "mean_simple_regret":mean_simple_regret_array[t],"sum_simple_regret":sum_simple_regret_array[t],"sqsum_simple_regret":sqsum_simple_regret_array[t],
            })
    finally:
        wandb.finish()

if __name__ == "__main__":
    tic = time.perf_counter()
    main()
    toc = time.perf_counter()
    print(f" in {toc - tic:0.4f} seconds")
    sys.exit()

