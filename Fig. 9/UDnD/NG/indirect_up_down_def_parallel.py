import numpy as np
import random
import time
import networkx as nx
# from tqdm import tqdm
import os
from numba import njit
from concurrent.futures import ProcessPoolExecutor, as_completed
start_time = time.time()
#===============================================
# Global Parameters
num_agents = 100
p=0.1
mutation_rate = 0.001
b, c = 1, 0.1
num_generations = 10**7
sample_interval = 1000

num_samples = num_generations // sample_interval
num_realizations = 100
#=============================================


@njit
def play_games(kappa, ownimage, payoff, imagescore_others, neighbors,node_k,max_games):
    
    N = len(kappa)
    coop_total = 0
    total_interactions = 0

    for i in range(N):
        payoff[i] = 0

    for g in range(max_games):

        donor = np.random.randint(0, N)
        nbrs = neighbors[donor][:node_k[donor]]
        receiver = nbrs[np.random.randint(0, node_k[donor])]
        total_interactions += 1
        #donor is upstream
        if kappa[donor] == 0: 
            if ownimage[donor] == 1:#upstream individual is +vely motivated
                payoff[donor] -= c
                payoff[receiver] += b
                coop_total += 1
                ownimage[receiver] = 1
                imagescore_others[donor] = 1
            else: #upstream individual is -vely motivated
                ownimage[receiver] = -1
                imagescore_others[donor] = -1

        #donor is downstream
        elif kappa[donor] == 1:
            if imagescore_others[receiver] == 1:
                payoff[donor] -= c
                payoff[receiver] += b
                coop_total += 1
                ownimage[receiver] = 1
                imagescore_others[donor] = 1
            else:
                ownimage[receiver] = -1
                imagescore_others[donor] = -1
        #donor is allD
        elif kappa[donor]==2:
            ownimage[receiver] = -1
            imagescore_others[donor] = -1
        payoff[donor] +=c
        payoff[receiver] +=c
    C_global = coop_total / total_interactions
    return C_global

    #==================================================================
@njit
def new_generation(kappa, ownimage, payoff, imagescore_others,neighbors,node_k):
    N = len(kappa)
    new_kappa = np.zeros(N, dtype=np.int32) # new kappa to store the values before moving it to next generation

    for i in range(N):
        nbrs = neighbors[i][:node_k[i]]
        local_size = len(nbrs) + 1
        local_group = np.empty(local_size, dtype=np.int32) # create empty array to fill with local group
        for j in range(len(nbrs)):
            local_group[j] = nbrs[j]
        local_group[-1] = i

    #compute the local payoff sum to make sure reproduction happens according to payoff
        local_payoff = 0.0
        for j in range(local_size):
            local_payoff += payoff[local_group[j]]

        #sampling with payoff
        if local_payoff > 0:
            r = np.random.random() * local_payoff #random number (0, total local payoff)
            s = 0
            for j in range(local_size): #find the index of the parent whose payoff crosess the cum dist
                idx = local_group[j]
                s += payoff[idx]
                if s >= r:
                    parent = idx
                    break   
        else:
            parent = local_group[np.random.randint(0, local_size)]

        # Mutation
        if np.random.random() > mutation_rate:
            new_kappa[i] = kappa[parent]
        else:
            new_kappa[i] = np.random.randint(0, 3)
    for i in range(N):
        kappa[i] = new_kappa[i]
        ownimage[i] = 1
        imagescore_others[i] = 1


@njit
def simulate(kappa,ownimage,payoff,imagescore_others,neighbors,node_k,max_games):

    C_globalCum = 0.0
    kappa_upCum = 0.0
    kappa_downCum = 0.0
    kappa_defCum = 0.0
    sample_idx = 0

    results = np.zeros((num_samples, 5), dtype=np.float32)
    N = len(kappa)

    for gen in range(num_generations):
        Cg = play_games(kappa, ownimage, payoff,imagescore_others, neighbors,node_k,max_games)

        C_globalCum += Cg
        up = 0
        down = 0
        defe = 0

        for i in range(N):
            if kappa[i] == 0:
                up += 1
            elif kappa[i] == 1:
                down += 1
            else:
                defe += 1

        kappa_upCum   += up / N
        kappa_downCum += down / N
        kappa_defCum  += defe / N

        new_generation(kappa, ownimage, payoff,imagescore_others, neighbors,node_k)

        if gen % sample_interval == 0 and sample_idx < num_samples:
            results[sample_idx, 0] = (gen+1)
            results[sample_idx, 1] = kappa_upCum / (gen+1)
            results[sample_idx, 2] = kappa_downCum / (gen+1)
            results[sample_idx, 3] = kappa_defCum / (gen+1)
            results[sample_idx, 4] = C_globalCum / (gen+1)
            sample_idx += 1
    return results


def run_one_realization(realization_id):

    # -----------------------------------------
    # Independent random seed
    seed = 1000 + realization_id

    # -----------------------------------------
    # Generate a connected ER network
    # -----------------------------------------
    while True:

        G = nx.erdos_renyi_graph(num_agents,p,seed=seed)

        if nx.is_connected(G):
            break
        seed += 1

    # -----------------------------------------
    # Construct neighbor arrays
    max_degree = max(dict(G.degree).values())

    neighbors_array = np.zeros((num_agents,max_degree),dtype=np.int32)

    node_k = np.zeros(num_agents,dtype=np.int32)

    for i in range(num_agents):
        nbrs = list(G.neighbors(i))
        node_k[i] = len(nbrs)
        neighbors_array[i,:node_k[i]] = nbrs

    # -----------------------------------------
    # Number of edges in this realization
    max_games = G.number_of_edges()

    # -----------------------------------------
    # Initial conditions
    np.random.seed(seed)
    ownimage = np.ones(num_agents,dtype=np.int32)
    payoff = np.zeros(num_agents,dtype=np.float64)
    imagescore_others = np.ones(num_agents,dtype=np.float64)
    kappa = np.random.randint(0,3,num_agents).astype(np.int32)

    # -----------------------------------------
    # Run the evolutionary simulation
    results = simulate(kappa,ownimage,payoff,imagescore_others,neighbors_array,node_k,max_games)

    print("Finished realization:",realization_id + 1)
    return realization_id, results


# ============================================================
# NUMBER OF ER NETWORK REALIZATIONS
# ============================================================

if __name__ == "__main__":
    num_realizations = 100

    all_results = np.zeros((num_realizations,num_samples,5),dtype=np.float64)

    num_workers = min(num_realizations,max(1, os.cpu_count() - 2))

    print("Number of workers:",num_workers)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:

        futures = [executor.submit(run_one_realization,r) for r in range(num_realizations)]

        for future in as_completed(futures):

            realization_id, results = future.result()

            all_results[realization_id,:,: ] = results


    mean_results = np.mean(all_results,axis=0)

    np.savetxt(
        f"ER_average_N={num_agents}_p={p}_R={num_realizations}.txt",
        mean_results,
        header="generation f_up f_down f_def C_global",
        fmt="%.8f")

runtime = time.time() - start_time
print(f"Runtime: {runtime:.6f} seconds")
