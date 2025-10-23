import argparse

parser = argparse.ArgumentParser(description="My experiment runner")
parser.add_argument(
    "--rep",
    type=int,
    required=True,
    help="Number of repetitions"
)
parser.add_argument(
    "--n",
    type=int,
    default=5,
    help="Number of nodes (default: 5)"
)
parser.add_argument(
    "--d",
    type=int,
    default=5,
    help="Dimension parameter (default: 5)"
)
args = parser.parse_args()
rep = args.rep
n = args.n
d = args.d


import time

import numpy as np
import matplotlib.pyplot as plt

from sem import BoxSCM
from lscalei import l_scale_i

import copy


params = {'mathtext.default': 'regular' }  
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams.update(params)

plt.rc('font',size=20)
plt.rc('axes',titlesize=20)
plt.rc('axes',labelsize=20)
plt.rc('xtick',labelsize=20)
plt.rc('ytick',labelsize=20)
plt.rc('legend',fontsize=20)
plt.rc('figure',titlesize=20)


seed = 42
gamma = 0.2
MAX_COND_NUM = 4



rng = np.random.default_rng(seed)
scm = BoxSCM(n, rng=rng, type_int="soft int")
print("Adjacency matrix:", scm.adj_mat.astype(int), sep='\n')


print("Weights matrix:", scm.weight_vectors)

g = rng.standard_normal((d, n))
g_svd = np.linalg.svd(g)
while g_svd.S[0] / g_svd.S[-1] > MAX_COND_NUM:
    g = rng.standard_normal((d, n))
    g_svd = np.linalg.svd(g)

# g is (25,5)
U, S, Vh = np.linalg.svd(g, full_matrices=False)
# now U.shape == (25,5), S.shape == (5,), Vh.shape == (5,5)
invS = np.diag(1.0 / S)           # (5×5)

# (5×5) @ (5×5) @ (5×25) → (5×25)
ginv = Vh.T @ np.diag(1.0 / S) @ U.T


scm.rng = np.random.default_rng(seed+rep)   # different RNG per repeat

#rewards
theta = np.ones(n)

# T = 18200


# Forced exploration parameter
T0 = 3000

T = (n+1)*T0 +2000

def causal_order(M):
    """
    M: numpy array of shape (n, n), with M[i,j]==1 meaning edge j->i.
    Returns: a list of nodes [v0, v1, ..., v_{n-1}] such that all edges
             go forward in the list.
    """
    import numpy as np
    from collections import deque

    M = np.asarray(M, dtype=int)
    n = M.shape[0]
    # indegree[i] = number of parents of i = sum over j of M[i,j]
    indegree = M.sum(axis=0).tolist()


    # start with all nodes with no incoming edges
    q = deque([i for i in range(n) if indegree[i] == 0])
    order = []

    while q:
        u = q.popleft()
        order.append(u)
        # “remove” all edges u->v, i.e. for any v where M[v,u]==1
        for v in range(n):
            if M[u, v]:
                indegree[v] -= 1
                if indegree[v] == 0:
                    q.append(v)

    if len(order) != n:
        raise ValueError("The graph has at least one cycle!")
    return order



mca0 = [frozenset()] + [frozenset([i]) for i in range(n)]
int_lists = [[]] * T0 + sum([[[i]] * T0 for i in range(n)], [])
z_samples = np.concat(list(map(lambda int_list: scm.sample(int_list, (T0,)), mca0)), 0)
x_samples = z_samples @ g.T
print(f"{z_samples.shape = }, {x_samples.shape = }")


int_lists_all = copy.deepcopy(int_lists)
z_samples_all = z_samples.copy()     # same as np.copy(z_samples)
x_samples_all = x_samples.copy()     # same as np.copy(x_samples)

rewards_all = np.array([theta.T @ z_sample for z_sample in z_samples_all])

print(rewards_all.shape)


N_mca0 = [T0]*n

Ni = [[n*T0,T0]]*n

regret = []

#best
true_mean = np.zeros(n)
for idx in scm.top_order:
    if len(scm.pa[idx])==0:
        true_mean[idx] = 0.5
    else:
        true_mean[idx] = 0.5 + scm.weight_vectors[idx].T @ true_mean[scm.pa[idx]]
t_m = sum(true_mean)

for t in range((n+1)*T0):
    a = int_lists[t]
    #current
    a_mean = np.zeros(n)
    for idx in scm.top_order:
        if len(scm.pa[idx])==0:
            a_mean[idx] = 0.5
        else:
            # print("idx", idx, "and", idx in a)
            if idx in a:
                a_mean[idx] = 0.5 + 0.1*scm.weight_vectors[idx].T @ true_mean[scm.pa[idx]]    
            else:
                a_mean[idx] = 0.5 + scm.weight_vectors[idx].T @ true_mean[scm.pa[idx]]  
    a_m = sum(a_mean)
    regret.append(t_m-a_m)


start = time.time()

for t in range((n+1)*T0, T):
    print(t, "/", T, flush=True)
    # CRL estimates
    crl = l_scale_i(n, x_samples, int_lists, hard_intervention=False, gamma=gamma)
    enc_est_s, dag_est_s = crl[0]

    dag_est_s = dag_est_s.astype(int)

    pa = [np.nonzero(dag_est_s[:, i])[0] for i in range(n)]
    pi = causal_order(dag_est_s)

    #calculate u
    u_ = np.zeros(n)
    for idx in pi:
        # print(idx)
        if len(pa[idx]) == 0:
            u_[idx] = 1
        else:
            u_[idx] =  sum(u_[pa[idx]]) + np.sqrt(len(pa[idx]))

    u = sum(u_) + np.sqrt(n)

    ####################
    # Under-sampling rule
    ####################
    f_t = d **(1/3) * n**(2/3) * u**(-2/3) * t**(2/3)

    mca0_UE = [x for x in N_mca0 if x < f_t]
    if len(mca0_UE)>0:
        a = mca0_UE[0]
    else:
        # delta_t = 0.6/np.pi**2/t**2
        delta_t = 0.1

        hat_Z = x_samples_all @ enc_est_s.T


        ########
        # parameter estimation
        ########

        #initialization
        V=[]
        tilde_V=[]
        for i in range(n):
            V.append( np.array( (np.eye(len(pa[i])+1),np.eye(len(pa[i])+1)) ) )
            tilde_V.append(np.array((np.eye(len(pa[i])+1),np.eye(len(pa[i])+1))))

        hat_b=[]
        g__ = []
        for i in range(n):
            hat_b.append(np.zeros((2,len(pa[i])+1,1)))
            g__.append(np.zeros((2,len(pa[i])+1,1)))

        zeta_t = 0.1* t*np.sqrt((d+np.log(1/delta_t))/f_t)



        #######
        # weight matrix
        #######

        for idx in range(t):
            #recalculate weights
            for i in range(n):
                if i in int_lists_all[idx]:
                    weights = min(1/zeta_t, 1/zeta_t/np.sqrt(np.matmul(np.matmul(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])).reshape([1,-1]), np.linalg.inv(tilde_V[i][1])), np.concatenate((np.array([1]), hat_Z[idx,pa[i]]))) ) )
                    V[i][1] += weights *  np.outer(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])) , np.concatenate((np.array([1]), hat_Z[idx,pa[i]])))
                    tilde_V[i][1] += weights**2 *  np.outer(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])),np.concatenate((np.array([1]), hat_Z[idx,pa[i]])))
                    g__[i][1] += (weights * np.concatenate((np.array([1]), hat_Z[idx,pa[i]])).transpose() * ([hat_Z[idx,i]])).reshape(-1, 1)

                else: 
                    # print("!!!!!!!")
                    # print(np.sqrt(np.matmul(np.matmul(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])).reshape([1,-1]), np.linalg.inv(tilde_V[i][0])), np.concatenate((np.array([1]), hat_Z[idx,pa[i]])))))
                    weights = min(1/zeta_t, 1/zeta_t/np.sqrt(np.matmul(np.matmul(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])).reshape([1,-1]), np.linalg.inv(tilde_V[i][0])), np.concatenate((np.array([1]), hat_Z[idx,pa[i]]))) ) )
                    V[i][0] += weights *  np.outer(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])), np.concatenate((np.array([1]), hat_Z[idx,pa[i]])))
                    tilde_V[i][0] += weights**2 *  np.outer(np.concatenate((np.array([1]), hat_Z[idx,pa[i]])), np.concatenate((np.array([1]), hat_Z[idx,pa[i]])))
                    # print("@@@@@@@")
                    # print(g[i][0].shape)
                    # print(weights * np.concatenate((np.array([1]), hat_Z[idx,pa[i]])).transpose() * ([hat_Z[idx,i]]))
                    g__[i][0] += (weights * np.concatenate((np.array([1]), hat_Z[idx,pa[i]])).transpose() * ([hat_Z[idx,i]])).reshape(-1, 1)

        VV=[]
        for i in range(n):
            hat_b[i][0] =  np.matmul(np.linalg.inv(V[i][0]), g__[i][0])
            hat_b[i][1] =  np.matmul(np.linalg.inv(V[i][1]), g__[i][1])

            VV.append(np.array((np.matmul(np.matmul(V[i][0],np.linalg.inv(tilde_V[i][0])), V[i][0]),np.matmul(np.matmul(V[i][1],np.linalg.inv(tilde_V[i][1])),V[i][1]))))



        ####################
        # Node by Node calculate UCB
        ####################


        mean = np.zeros(n)
        int_ = []
        for idx in pi:
            #choose from obs and int
            beta_t = 1+ np.sqrt(len(pa[idx])+1) + np.sqrt(2*np.log(n/delta_t)+ (len(pa[idx])+1) *np.log((1+ Ni[idx][0]/(len(pa[idx])+1) /zeta_t**2))) 
            beta_t = 0.1 * beta_t

            feat = np.concatenate((np.array([1]), mean[pa[idx]])).reshape(-1, 1)
            Vinv = np.linalg.inv(VV[idx][0])    # shape (1,1)
            numer = Vinv @ feat               # shape (1,1)
            denom = np.sqrt(feat.T @ Vinv @ feat)  # shape (1,1)
            bonus = numer / denom             # shape (1,1)

            y_obs = hat_b[idx][0] + beta_t * bonus


            beta_t = 1+ np.sqrt(len(pa[idx])+1) + np.sqrt(2*np.log(n/delta_t)+ (len(pa[idx])+1) *np.log((1+ Ni[idx][1]/(len(pa[idx])+1) /zeta_t**2))) 
            beta_t = 0.1 * beta_t

            # feat = np.concatenate((np.array([1]), mean[pa[idx]])).reshape(-1, 1)
            Vinv = np.linalg.inv(VV[idx][1])    # shape (1,1)
            numer = Vinv @ feat               # shape (1,1)
            denom = np.sqrt(feat.T @ Vinv @ feat)  # shape (1,1)
            bonus = numer / denom             # shape (1,1)


            y_int = hat_b[idx][1] + beta_t * bonus
            try:
                mean_obs = y_obs.T @ np.concatenate((np.array([1]), mean[pa[idx]]))
                mean_int = y_int.T @ np.concatenate((np.array([1]), mean[pa[idx]]))
            except:
                mean_obs = y_obs 
                mean_int = y_int 

            # print("idx: ", idx, ", mean_obs: ",mean_obs, ", mean_int: ",mean_int)

            if mean_obs > mean_int:
                mean[idx] = mean_obs
                Ni[idx][0] +=1
            else:
                mean[idx] = mean_int
                Ni[idx][1] +=1
                int_.append(idx)

    a=frozenset(int_)

    int_lists_all  += [a]
    z_sample = scm.sample(a)
    z_samples_all = np.concatenate((z_samples_all, z_sample.reshape(1, -1)), axis=0)
    x_samples_all = z_samples_all @ g.T

    if len(a) == 1:
        int_lists += [a]
        z_samples = np.concatenate((z_samples, z_sample.reshape(1, -1)), axis=0)
        x_samples = z_samples @ g.T

    #calculate the regret

    #current
    a_mean = np.zeros(n)
    for idx in scm.top_order:
        if len(pa[idx])==0:
            a_mean[idx] = 0.5
        else:
            # print("idx", idx, "and", idx in a)
            if idx in a:
                a_mean[idx] = 0.5 + 0.1*scm.weight_vectors[idx].T @ true_mean[scm.pa[idx]]    
            else:
                a_mean[idx] = 0.5 + scm.weight_vectors[idx].T @ true_mean[scm.pa[idx]]  
    a_m = sum(a_mean)

    regret.append(t_m-a_m)


end= time.time()

cumsum_regret = np.cumsum(regret)
plt.figure()
plt.plot(cumsum_regret,linewidth=2)
plt.xlabel('Round')
plt.ylabel('Cumulative Regret')
plt.title('Cumulative Regret over Time')
plt.savefig(f'./plot/regret_n_{n}_d_{d}_rep_{rep}.pdf',bbox_inches='tight',pad_inches=0.02,dpi=200)

print("time: ", start - end)

np.save(f'./data/regret_n_{n}_d_{d}_rep_{rep}.npy', regret)

