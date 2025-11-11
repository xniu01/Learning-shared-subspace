import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import trim_mean
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import pickle

# Prepare Data for a Fixed Targeted Hospital
# Fix a hospital i to be studied
def prep_data_fixed_h(i, yvar, prac_list, data_all):
    h = data_all['PracticeGuid'].value_counts().index[i]
    print('number of data at h', data_all['PracticeGuid'].value_counts()[i])

    prac_list.remove(h)

    # All data to be considered
    data_prac_ls = data_all.loc[data_all['PracticeGuid'].isin(prac_list)]
    print('total data', len(data_prac_ls))

    # Select columns to scale (all except the excluded one)
    xvars = [col for col in data_all.columns if col != yvar and col != 'PatientGuid' and col != 'PracticeGuid']

    # List of training data for each hospital
    list_df_prac = []
    n_set = []
    for i in prac_list:
        df = data_prac_ls.loc[data_all['PracticeGuid'] == i]
        X_train, X_test, y_train, y_test = train_test_split(df[xvars], df[yvar], test_size=0.2)
        df_train = pd.concat([X_train, y_train], axis=1)
        df_train['PracticeGuid'] = i
        list_df_prac.append(df_train)
        n_set.append(len(df_train))

    print('total training data', sum(n_set))
        
    # Feature selection using training data of other hospitals
    df_prac_train = pd.concat([list_df_prac[i] for i in range(len(prac_list))], axis=0, ignore_index=True)

    # Standardize the features
    scaler = StandardScaler()
    df_prac_scaled = df_prac_train.copy()
    df_prac_scaled[xvars] = scaler.fit_transform(df_prac_train[xvars])
    
    # Compute correlation matrix
    corr_matrix = np.abs(df_prac_scaled[xvars].corr())
    
    # Identify and remove highly correlated features
    high_corr = (corr_matrix > 0.9).sum() > 1
    df_prac_filtered = df_prac_scaled[xvars].loc[:, ~high_corr]
    
    # Select variables using the training data from other hospitals
    mdl = LassoCV(cv=10).fit(df_prac_filtered, df_prac_train[yvar])
    xvars_sl = [df_prac_filtered.columns[i] for i in range(len(df_prac_filtered.columns)) if mdl.coef_[i] != 0]
    
    # Contextual dimension
    d = len(xvars_sl) 
    print('d', d)

    # List of dataframes for each hospital, scaled
    list_df_prac_scaled = []
    for i in prac_list:
        df = df_prac_scaled.loc[df_prac_scaled['PracticeGuid'] == i]
        list_df_prac_scaled.append(df)

    # Data at the target hospital
    df_h = data_all.loc[data_all['PracticeGuid'] == h]
    df_h_scaled = df_h.copy()
    df_h_scaled[xvars] = scaler.transform(df_h[xvars])

    return d, xvars_sl, df_prac_scaled, n_set, list_df_prac_scaled, df_h_scaled

# Methods
# Linear regression using all other clients
def globLinearReg(xvars_sl, yvar, df_prac_scaled, df_h_scaled):
    X_train = df_prac_scaled[xvars_sl]
    y_train = df_prac_scaled[yvar]

    model = LinearRegression()
    model.fit(X_train, y_train)

    auc = roc_auc_score(df_h_scaled[yvar], model.predict(df_h_scaled[xvars_sl]))
    return auc
# Independent linear regression on the client
def indLinearReg(X_h_train, X_h_test, y_h_train, y_h_test):
    model = LinearRegression()
    model.fit(X_h_train, y_h_train)

    return roc_auc_score(y_h_test, model.predict(X_h_test))
# Our unified estimator to estimate B
def unified(list_df_prac_scaled, xvars_sl, n_set, g_set, d): # Here g is the number of groups

    M = len(list_df_prac_scaled)
    Z = np.zeros([d, d])
    h = []
    for i in range(M):
        df = list_df_prac_scaled[i]

        g_set[i] = min(n_set[i], g_set[i])
        h.append(int(n_set[i]/g_set[i])) # Number of data in each group
        u = [np.zeros(d) for _ in range(g_set[i])]

        for r in range(g_set[i]):
            start = r*h[i]
            if r < g_set[i] - 1:
                end = (r+1)*h[i]
            else:
                end = (r+1)*h[i] #-1
            for j in range(start, end):
                df_ij = df.iloc[j]
                y_ij = float(df_ij['dmIndicator'])
                x_ij = df_ij[xvars_sl].to_numpy().astype(float)
                u[r] += y_ij * x_ij # x[i][j] = df[xvars_sl].iloc[j].to_numpy()
        for r in range(g_set[i]):
            for s in range(r+1, g_set[i]):
                Z = Z + n_set[i] * (np.outer(u[r], u[s]) + np.outer(u[s], u[r])) / (g_set[i]**2)
    
    U, _, _ = np.linalg.svd(Z)

    return U
# MoM estimator
def MoM(list_df_prac_scaled, xvars_sl, n_set, d):
    
    M = len(list_df_prac_scaled)
    Z = np.zeros([d, d])
    for i in range(M):
        df = list_df_prac_scaled[i]
        for j in range(n_set[i]):
            df_ij = df.iloc[j]
            y_ij = float(df_ij['dmIndicator'])
            x_ij = df_ij[xvars_sl].to_numpy().astype(float)
            Z += np.outer(y_ij * x_ij, y_ij * x_ij)

    U, _, _ = np.linalg.svd(Z)

    return U
# Duchi's estimator
def Duchi(list_df_prac_scaled, xvars_sl, n_set, d):

    M = len(list_df_prac_scaled)
    Z = np.zeros([d, d])
    for i in range(M):
        df = list_df_prac_scaled[i]
        u = np.zeros(d)
        for j in range(n_set[i]):
            df_ij = df.iloc[j]
            y_ij = float(df_ij['dmIndicator'])
            x_ij = df_ij[xvars_sl].to_numpy().astype(float)
            u += y_ij * x_ij
            Z -= np.outer(y_ij * x_ij, y_ij * x_ij) /(n_set[i] * (n_set[i]-1))
        Z += np.outer(u, u) /(n_set[i] * (n_set[i]-1))

    U, _, _ = np.linalg.svd(Z)

    return U
# Learn alpha locally using linear regression
def alphaLinear(U, k_list, X_h_train, X_h_test, y_h_train, y_h_test):
    auc = [] # list of auc results for different k
    for k in k_list:
        B = U.T[:k].T

        model = LinearRegression()
        model.fit(X_h_train @ B, y_h_train)
        auc.append(roc_auc_score(y_h_test, model.predict(X_h_test @ B)))
    
    return auc
# The RMEstimator introduced by Xu and Bastani
def RMELinear(list_df_prac_scaled, X_h_train, X_h_test, y_h_train, y_h_test, xvars_sl, yvar, omega_list):
    
    auc_list = []
    betaInd = []
    for i in range(len(list_df_prac_scaled)):        
        df = list_df_prac_scaled[i]
        model = LinearRegression()
        model.fit(df[xvars_sl], df[yvar])
        betaInd.append(np.concatenate(([model.intercept_], model.coef_)))

    model = LinearRegression()
    model.fit(X_h_train, y_h_train)
    betaInd.append(np.concatenate(([model.intercept_], model.coef_)))

    for omega in omega_list:
        betaTrm = trim_mean(betaInd, omega, axis=0)

        model = LassoCV(max_iter=5000)
        model.fit(X_h_train, y_h_train - X_h_train @ betaTrm[1:] + betaTrm[0])
        auc = roc_auc_score(y_h_test, model.predict(X_h_test) + X_h_test @ betaTrm[1:] + betaTrm[0])
        auc_list.append(auc)

    return auc_list

# Main: Run the Methods
# Prepare data
# Load data
data_all = pd.read_csv('Data/diabetes.csv')
data_all = data_all[data_all['dmIndicator'].isin([0, 1])]
print('data shape', data_all.shape)

# Top 103 hospitals with the most observations (>=20) 
M = 103
print('median', np.median(list(data_all['PracticeGuid'].value_counts())[:M]))
print('mean', np.mean(list(data_all['PracticeGuid'].value_counts())[:M]))
print('mimimum', list(data_all['PracticeGuid'].value_counts())[M-1])

# Hospitals to be considered
prac_list = list(data_all['PracticeGuid'].value_counts().index[:M])

# Y variable to be predict
yvar = 'dmIndicator'

#h_list = [6, 21, 24]
#seed_list = [2025070402, 2025030201, 2025030201]

h_list = [4, 8, 9, 10, 12, 14, 16, 20]
seed_list = [220251001, 2202500892, 2025023461, 376730201, 134770402, 6481, 456070402, 202556201]

for i, h in enumerate(h_list):
    # Load data
    data_all = pd.read_csv('Data/diabetes.csv')
    data_all = data_all[data_all['dmIndicator'].isin([0, 1])]

    # Hospitals to be considered
    prac_list = list(data_all['PracticeGuid'].value_counts().index[:M])

    np.random.seed(seed_list[i])

    d, xvars_sl, df_prac_scaled, n_set, list_df_prac_scaled, df_h_scaled =  prep_data_fixed_h(h, yvar, prac_list, data_all)

    # Training on other hospitals
    globLinear_auc = globLinearReg(xvars_sl, yvar, df_prac_scaled, df_h_scaled)
    print('Global linear', globLinear_auc)

    # Training involving the targeting hospital
    indLinear_auc = []
    RMELinear_auc = []
    unifiedLinear_auc = []
    MoMLinear_auc = []
    DuchiLinear_auc = []

    # Parameters to be tuned
    omega_list = [0.1*i for i in range(1,6)]
    k_list = list(range(1, 40))
    g_list = [[2*j for i in range(len(n_set))] for j in range(1, 11)] + [[int(n_set[i]/ 4) for i in range(len(n_set))]] + [[int(n_set[i]/2) for i in range(len(n_set))]] +   [n_set]

    np.random.seed(seed_list[i]) #2025070402 for h = 6; #2025030201 for h=21; 2025030201  for h=24

    for t in range(100):
        X_h_train, X_h_test, y_h_train, y_h_test = train_test_split(df_h_scaled [xvars_sl], df_h_scaled[yvar], test_size=0.2)

        if y_h_test.eq(0).all():
            continue
        print('t', t)

        # Independent training
        indLinear_auc.append(indLinearReg(X_h_train, X_h_test, y_h_train, y_h_test))
        # Sparse heterogeneity model
        RMELinear_auc.append(RMELinear(list_df_prac_scaled, X_h_train, X_h_test,    y_h_train, y_h_test, xvars_sl, yvar, omega_list))

        # Supspace model: Learn B using our unified estimator
        unifiedLinear_auc.append([])
        for g_set in g_list:
            U = unified(list_df_prac_scaled, xvars_sl, n_set, g_set, d)

            auc = alphaLinear(U, k_list, X_h_train, X_h_test, y_h_train, y_h_test)
            unifiedLinear_auc[-1].append(auc)

        # Learn B using the MoM estimator
        U = MoM(list_df_prac_scaled, xvars_sl, n_set, d)

        auc = alphaLinear(U, k_list, X_h_train, X_h_test, y_h_train, y_h_test)
        MoMLinear_auc.append(auc)
    #
        # Learn B using the Duchi's estimator
        U = Duchi(list_df_prac_scaled, xvars_sl, n_set, d)

        auc = alphaLinear(U, k_list, X_h_train, X_h_test, y_h_train, y_h_test)
        DuchiLinear_auc.append(auc)
        
    # Save results
    # Create the folder if it doesn't exist
    path = f"results/{h}/seed_{seed_list[i]}/"
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(f"{path}globLinear_auc_t_{t}.pkl","wb") as f:
        pickle.dump(globLinear_auc, f)
    with open(f"{path}indLinear_auc_t_{t}.pkl","wb") as f:
        pickle.dump(indLinear_auc, f)
    with open(f"{path}RMELinear_auc_t_{t}.pkl","wb") as f:
        pickle.dump(RMELinear_auc, f)
    with open(f"{path}MoMLinear_auc_t_{t}.pkl","wb") as f:
        pickle.dump(MoMLinear_auc, f)
    with open(f"{path}DuchiLinear_auc_t_{t}.pkl","wb") as f:
        pickle.dump(DuchiLinear_auc, f)
    with open(f"{path}unifiedLinear_auc_t_{t}.pkl","wb") as f:
        pickle.dump(unifiedLinear_auc, f)