# %%
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt

# %%
chembl_df = pd.read_csv('activities_dedup.csv')

chembl_df.head()

# %%
df = chembl_df[['gene', 'canonical_smiles', 'scaffold']]
df

# %% [markdown]
# ### Gen the ECFP4 fingerprints
# - actually the count sum to numpy arr

# %%
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)

def get_count_ecfp4 (smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol:
        return fp.GetCountFingerprintAsNumPy(mol)
    else:
        return np.zeros(2048, dtype=np.uint32)

df['count_ecfp4'] = df['canonical_smiles'].apply(get_count_ecfp4)

df['count_ecfp4'].head()

# %%
# checking for dead cells
(df['count_ecfp4'].apply(np.sum) == 0).sum()

# %% [markdown]
# ### EDA
# - similarity (Tanimoto) by therapeutic area

# %%
from rdkit import DataStructs
from tqdm.autonotebook import tqdm as notebook_tqdm

# %%

from sklearn.metrics.pairwise import pairwise_distances

# --------------------------------------------
# Prepare data
# --------------------------------------------
X_fp = np.vstack(df['count_ecfp4'].values).astype(np.float32)
print("Fingerprint matrix shape:", X_fp.shape)

# --------------------------------------------
# Count-based Tanimoto (Ruzicka) distance
# --------------------------------------------
def ruzicka_distance(x, y):
    """Return distance = 1 - Ruzicka similarity"""
    mins = np.minimum(x, y).sum()
    maxs = np.maximum(x, y).sum()
    if maxs == 0:
        return 1.0
    return 1.0 - (mins / maxs)

# --------------------------------------------
# Compute pairwise distances (faster with sklearn)
# Note: Still heavy for full 9722 x 9722
# --------------------------------------------
# Recommended: work on a sample first
np.random.seed(42)
sample_size = 2000

sample_idx = np.random.choice(len(X_fp), size=sample_size, replace=False)
X_sample = X_fp[sample_idx]
genes_sample = df['gene'].iloc[sample_idx].values

print("Computing pairwise distances on sample...")
dist_matrix = pairwise_distances(
    X_sample,
    metric=ruzicka_distance,
    n_jobs=-1          # use all cores
)

sim_matrix = 1.0 - dist_matrix
np.fill_diagonal(sim_matrix, 1.0)

print("Done!")

# %%
# 1. Distribution of similarities
upper = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]

plt.figure(figsize=(10, 5))
sns.histplot(upper, bins=50, kde=True, color='steelblue')
plt.title("Pairwise Count-Tanimoto Similarity Distribution")
plt.xlabel("Tanimoto Similarity")
plt.ylabel("Frequency")
plt.show()

print(f"Mean Similarity   : {upper.mean():.3f}")
print(f"Median Similarity : {np.median(upper):.3f}")

# %%
# 2. Heatmap sorted by gene
order = np.argsort(genes_sample)
sim_sorted = sim_matrix[order][:, order]

plt.figure(figsize=(11, 9))
sns.heatmap(sim_sorted, cmap='viridis', xticklabels=False, yticklabels=False)
plt.title("Tanimoto Similarity Heatmap (sorted by Gene)")
plt.tight_layout()
plt.show()

# %%
# 3. Nearest Neighbor stats
np.fill_diagonal(sim_matrix, -1)
nn_sims = sim_matrix.max(axis=1)

print(f"Mean Nearest-Neighbor Similarity: {nn_sims.mean():.3f}")
print(f"% molecules with NN similarity > 0.85: {(nn_sims > 0.85).mean()*100:.1f}%")

# %% [markdown]
# ### Modelling

# %%
df

# %%

from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, classification_report
import xgboost as xgb

# --------------------------------------------
# Features & Target
# --------------------------------------------
X = np.vstack(df['count_ecfp4'].values).astype(np.float32)
y = df['gene'].values

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Groups (important for proper split)
groups = df['scaffold']  

print("X shape:", X.shape)
print("Number of classes:", len(le.classes_))

# %%
# First split into Train+Val and Test (group-aware)
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y_encoded, groups=groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
groups_train = groups.iloc[train_idx].reset_index(drop=True)

print("Train size:", len(X_train))
print("Test size :", len(X_test))

# %% [markdown]
# ### Logistic

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

# %%
# Cross-Validation + Tuning C
C_values = np.logspace(-3, 2, 12) 
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)

log_results = []

for C in notebook_tqdm(C_values, desc="Tuning C"):
    fold_f1 = []
    fold_acc = []
    
    for train_idx, val_idx in cv.split(X_train, y_train, groups=groups_train):     

        # split
        X_tr = X_train[train_idx]
        X_va = X_train[val_idx] 
        y_tr = y_train[train_idx]
        y_va = y_train[val_idx]   
        
        # train
        model = LogisticRegression(random_state=42, C=C, class_weight='balanced',max_iter=2000)
        model.fit(X_tr, y_tr)
        
        # predict
        y_pred = model.predict(X_va)
        
        fold_f1.append(f1_score(y_va, y_pred, average='macro'))
        fold_acc.append(accuracy_score(y_va, y_pred))
    
    log_results.append({
        'C': C,
        'mean_f1_macro': np.mean(fold_f1),
        'std_f1_macro': np.std(fold_f1),
        'mean_accuracy': np.mean(fold_acc),
        'std_accuracy': np.std(fold_acc)
    })



log_results_df = pd.DataFrame(log_results).sort_values('mean_f1_macro', ascending=False)
print(log_results_df)

# %%
sns.lineplot(data=log_results_df[:5], x='mean_f1_macro', y='C')

# %%
best_C = log_results_df.iloc[0]['C']
print(f"\nBest C: {best_C:.5f}")

final_log =  LogisticRegression(random_state=42, C=best_C, class_weight='balanced',max_iter=2000)
final_log.fit(X_train, y_train)

# %%
# Testing Logistic Model

y_pred = final_log.predict(X_test)

log_f1_macro = f1_score(y_test ,y_pred, average='macro')
log_acc = accuracy_score(y_test,y_pred)

print(f"Log f1_macro: {log_f1_macro}")
print(f"Log Accuracy: {log_acc}")

# %% [markdown]
# - Decision tree

# %%
from sklearn.tree import DecisionTreeClassifier
from itertools import product

# %%
max_depth_values = [3, 5, 7, 10, 15, 20, None]
min_samples_leaf_values = [1, 3, 5, 10, 20]

# %%
dt_param_grid = list(product(max_depth_values, min_samples_leaf_values))

dt_results = []

for max_depth, min_samples_leaf in notebook_tqdm(dt_param_grid, desc="Tuning Decision Tree"):
    fold_f1 = []
    fold_acc = []
    
    for train_idx, val_idx in cv.split(X_train, y_train, groups=groups_train):

        # split
        X_tr = X_train[train_idx]
        X_va = X_train[val_idx] 
        y_tr = y_train[train_idx]
        y_va = y_train[val_idx] 
        
        model = DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight='balanced',
                    random_state=42
                )
        
        model.fit(X_tr, y_tr)
        
        y_pred = model.predict(X_va)
        
        fold_f1.append(f1_score(y_va, y_pred, average='macro'))
        fold_acc.append(accuracy_score(y_va, y_pred))
    
    dt_results.append({
        'max_depth': max_depth,
        'min_samples_leaf': min_samples_leaf,
        'mean_f1_macro': np.mean(fold_f1),
        'std_f1_macro': np.std(fold_f1),
        'mean_accuracy': np.mean(fold_acc),
        'std_accuracy': np.std(fold_acc)
    })

# %%
dt_results_df = pd.DataFrame(dt_results).sort_values('mean_f1_macro', ascending=False)
print(dt_results_df.head(10))

# %%
sns.lineplot(data=dt_results_df[:5], x='mean_f1_macro', y='max_depth')

# %%
dt_results_df = dt_results_df.replace({np.nan: None})
best_params = dt_results_df.iloc[0]
best_depth = best_params['max_depth']
best_leaf = int(best_params['min_samples_leaf'])

# The final Decision tree Model

print(f"Best max_depth: {best_depth}")
print(f"Best min_samples_leaf: {best_leaf}")
final_dt = DecisionTreeClassifier(
                max_depth=best_depth,
                min_samples_leaf=best_leaf,
                class_weight='balanced',
                random_state=42
                )
final_dt.fit(X_train, y_train)

# %%
# Testing Decision Model

y_pred = final_dt.predict(X_test)

dt_f1_macro = f1_score(y_test ,y_pred, average='macro')
dt_acc = accuracy_score(y_test ,y_pred)
print(f"DT f1_macro: {dt_f1_macro}")
print(f"DT Accuracy: {dt_acc}")

# %% [markdown]
# - Random Forest

# %%
from sklearn.ensemble import RandomForestClassifier

# %%
# light params for RF model

rf_param_grid = list(product(
    [10, 20, 30, None], # depth
    [1, 3, 5, 10],       # min leaf
    [10, 50, 100, 150, 200, 250, 300]   # n            
))

# %%
rf_results = []
for max_depth, min_samples_leaf, n in notebook_tqdm(rf_param_grid, desc="Tuning and CV a RF model"):
    fold_f1 = []
    fold_acc = []

    for train_idx, val_idx in cv.split(X_train, y_train, groups=groups_train):
        # split
        X_tr = X_train[train_idx]
        X_va = X_train[val_idx] 
        y_tr = y_train[train_idx]
        y_va = y_train[val_idx] 
            
        model = RandomForestClassifier(
                    n_estimators=n,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight='balanced',
                    random_state=42,
                    n_jobs=-1
                )
        model.fit(X_tr, y_tr)
            
        y_pred = model.predict(X_va)
            
        fold_f1.append(f1_score(y_va, y_pred, average='macro'))
        fold_acc.append(accuracy_score(y_va, y_pred))
        
    rf_results.append({
        'n': n,
        'max_depth': max_depth,
        'min_samples_leaf': min_samples_leaf,
        'mean_f1_macro': np.mean(fold_f1),
        'std_f1_macro': np.std(fold_f1),
        'mean_accuracy': np.mean(fold_acc),
        'std_accuracy': np.std(fold_acc)
    })


# %%
rf_results_df = pd.DataFrame(rf_results).sort_values('mean_f1_macro', ascending=False)
print(rf_results_df.head(10))

# %%
rf_results_df = rf_results_df.replace({np.nan: None})
best_params = rf_results_df.iloc[0]

if best_params['max_depth']:
    best_depth = int(best_params['max_depth'])
else:
    best_depth = None

best_leaf = int(best_params['min_samples_leaf'])
best_n = int(best_params['n'])


print(f"Best params: {best_params}")

final_rf = RandomForestClassifier(
                n_estimators=best_n,
                max_depth=best_depth,
                min_samples_leaf=best_leaf,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
final_rf.fit(X_train, y_train)

# %%
# Testing RF Model

y_pred = final_rf.predict(X_test)

rf_f1_macro = f1_score(y_test,y_pred, average='macro')
rf_acc = accuracy_score(y_test,y_pred)
print(f"RF f1_macro: {rf_f1_macro}")
print(f"RF Accuracy: {rf_acc}")

# %% [markdown]
# - The XGBoost

# %%
import xgboost as xgb

# %%
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

xgb_param_grid = list(product(
    [0.01, 0.05, 0.1, 0.2],          # learning_rate
    [3, 5, 7, 10],                   # max_depth
    [50, 100, 150, 200],                  # n_estimators
    [1, 3, 5]                        # min_child_weight
))

xgb_results = []

for lr, max_depth, n, min_child_weight in notebook_tqdm(xgb_param_grid, desc="Tuning XGBoost on ECFP4"):
    fold_f1 = []
    fold_acc = []

    xgb_params = {
        'eta': lr,
        'max_depth': max_depth,
        'min_child_weight': min_child_weight,
        'objective': 'multi:softprob',
        'num_class': len(le.classes_),
        'eval_metric': 'mlogloss',
        'tree_method': 'hist',
        'seed': 42,
        'verbosity': 0
    }

    for tr_idx, va_idx in cv.split(X_train, y_train, groups=groups_train):
        dtrain = xgb.DMatrix(X_train[tr_idx], label=y_train[tr_idx])
        dval   = xgb.DMatrix(X_train[va_idx], label=y_train[va_idx])

        model = xgb.train(
            params=xgb_params,
            dtrain=dtrain,
            num_boost_round=n,
            evals=[(dval, 'validation')],
            early_stopping_rounds=30,
            verbose_eval=False
        )

        y_pred = np.argmax(model.predict(dval), axis=1)
        fold_f1.append(f1_score(y_train[va_idx], y_pred, average='macro'))
        fold_acc.append(accuracy_score(y_train[va_idx], y_pred))

    xgb_results.append({
        'learning_rate': lr,
        'n_boost_round': n,
        'max_depth': max_depth,
        'min_child_weight': min_child_weight,
        'mean_f1_macro': np.mean(fold_f1),
        'std_f1_macro': np.std(fold_f1),
        'mean_accuracy': np.mean(fold_acc),
        'std_accuracy': np.std(fold_acc)
        })

xgb_results_df = pd.DataFrame(xgb_results).sort_values('mean_f1_macro', ascending=False)
print(xgb_results_df)

# %%
best = xgb_results_df.iloc[0]
print("\nBest params:")
print("Best Parameters:")
print(best_params)

best_lr = best_params['learning_rate']
if best_params['max_depth']:
    best_depth = int(best_params['max_depth'])
else:
    best_depth = None
best_boost_round = int(best_params['n_boost_round'])
best_min_child_weight = int(best_params['min_child_weight'])

# Final XGBoost parameters
final_xgb_params = {
    'eta': best_lr,
    'max_depth': best_depth,
    'min_child_weight': best_min_child_weight,
    'objective': 'multi:softprob',
    'num_class': y_train.nunique(),
    'eval_metric': 'mlogloss',
    'seed': 42,
    'verbosity': 0,
}

dtrain_full = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test)

final_xgb = xgb.train(
    params=final_xgb_params,
    dtrain=dtrain_full,
    num_boost_round=int(best_boost_round),
    verbose_eval=False
)

# Predict
y_test_pred = np.argmax(final_xgb.predict(dtest), axis=1)

print("\n=== XGB Test Performance (ECFP4) ===")
print(f"XGB Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
print(f"XGB Macro F1 : {f1_score(y_test, y_test_pred, average='macro'):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=le.classes_))

# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%



