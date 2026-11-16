import pickle
from itertools import product

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm


# 1. Load Data
chembl_df = pd.read_csv('activities_dedup.csv')


# 2. The Cleaning Exercise
# Removing invalid Molecules
def check_mol(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return pd.Series([False, False, None])

    # converting to RDkit Mol obj to validate the SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return pd.Series([False, False, None])

    # we do not want salts, just the single molecule
    has_salt = '.' in smiles

    # back to verified smiles if not salt
    canon = Chem.MolToSmiles(mol, isomericSmiles=False)
    return pd.Series([True, not has_salt, canon])


checks = chembl_df['canonical_smiles'].apply(check_mol)
checks.columns = ['valid_mol', 'single_component', 'flat_smiles']
df_clean = pd.concat([chembl_df, checks], axis=1)

print("Invalid SMILES:", (~df_clean['valid_mol']).sum())
print("Multi-component (salts/mixtures):", (~df_clean['single_component']).sum())

df_clean = df_clean[df_clean['valid_mol'] & df_clean['single_component']].copy()
print("After Step 1 (RDKit validity & single-component):", df_clean.shape)


# Keeping only active molecules (active == 1)
active_audit = df_clean.groupby('gene')['active'].agg(
    total='count',
    n_active='sum',
    active_rate='mean'
)
print(active_audit.sort_values('active_rate', ascending=False))

df_clean = df_clean[df_clean['active'] == 1].copy()
print("Only Active molecules (active == 1):", df_clean.shape)


# Removing giant molecules (MW > 800)
mw_outliers = df_clean[df_clean['mw'] > 800]
print("MW outliers (greater than 800) by genes:\n", mw_outliers['gene'].value_counts())

df_clean = df_clean[df_clean['mw'] <= 800].copy()
print("After removing the giant molecules:", df_clean.shape)


# Removing exact duplicates by (molecule, gene) pairs, keeping highest pIC50
dup_within_gene = df_clean.duplicated(subset=['flat_smiles', 'gene']).sum()
print("duplicates within same gene:", dup_within_gene)

df_clean = df_clean.sort_values('pIC50', ascending=False).drop_duplicates(
    subset=['flat_smiles', 'gene']
)
print("After drop duplicates:", df_clean.shape)


# Checking multi-target ligands and scaffold support per gene
genes_per_mol = df_clean.groupby('flat_smiles')['gene'].nunique()
print("Number of active genes per unique molecule:\n", genes_per_mol.value_counts())

support = df_clean.groupby('gene').agg(
    n_compounds=('flat_smiles', 'count'),
    n_scaffolds=('scaffold', 'nunique')
).sort_values('n_scaffolds')
print("\nLowest-support genes:\n", support)


# Dropping low-support genes 'PCSK9', 'GLP1R'
df_clean = df_clean[~df_clean['gene'].isin(['PCSK9', 'GLP1R'])].reset_index(drop=True).copy()
print("After dropping genes 'PCSK9', 'GLP1R':", df_clean.shape)

print("\nFinal clean dataset:", df_clean.shape)
print("Unique genes:", df_clean['gene'].nunique())
print("Unique molecules:", df_clean['flat_smiles'].nunique())
print("Unique scaffolds:", df_clean['scaffold'].nunique())

df_clean.to_csv('activities_clean.csv', index=False)


# 3. Gen the ECFP4 fingerprints (2048 bits)
fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def get_count_ecfp4(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return fp.GetCountFingerprintAsNumPy(mol)
    else:
        return np.zeros(2048, dtype=np.uint32)


df_clean['count_ecfp4'] = df_clean['canonical_smiles'].apply(get_count_ecfp4)
print("Dead fingerprints:", (df_clean['count_ecfp4'].apply(np.sum) == 0).sum())


# 4. Modelling Setup & Split
X = np.vstack(df_clean['count_ecfp4'].values).astype(np.float32)
y = df_clean['gene'].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

groups = df_clean['scaffold']

print("X shape:", X.shape)
print("Number of classes:", len(le.classes_))

outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(outer_cv.split(X, y_encoded, groups=groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
groups_train = groups.iloc[train_idx].reset_index(drop=True)

print("Train size:", len(X_train))
print("Test size :", len(X_test))


# 5. Random Forest Tuning & Training
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)

rf_param_grid = list(product(
    [10, 20, 30, None],   # depth
    [1, 3, 5],            # min leaf
    [50, 100, 200, 300]   # n
))

rf_results = []
for max_depth, min_samples_leaf, n in tqdm(rf_param_grid, desc="Tuning and CV a RF model"):
    fold_f1 = []
    fold_acc = []

    for train_idx, val_idx in cv.split(X_train, y_train, groups=groups_train):
        X_tr = X_train[train_idx]
        X_va = X_train[val_idx]
        y_tr = y_train[train_idx]
        y_va = y_train[val_idx]

        model = RandomForestClassifier(
            n_estimators=n,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight='balanced',
            max_features='sqrt',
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

rf_results_df = pd.DataFrame(rf_results).sort_values('mean_f1_macro', ascending=False)
print(rf_results_df.head(10))

rf_results_df = rf_results_df.replace({np.nan: None})
best_params = rf_results_df.iloc[0]

if best_params['max_depth']:
    best_depth = int(best_params['max_depth'])
else:
    best_depth = None

best_leaf = int(best_params['min_samples_leaf'])
best_n = int(best_params['n'])

print(f"Best params:\n{best_params}")

final_rf = RandomForestClassifier(
    n_estimators=best_n,
    max_depth=best_depth,
    min_samples_leaf=best_leaf,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
final_rf.fit(X_train, y_train)


# 6. Testing & Saving Random Forest Model
y_pred = final_rf.predict(X_test)

rf_f1_macro = f1_score(y_test, y_pred, average='macro')
rf_acc = accuracy_score(y_test, y_pred)
print(f"RF f1_macro: {rf_f1_macro}")
print(f"RF Accuracy: {rf_acc}")

with open('RF_FPs_Model.bin', 'wb') as f:
    pickle.dump((le, final_rf), f)

print("Saved model to RF_FPs_Model.bin")