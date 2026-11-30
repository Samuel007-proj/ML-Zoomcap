import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_file = os.path.join(BASE_DIR, 'RF_FPs_Model.bin')

fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

with open(model_file, 'rb') as f:
    le, final_rf = pickle.load(f)

THERAPEUTIC_CLASSES = {
    'Oncology': [
        'ABL1', 'ALK', 'BRAF', 'BTK', 'CDK4', 'EGFR', 'ERBB2',
        'FGFR1', 'KIT', 'KRAS', 'MET', 'PARP1', 'PIK3CA', 'RET'
    ],
    'Neurodegenerative': ['ACHE', 'BACE1', 'LRRK2', 'MAPT'],
    'Autoimmune': ['JAK1', 'JAK2', 'TNF', 'TYK2'],
    'Infectious': ['CCR5', 'CXCR4', 'DHODH'],
    'Metabolic': ['DPP4', 'GLP1R', 'HMGCR', 'PCSK9'],
}

GENE_TO_CLASS = {
    gene: t_class
    for t_class, genes in THERAPEUTIC_CLASSES.items()
    for gene in genes
}

app = Flask('gene_pred', template_folder=os.path.join(BASE_DIR, 'templates'))


@app.route('/', methods=['GET'])
def home():
    active_set = set(le.classes_.tolist())

    grouped_genes = {}
    for t_class, genes in THERAPEUTIC_CLASSES.items():
        present = sorted(g for g in genes if g in active_set)
        if present:
            grouped_genes[t_class] = present

    unmapped = sorted(g for g in active_set if g not in GENE_TO_CLASS)
    if unmapped:
        grouped_genes['Other'] = unmapped

    return render_template(
        'index.html',
        n_classes=len(active_set),
        grouped_genes=grouped_genes,
        gene_to_class=GENE_TO_CLASS,
    )


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json(silent=True)

    if isinstance(payload, dict) and 'smiles' in payload:
        payload = payload['smiles']
    if isinstance(payload, str):
        smiles_input = [payload]
    elif isinstance(payload, list):
        smiles_input = payload
    else:
        return jsonify({'error': 'Request JSON must be a SMILES string or list of SMILES.'}), 400

    valid_idx = []
    fps = []

    for i, smi in enumerate(smiles_input):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            valid_idx.append(i)
            fps.append(fp.GetCountFingerprintAsNumPy(mol))

    if not fps:
        return jsonify({'error': 'No valid SMILES provided.'}), 400

    X = np.vstack(fps).astype(np.float32)
    probs = final_rf.predict_proba(X)

    k = 5
    top_k_idx = np.argsort(probs, axis=1)[:, ::-1][:, :k]

    top_k_genes = le.inverse_transform(
        final_rf.classes_[top_k_idx.ravel()]
    ).reshape(top_k_idx.shape)

    top_k_probs = np.take_along_axis(probs, top_k_idx, axis=1)

    results = []
    for row_i, orig_i in enumerate(valid_idx):
        entry = {'smiles': smiles_input[orig_i]}
        for r in range(k):
            entry[f'top{r+1}_gene'] = str(top_k_genes[row_i, r])
            entry[f'top{r+1}_prob'] = round(float(top_k_probs[row_i, r]), 4)
        results.append(entry)

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)