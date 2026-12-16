# AOP-DBMG

AOP-DBMG predicts antioxidant peptide annotations using sequence context, fixed residue-level chemical graphs, and modulated gated fusion.

## Usage

Install dependencies in an isolated Python 3.10 environment, then run from the AOP-DBMG directory:

```bash
python -m pip install -r requirements.txt
python train.py
python test.py
python predict.py
```

No additional command-line arguments are required. Edit `settings.py` to select full-data training or fixed cross-validation, the training dataset, the checkpoint, and the custom input CSV. Training initializes fresh weights without accessing external labels. Existing training outputs are protected from replacement, and the bundled model remains unchanged.

## Files

- `src/`: model, data processing, graph inputs, and metric utilities.
- `data/local/`: four training datasets and the manuscript External set, containing 140 peptides with 74 positive and 66 negative annotations. Fixed fold memberships are supplied as CSV files.
- `data/files.csv`: checksums for verifying the data files.
- `data/predict_input.csv`: custom peptide sequences for prediction.
- `model/combined.pth`: the supplied model trained on the complete Combined dataset.
- `predictions/external_predictions.csv`: the formal per-sequence external prediction results.
- `outputs/external/`: newly computed external predictions and evaluation metrics.
- `outputs/predictions.csv`: custom sequence prediction results.

## Evaluation

The classification threshold is 0.5. AP is calculated using `average_precision_score`. Negative annotations include putative controls, and external data are not used for model selection. Third-party datasets retain their source attribution and applicable rights.
