# Indoor Air Quality Detection — Ontology + GNN
**Pipeline:** features → ontology → graph → GNN (GCN · GIN · SAT-Graph) → ŷ = PM2.5/PM10 → R²/MAE/RMSE vs y_test → AQI classification (detection)

This package contains the complete, executed project: the five notebooks, the ontology,
the trained models, every results table and figure.

## Supervisor schema → implementation
| Schema element | Where it is implemented |
|---|---|
| features (31 variables) | `notebooks/01_data_preparation.ipynb` |
| ontology | `notebooks/02_iaq_ontology.ipynb` → `ontology/iaq_onto.ttl`, `iaq_edges.csv` |
| graph (gnn) | `notebooks/03_graph_construction.ipynb` → `data/iaq_graph_dataset.npz` |
| GNN → y-graph → ŷ (PM2.5, PM10) | `notebooks/04_gnn_models.ipynb` → `models/` |
| train / test, y_test vs ŷ, R²/MAE/RMSE | `notebooks/04_gnn_models.ipynb` → `results/tables/results_metrics.csv` |
| classification → IAQ detection | `notebooks/05_aqi_detection.ipynb` → `results/tables/detection_metrics.csv` |

Proof images: `results/figures/RESULT_schema_verification.png` and `RESULT_node_degrees.png`
(PM2.5 = hub node #1, PM10 = #2 in the ontology graph).

## How to run (first time: in order 01 → 05)
```bash
pip install pandas numpy matplotlib networkx rdflib scikit-learn torch torch_geometric
jupyter notebook   # then run 01, 02, 03, 04, 05 in order
```
- Notebook 04 (training) takes ~20–30 min on a laptop CPU (SAT-Graph is the slow one,
  capped at 8 epochs — a visible parameter in the config cell).
- `04_gnn_models_executed.ipynb` is the same notebook with all outputs already embedded,
  so results can be read without retraining.
- Each notebook writes its outputs to a local folder that the next notebook reads.

## Main results (test set, +30 min horizon)
| Model | PM2.5 R² / MAE / RMSE | PM10 R² / MAE / RMSE |
|---|---|---|
| **GCN (best)** | 0.748 / 1.158 / 3.027 | 0.723 / 1.458 / 3.486 |
| GIN | 0.740 / 1.297 / 3.074 | 0.710 / 1.509 / 3.569 |
| SAT-Graph | 0.710 / 1.457 / 3.245 | 0.699 / 1.587 / 3.638 |

Per environment: laboratory R² ≈ 0.80–0.84; apartment R² ≈ 0.29–0.31 (large PM spikes —
physically harder). Detection (AQI classes computed AFTER prediction, CPCB scale):
accuracy ≈ 0.99 with macro-F1 ≈ 0.17–0.21 and ±1-class ≈ 0.998; binary Good/Poor F1 best
for GIN (0.75). Validation: GCN (0.736) > Linear Regression (0.698) ≫ Random Forest (−0.05);
shuffling the ontology edges collapses R² 0.633 → 0.037 (the graph structure matters).

## Honest notes for the thesis
1. **Class imbalance:** 99.1% of test samples are AQI "Good", so detection accuracy alone is
   flattering — report macro-F1, ±1-class and the confusion matrices alongside it.
2. **Borderline spikes:** the models under-predict small PM bumps near the 30 µg/m³ boundary
   (see `RESULT_detection_examples.png`) — a stated limitation.
3. **No-edges ablation** scores close to the full GCN: node features carry much of the signal;
   the defensible claim is "the ontology graph helps (shuffle test) and the full GNN is best",
   not "GNN ≫ MLP".
4. **AQI is PM-based** (computed from the predicted PM2.5/PM10 — the supervisor's circled
   targets). A full six-pollutant CPCB AQI would require predicting SO₂/NO₂/CO/O₃ too
   (possible extension).

## Package layout
```
notebooks/   the 5 pipeline notebooks (+ executed copy of 04)
ontology/    iaq_onto.ttl, edges, registry, detection_rules.json (AQI breakpoints)
data/        cleaned CSVs + the PyG graph dataset (so 04 can run directly)
models/      trained weights (GCN, GIN, SAT_Graph) + predictions_test.npz
results/     tables/ (all CSVs + training history) and figures/ (all PNGs + architecture SVG)
```
