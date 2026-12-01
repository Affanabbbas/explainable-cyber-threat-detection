# Explainable Cyber Threat Detection on UNSW-NB15

A defensive ML pipeline for network intrusion detection: an MLP classifier trained on the official UNSW-NB15 train/test partition, with permutation-importance explanations.

> **Dataset note:** UNSW-NB15 (Moustafa and Slay) was built in a cyber-range lab from a mix of realistic normal traffic and *synthetically generated* attack behaviour. It is a public benchmark, not production traffic.

## Results (official partition, single run, seed 42)

| Metric | Value |
|---|---:|
| Accuracy | 0.8613 |
| Precision | 0.8124 |
| Recall | 0.9727 |
| F1-score | 0.8854 |
| ROC-AUC | 0.9755 |

Train: 175,341 rows (68.1% attack). Test: 82,332 rows (55.1% attack). The class balance differs between splits, and the model over-predicts attacks at the 0.5 threshold (high recall, lower precision).

## Explainability: permutation importance (F1 drop, top 10)

| Feature | Mean importance |
|---|---:|
| sttl | 0.0361 |
| dttl | 0.0356 |
| service | 0.0235 |
| ct_state_ttl | 0.0232 |
| synack | 0.0184 |
| state | 0.0183 |
| ct_dst_src_ltm | 0.0176 |
| ct_srv_src | 0.0129 |
| ct_srv_dst | 0.0125 |
| dmean | 0.0115 |

Computed on 20,000 test rows, 5 repeats. Figures are in `results/figures/`.

## Limitations (please read)

- Single seed and a single model; no baseline comparison yet.
- The top features are TTL-related. They may reflect how the testbed generated traffic rather than genuine attack behaviour, so these importances show what the model uses, not what is causally malicious. An ablation without the TTL features has not been run yet.
- Permutation importance splits credit among correlated features, so the ranking is not stable evidence on its own.
- The 0.5 decision threshold was not tuned.

## How to run

```bash
pip install -r requirements.txt
mkdir -p data/unsw   # place the two UNSW-NB15 CSV files here
python src/train_unsw_nb15.py --train data/unsw/<175,341-row file>.csv --test data/unsw/<82,332-row file>.csv
```

Download: https://research.unsw.edu.au/projects/unsw-nb15-dataset. Mirrors name the files inconsistently, so check row counts: train must have 175,341 rows and test 82,332. The script prints both counts at start. It drops `id` and `attack_cat` (the latter would leak the label).

## Planned next steps

- TTL-feature ablation and multi-seed runs with confidence intervals.
- Baselines (logistic regression, random forest) and threshold tuning.
- Integrated Gradients and an explanation-faithfulness test.

## Citation

Moustafa, N. and Slay, J. "UNSW-NB15: a comprehensive data set for network intrusion detection systems." MilCIS, IEEE, 2015.
Moustafa, N. and Slay, J. "The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set." Information Security Journal: A Global Perspective, 2016.

## Safe-use statement

Defensive research and education only. No malware samples or offensive tooling.

## Author

M. Affan Abbas, Machine Learning Engineer & Researcher
