# Explainable Cyber Threat Detection using Machine Learning and XAI

A GitHub-ready defensive cybersecurity project that demonstrates how machine learning and explainable AI can be used for cyber-threat detection from security-event features.

This project is designed to align with research directions such as:

- Malware analysis
- Explainable AI
- Digital forensics
- Applied deep learning / applied machine learning
- Anomaly and threat detection

> **Important:** This repository uses a safe synthetic cybersecurity-style dataset for demonstration. It does not contain malware samples, exploit code, or offensive security tooling. The results are demo results and should not be interpreted as production malware-detection performance.

---

## Project Overview

The project builds a cyber-threat detection pipeline using tabular security-event features such as failed logins, suspicious DNS queries, file entropy, registry modifications, outbound connections, and privilege events. A neural-network classifier is trained to distinguish benign from suspicious activity, followed by explainability analysis to identify which features contributed most to the model decisions.

The main goal is to show the connection between **applied machine learning**, **explainable AI**, and **security-sensitive applications**.

---

## Repository Structure

```text
explainable-cyber-threat-detection/
├── data/
│   └── sample_security_events.csv
├── docs/
│   ├── CV_PROJECT_DESCRIPTION.md
│   └── RESEARCH_ALIGNMENT.md
├── notebooks/
│   └── README.md
├── results/
│   ├── classification_report.txt
│   ├── metrics.json
│   ├── xai_feature_importance.csv
│   └── figures/
│       ├── confusion_matrix.png
│       ├── precision_recall_curve.png
│       ├── roc_curve.png
│       ├── training_loss.png
│       └── xai_feature_importance.png
├── src/
│   ├── generate_synthetic_security_data.py
│   └── train_xai_model.py
├── .gitignore
├── LICENSE
├── PROJECT_SUMMARY.md
├── README.md
└── requirements.txt
```

---

## Demo Results

The included demo run uses a safe synthetic dataset with 5,000 security-event records and 14 features.

| Metric | Value |
|---|---:|
| Accuracy | 0.9552 |
| Precision | 0.9641 |
| Recall | 0.9077 |
| F1-score | 0.9350 |
| ROC-AUC | 0.9548 |

---

## Visual Results

### Confusion Matrix

![Confusion Matrix](results/figures/confusion_matrix.png)

### ROC Curve

![ROC Curve](results/figures/roc_curve.png)

### Precision-Recall Curve

![Precision-Recall Curve](results/figures/precision_recall_curve.png)

### XAI Feature Importance

![XAI Feature Importance](results/figures/xai_feature_importance.png)

### Training Loss

![Training Loss](results/figures/training_loss.png)

---

## Methodology

1. Generate or load cybersecurity-style event data.
2. Train a neural-network classifier for benign vs suspicious activity.
3. Evaluate using accuracy, precision, recall, F1-score, and ROC-AUC.
4. Apply model-agnostic explainability using permutation importance.
5. Identify security-event features that contribute most to suspicious activity detection.

---

## Features Used

The demo dataset includes the following security-inspired features:

- Flow duration
- Packet count
- Byte rate
- Failed logins
- Suspicious DNS queries
- File entropy
- Process count
- File write count
- Registry modifications
- Outbound connections
- Unique destination IPs
- Port scan score
- Privilege events
- Executable downloads

These features are inspired by common signals used in intrusion detection, malware behavior analysis, and digital forensic investigation.

---

## How to Run

```bash
pip install -r requirements.txt
python src/generate_synthetic_security_data.py
python src/train_xai_model.py
```

All outputs will be saved in the `results/` folder.

---

## Research Relevance

This project shows how an applied ML pipeline can be extended toward cybersecurity research by combining:

- Threat detection
- Anomaly detection
- Explainable AI
- Security-event modeling
- Reliable decision support

Possible research extensions include:

- Replacing the synthetic dataset with CICIDS2017, CICIDS2018, UNSW-NB15, or EMBER-style features
- Comparing MLP, CNN, Transformer, and graph-based models
- Adding SHAP, LIME, or Integrated Gradients
- Studying adversarial robustness of threat detection models
- Applying graph neural networks to process-level or network-flow graphs

---

## Safe-Use Statement

This repository is intended only for defensive cybersecurity research and education. It does not include malware samples or instructions for offensive actions.

---

## Author

**M. Affan Abbas**  
Machine Learning Engineer & Researcher  
Research interests: Explainable AI, Applied Deep Learning, Anomaly Detection, Graph Neural Networks, Trustworthy AI, and AI for Security.
