# Research Alignment

This project was created to demonstrate how a machine learning background can be connected to cybersecurity research.

## Alignment with Cybersecurity Research

### Malware Analysis
The project uses behavior-inspired features such as file entropy, executable downloads, registry modifications, suspicious DNS queries, and outbound connections. These are common types of signals used in malware behavior analysis.

### Explainable AI
The project includes an XAI module that ranks features by their contribution to suspicious activity detection. This makes the model more interpretable and supports explainable decision-making.

### Digital Forensics
The pipeline models security-event traces such as failed logins, process activity, file writes, registry modifications, and network behavior. These are similar to the types of evidence analyzed in digital forensic investigations.

### Applied Deep Learning / Applied Machine Learning
The model uses a neural-network classifier and follows an end-to-end applied ML workflow: data generation, preprocessing, model training, evaluation, and interpretability.

## Future Research Directions

- Replace synthetic data with real intrusion detection datasets.
- Use graph neural networks for process/network graphs.
- Apply SHAP, LIME, or Integrated Gradients for deeper explainability.
- Study adversarial robustness of malware or intrusion detection systems.
- Combine temporal sequence models with forensic event timelines.
