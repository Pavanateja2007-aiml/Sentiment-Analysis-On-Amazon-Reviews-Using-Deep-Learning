# Amazon Reviews Sentiment Analysis Using Deep Learning

A comparative sentiment-classification project evaluating six deep learning architectures on Amazon customer reviews. The repository contains separate model experiments and their saved evaluation artifacts.

## Models

| No. | Architecture | Experiment |
|---:|---|---|
| 1 | Convolutional Neural Network (CNN) | [Results](results/01_cnn/) |
| 2 | Long Short-Term Memory (LSTM) | [Results](results/02_lstm/) |
| 3 | Gated Recurrent Unit (GRU) | [Results](results/03_gru/) |
| 4 | CNN–LSTM | [Results](results/04_cnn_lstm/) |
| 5 | CNN–LSTM with Attention | [Results](results/05_cnn_lstm_attention/) |
| 6 | DistilBERT | [Results](results/06_distilbert/) |

## Repository Structure

```text
.
├── Code/
│   ├── 01_cnn.py
│   ├── 02_lstm.py
│   ├── 03_gru.py
│   ├── 04_cnn_lstm.py
│   ├── 05_cnn_lstm_attention.py
│   └── 06_distilbert.py
└── results/
    ├── 01_cnn/
    ├── 02_lstm/
    ├── 03_gru/
    ├── 04_cnn_lstm/
    ├── 05_cnn_lstm_attention/
    └── 06_distilbert/
```

Each experiment's results folder contains its `metrics.json`, prediction output, per-category accuracy, and tokenizer artifacts. DistilBERT additionally includes its model/tokenizer configuration files.

## Model Performance

The following values were read from each model's committed `results/<model>/metrics.json` file. Metrics are reported as percentages.

| Model | Test samples | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| CNN | 18,219 | 94.48% | 95.84% | 97.39% | 96.61% |
| LSTM | 18,219 | 94.29% | 95.55% | 97.46% | 96.50% |
| GRU | 18,219 | 94.60% | 96.43% | 96.91% | 96.67% |
| CNN–LSTM | 18,219 | 80.74% | 80.74% | 100.00% | 89.34% |
| CNN–LSTM + Attention | 18,219 | 94.59% | 95.63% | 97.77% | 96.69% |
| DistilBERT | 4,541 | 94.82% | 95.97% | 97.76% | 96.86% |

**Highest recorded accuracy and F1-score:** DistilBERT (94.82% accuracy, 96.86% F1-score). Its evaluation used 4,541 test samples, whereas the other five experiments used 18,219. Therefore, this is the highest *recorded* score, not a strictly controlled head-to-head result; rerun all models on the same fixed test split for a fair comparison.

### Important result interpretation

The CNN–LSTM result requires investigation before drawing conclusions. Its stored confusion matrix is `[[0, 3509], [0, 14710]]`, indicating that the model predicted every test example as the positive class. This explains its 100% recall alongside only 80.74% accuracy and indicates a degenerate classifier rather than balanced performance.

The confusion matrices use the stored order `[[TN, FP], [FN, TP]]`. Check the individual experiment artifacts for complete outputs and predictions.

## Training, Validation, and Testing

The intended experimental workflow is:

1. Load and preprocess the review text and sentiment labels.
2. Split data into training, validation, and test subsets.
3. Train model parameters using the training subset.
4. Monitor validation performance for model selection and training decisions.
5. Evaluate the selected model on the held-out test subset.
6. Save evaluation metrics and predictions for reproducibility.

The comparison table above contains **test metrics** from the committed JSON files; it does not substitute validation metrics for test metrics.

## Evaluation Metrics

- **Accuracy:** proportion of correctly classified reviews.
- **Precision:** proportion of predicted positive reviews that are positive.
- **Recall:** proportion of actual positive reviews identified.
- **F1-score:** harmonic mean of precision and recall.

## Results and Reproducibility

Open the linked model result folders to review the stored metrics, prediction files, per-category accuracy, and experiment output. Results should be compared using the same data split, label mapping, preprocessing, and metric definitions.

For a rigorous research comparison, use a shared stratified test set, report validation results separately, and include training configuration, random seed, dataset/sample counts, and runtime for each architecture.

## Technologies

The experiments use deep learning and NLP techniques, including convolutional and recurrent neural networks, attention, and a transformer-based DistilBERT model. Exact package versions and execution instructions should be recorded in the project's dependency file and individual scripts.

## Research Objective

This project studies how different neural architectures learn sentiment representations from customer review text and compares their predictive performance on held-out reviews. The results also highlight the importance of error analysis and consistent evaluation protocols—not just headline accuracy.

## Author

**Pavanateja Vemuri**  
AI/ML student and research-driven developer

GitHub: [Pavanateja2007-aiml](https://github.com/Pavanateja2007-aiml)

## Disclaimer

The reported values are transcribed from the repository's currently committed result files. They are experimental outputs, not a guarantee of performance on other datasets or review distributions.
