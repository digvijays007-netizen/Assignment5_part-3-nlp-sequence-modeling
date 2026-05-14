# Part 3: NLP and Sequence Modeling Mini Project

## Dataset source
Shared Google Drive folder: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

Raw dataset files are intentionally not included in this repository. Place `customer_support_text_classification.csv` in a local `data/` folder before running the notebook.

## Dataset understanding
- Records: 1500
- Target label: `sentiment_label`
- Labels/classes: negative, neutral, positive
- Average text length: 12.72 words
- Class distribution:

| label    |   count |
|:---------|--------:|
| neutral  |     524 |
| negative |     497 |
| positive |     479 |

## Preprocessing
The text is lowercased, cleaned by removing unnecessary symbols, tokenized by the vectorizer, and transformed into numerical TF-IDF features.

## Why vectorization is needed
Machine learning models cannot directly understand raw text. Text must be converted into numbers so the model can calculate weights, distances, probabilities, and loss values.

## Baseline model
A Logistic Regression classifier with TF-IDF features was used as the baseline.

## Results
The evaluation report is saved in `results/model_evaluation.csv`, and the confusion matrix is saved in `results/model_evaluation.png`. Sample predictions are in `results/sample_predictions.txt`.

## Sequence model architecture
A sequence model can process input as ordered token IDs:
1. Input sequence: padded token IDs from each message.
2. Embedding layer: maps each token ID to a dense vector.
3. LSTM/GRU layer: reads the sequence and keeps contextual memory.
4. Dense output layer: predicts the sentiment/support class.
5. Loss: sparse categorical cross-entropy.
6. Metric: accuracy and macro F1-score.

## Attention and transformer reflection
RNNs process text step by step, so information from early words can fade in long sentences. LSTMs improve this with gates that decide what to remember and forget. Attention lets a model focus directly on the most relevant tokens instead of relying only on a compressed hidden state. Transformers use attention at scale, making them powerful for modern NLP and Generative AI because they learn context efficiently and support parallel training.
