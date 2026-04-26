# Customer Support Ticket Classifier and Auto-Responder

A two-stage NLP pipeline for automating customer support on social media.  
First, a DistilBERT model classifies incoming tickets by department and urgency.  
Second, GPT-2 generates a draft reply based on the classification result.

---

## Dataset

Twitter Customer Support dataset (TWCS) – 2.8 million tweets from customer support interactions.  
Only inbound customer tweets are used for classification.  
Labels are generated using keyword matching (billing, technical, delivery, account, general).

---

## Approach

### 1. Exploratory Data Analysis
- Distribution of inbound vs outbound tweets
- Tweet length distribution
- Top support accounts

### 2. Text Preprocessing
- Remove @mentions, URLs, special characters
- Lowercase and ASCII normalization

### 3. Label Engineering
- Category keywords for: billing, technical, delivery, account, general
- Urgency keywords for: high, medium, low + exclamation count

### 4. DistilBERT Fine-tuning
- Subsampled 20,000 rows (stratified by category)
- `distilbert-base-uncased` with 5 output classes
- Training: 2 epochs, batch size 32, learning rate 2e-5
- Achieves ~96% validation accuracy, ~94% macro F1

### 5. GPT-2 Response Generation
- Prompt constructed with category and urgency
- No fine-tuning – uses zero-shot generation
- Output cleaned to finish at a sentence boundary

---

## Evaluation Results

| Metric        | Score  |
|---------------|--------|
| Accuracy      | 96.5%  |
| Macro F1      | 93.8%  |
| Weighted F1   | 96.4%  |

### Per-Class F1 Scores

![Per-Class F1](./outputs/per_class_f1.png)

### Confusion Matrix

![Confusion Matrix](./outputs/confusion_matrix.png)

### Sample Predictions

| Ticket | Category | Urgency | Response (truncated) |
|--------|----------|---------|----------------------|
| my phone crashed after the latest update and now I cant log in!! | technical | high | We sincerely apologize… We understand you have a technical problem. Our team is working on a fix. |
| I was charged twice for the same order, please refund immediately | billing | high | We sincerely apologize… We understand you have a billing issue. Please share your order ID. |
| my package shows delivered but I never received it | delivery | medium | Thank you for bringing this to our attention… We understand you have a delivery concern. |

---

## Next Steps

### Improve Classification
- Collect real labeled data instead of keyword-based labels
- Experiment with larger models (RoBERTa, BART)
- Add hierarchical classification (department + sub-category)

### Enhance Response Generation with Gen AI + RAG
- Replace GPT-2 with a larger instruction-tuned model (e.g., Llama 3, Mistral)
- Build a RAG pipeline:
  - Index company-specific knowledge base (FAQs, policies, past resolutions)
  - Retrieve relevant support articles for each ticket
  - Generate responses grounded in retrieved documents
- Add fact-checking and hallucination detection

### Deployment
- Package the classifier as a FastAPI microservice
- Use streaming inference for real-time chat applications
- Store predictions and generated responses for continuous improvement

---

## How to Run

Open the Jupyter notebook `customer_support_nlp.ipynb` in Google Colab with a GPU runtime.  
All dependencies are installed inside the notebook.  
Training the DistilBERT model takes about 15 minutes on a T4 GPU.

Outputs (models, plots, metrics, predictions) are saved to the `outputs/` folder.

---

## Requirements

- Python 3.10+
- torch, transformers, sklearn, pandas, numpy, matplotlib, seaborn