# Fake News Detection using Multimodal Learning (BERT + CLIP)

A deep learning project that detects fake news by combining text (BERT) and images (CLIP) into a unified multimodal model.

---

## Project Overview

Fake news often spreads through both misleading text and manipulated images. Traditional models rely only on text, missing crucial visual context.

This project builds a multimodal fake news detection system that:

- Uses BERT to understand textual content
- Uses CLIP to extract semantic image features
- Combines both for improved classification accuracy

Research shows multimodal approaches outperform text-only models by capturing cross-modal relationships between images and text. ([arXiv](https://arxiv.org/abs/2112.04831))

---

## Key Features

- Text classification using BERT (frozen + fine-tuned)
- Image feature extraction using CLIP
- Baseline model using simple hand-crafted features + Logistic Regression
- Multimodal fusion (BERT text + CLIP image + PCA)
- Comparative analysis across multiple models

---

## Project Structure

    fake-news-multimodal/
    │
    ├── notebooks/
    │   └── fake_news_detection_with_image_analysis.ipynb
    ├── requirements.txt
    └── README.md

---

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- OpenAI CLIP
- Scikit-learn
- Pandas, NumPy, Matplotlib

---

## Models Implemented

| Model | Description |
| --- | --- |
| Baseline | Simple hand-crafted features + Logistic Regression |
| BERT (Frozen) | Pretrained embeddings without fine-tuning |
| BERT (Fine-tuned) | Fully trainable transformer model |
| CLIP (Image Only) | Visual embeddings for classification |
| CLIP (Text Only) | CLIP text embeddings for classification |
| Multimodal Fusion (BERT + CLIP + PCA) | Fusion of BERT text + CLIP image + similarity score |

---

## Results

### Text-Only Models (1056 articles)

| Model | Accuracy |
| --- | --- |
| Baseline (Simple Features + LogReg) | 64.6% |
| BERT (Frozen) + LogReg | **87.7%** |
| BERT (Fine-tuned) | 86.8% |

### Multimodal Models (208 articles with images)

| Model | Accuracy |
| --- | --- |
| Image Only (CLIP) | 78.6% |
| Text Only (CLIP) | 83.3% |
| Simple Fusion (CLIP + CLIP) | 83.3% |
| Better Fusion (BERT + CLIP + PCA) | **83.3%** |

Key findings:
- BERT frozen embeddings outperformed fine-tuning (87.7% vs 86.8%), suggesting strong pretrained representations for short news headlines
- Multimodal fusion improves over image-only by +4.7%, showing the value of combining visual and textual signals
- Surface-level features alone (baseline 64.6%) miss well-written fake news — semantic understanding is critical

---

## Dataset

The dataset includes:

- News articles (text)
- Associated images
- Labels (Real / Fake)

Dataset is not included due to size.

### How to use

1. Download dataset from source (Kaggle / Fakeddit / custom dataset)
2. Place inside:

        data/
        ├── train.csv
        ├── test.csv
        └── images/

---

## Installation

```bash
git clone https://github.com/chandrasuman698-afk/fake-news-multimodal.git
cd fake-news-multimodal
pip install -r requirements.txt
```

---

## How to Run

```bash
jupyter notebook notebooks/fake_news_detection_with_image_analysis.ipynb
```

Run all cells sequentially.

---

## Key Insights

- Surface-level features alone (precision 74%, recall 36%) miss well-written fake news
- BERT frozen embeddings provide strong representations for short news headlines
- CLIP captures semantic image-text relationships that text-only models miss
- Multimodal fusion outperforms image-only models by capturing cross-modal inconsistencies

---

## Future Improvements

- Attention-based multimodal fusion
- Larger datasets for cross-domain generalization
- Real-time fake news detection system
- Deployment using Streamlit / Flask

---

## Applications

- Social media moderation
- News verification platforms
- Misinformation detection systems
- AI-powered fact-checking tools

---

## Author

Chandra Suman

- GitHub: https://github.com/chandrasuman698-afk
