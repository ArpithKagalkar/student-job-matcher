# Student Job Matcher

Semantic search and ranking pipeline for matching student profiles to job postings.

The project compares text-retrieval and learning-based ranking approaches for student-job eligibility matching. It was developed as a Data Science with Python project and includes preprocessing, vectorization, clustering, eligibility scoring, retrieval evaluation, and a small desktop retrieval UI.

## Project Website

Read the full project walkthrough here: [DSWP5 Website](https://inalamier.github.io/DSWP5website/)

## Screenshots

### Retrieval Interface

![Student job matcher retrieval interface](img/image.png)

### Preprocessing Pipeline

![Text preprocessing and feature engineering pipeline](img/preprocessing%20pipeline.png)

### Evaluation Summary

![Evaluation summary](img/overall_macro_precision_grouped.png)

## What It Does

- Cleans and prepares job-posting text for downstream retrieval.
- Builds semantic representations with TF-IDF/SVD, Word2Vec, BERT-style embeddings, and combined feature vectors.
- Scores job matches using similarity search and domain-aware eligibility features.
- Evaluates retrieval quality with Top-K precision/recall, per-student metrics, stability checks, and significance tests.
- Explores supervised and semi-supervised ranking/classification with SVM and self-training S3VM variants.

## Project Structure

- `preprocessing/` - text cleaning, feature engineering, and vocabulary utilities.
- `vectorization/` - TF-IDF, Word2Vec, BERT, combined vectors, and dimensionality reduction.
- `similarities/` - cosine and distance-based similarity strategies.
- `eligibility/` - domain-aware scoring logic for job-fit matching.
- `classification/` - supervised and semi-supervised classification models.
- `evaluation/` - retrieval metrics, run specifications, and stability evaluation.
- `custom_clustering/` and `validation/` - clustering experiments and validation utilities.
- `retrieval_app.py` - PyQt-based local retrieval interface.
- `DSWP_Group_5.ipynb` / `DSWP_Group_5.pdf` - project notebook and report.

## Data Note

Large scraped job exports and generated feature tables are excluded from the public repository with `.gitignore`. Keep the original CSV files locally when rerunning the full pipeline.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Some experiments use larger embedding models and may require additional downloads at runtime.

## Run

```bash
python main4.py
```

For the retrieval UI:

```bash
python retrieval_app.py
```

## Core Skills Demonstrated

Python, NLP preprocessing, semantic search, embeddings, ranking, Top-K evaluation, semi-supervised learning, clustering, model comparison, and applied retrieval-system design.
