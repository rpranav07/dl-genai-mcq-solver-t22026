# Smart MCQ Solver Challenge - DL & GenAI Project

## Student Details

- Name: Pranav Kumar
- Roll No: 23f2004524
- Term: T2 2026
- Course: Deep Learning & Generative AI Project

## Project Overview

This project aims to build an intelligent multiple choice question answering system. Each question contains a prompt and five answer options labeled A, B, C, D, and E.

The task is to predict the top three most likely correct options in ranked order.

## Competition

- Platform: Kaggle
- Task: Multiple Choice Question Answer Ranking
- Evaluation Metric: Mean Average Precision at 3 (MAP@3)

## Dataset Description

The dataset contains MCQ-style questions with the following columns:

- `id`: Unique identifier for each question
- `prompt`: Question text
- `A`, `B`, `C`, `D`, `E`: Five answer options
- `answer`: Correct answer label in the training data

The test dataset contains the same columns except the `answer` column.

## Planned Models

This project will include at least three unique models:

1. Scratch lexical similarity model
2. TF-IDF based ranking model
3. Pretrained transformer or sentence embedding based model

## Tools Used

- Python
- Kaggle
- GitHub
- Weights & Biases
- Hugging Face
- scikit-learn
- PyTorch / Transformers

## Repository Structure

```text
dl-genai-mcq-solver-t22026/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
├── notebooks/
├── scripts/
├── models/
├── reports/
└── submissions/
