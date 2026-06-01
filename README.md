# Semantic_Sentence_Similarity_Detection_using_Fine_Tuned_BERT
# Fine-tuning BERT for Paraphrase Detection (MRPC Dataset)

This project demonstrates the process of fine-tuning a pre-trained BERT (Bidirectional Encoder Representations from Transformers) model for the Microsoft Research Paraphrase Corpus (MRPC) task. The goal of the MRPC task is to determine whether two sentences are semantic paraphrases (i.e., they have the same meaning).

## Project Overview

The notebook guides you through the following steps:

1.  **Environment Setup**: Installation of specific, compatible versions of essential libraries such as `datasets`, `huggingface_hub`, `transformers`, `accelerate`, `evaluate`, `tokenizers`, and `pyarrow` to ensure a stable working environment.
2.  **Data Preparation**: Loading the `glue` dataset (specifically the MRPC subset), initializing a `bert-base-uncased` tokenizer, tokenizing the dataset, and preparing it for model input, including handling column transformations and setting the data format to "torch."
3.  **Model and DataLoader Setup**: Setting up `AutoModelForSequenceClassification` for a 2-label classification task (paraphrase or not) and creating `DataLoader` objects for efficient batch processing during training and evaluation.
4.  **Training Configuration**: Defining the optimizer (`AdamW`), number of training epochs, and a linear learning rate scheduler.
5.  **Training Loop**: Implementation and detailed explanation of the training process, where the BERT model learns to identify paraphrases based on the MRPC dataset.
6.  **Evaluation Loop**: Implementation and detailed explanation of the evaluation process, measuring the model's performance on unseen validation data using metrics like accuracy and F1 score.
7.  **Inference**: Demonstrating how to use the fine-tuned model to predict whether a new pair of sentences are paraphrases.

## Key Learnings & Features

*   **Hugging Face Transformers**: Practical application of the `transformers` library for loading pre-trained models and tokenizers.
*   **Dataset Handling**: Utilizing the `datasets` library for efficient data loading, processing, and batching.
*   **PyTorch Integration**: Seamless integration with PyTorch for model training and device management (CPU/GPU).
*   **Troubleshooting**: Addresses common issues encountered during deep learning model development, such as library incompatibility (`numpy` version fix) and runtime restarts.
*   **Detailed Explanations**: The notebook includes extensive markdown cells explaining the core concepts behind the training and evaluation loops, gradient computation, and model inference.

## How to Use

1.  **Open in Google Colab**: Click the "Open in Colab" badge (if provided, or manually upload the `.ipynb` file).
2.  **Runtime Setup**: Ensure your Colab runtime is set to GPU (Runtime -> Change runtime type -> T4 GPU).
3.  **Run All Cells**: Execute all cells in the notebook sequentially.

## Dependencies

This project relies on the following key libraries:

*   `datasets==2.16.1`
*   `huggingface_hub==0.19.4`
*   `transformers==4.36.2`
*   `accelerate==0.25.0`
*   `evaluate==0.4.1`
*   `tokenizers==0.15.2`
*   `pyarrow==24.0.0`
*   `numpy==1.26.4` (downgraded to avoid compatibility issues)

*Note: During initial setup, conflicting packages are uninstalled, and specific versions are reinstalled to ensure compatibility and stability.*
