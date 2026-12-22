# Fine-Grained Emotion Detection Using NLP

**Student:** Ariba Latif  
**Registration No.:** FA24-BBD-095

This project classifies English sentences into 20 emotion categories using NLP preprocessing, TF-IDF features and machine-learning classifiers. It also demonstrates Bag of Words, POS tagging, Named Entity Recognition (NER), evaluation and a Streamlit interface.

## Dataset
Dataset: `emotion_dataset_v5_clean.csv`  
Download URL:
https://huggingface.co/datasets/shreyaspullehf/emotion-dataset-20-emotions/resolve/main/emotion_dataset_v5_clean.csv

The project expects a CSV containing a text column (`sentence`) and a target column (`emotion`). `download_data.py` downloads the CSV automatically. If the source changes, put the downloaded CSV in this folder and run the training script again.

**Dataset note:** The selected 20-emotion dataset is synthetically generated. State this clearly in your report and presentation; do not describe its sentences as real-world user posts.

## Setup (Windows / VS Code)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_data.py
python train_model.py
streamlit run app.py
```

On macOS/Linux, activate with:
```bash
source .venv/bin/activate
```

The first run may need internet access to download the dataset and NLTK language resources.

## Files
- `practical_nlp.ipynb`: complete practical tasks in notebook form.
- `preprocessing.py`: preprocessing pipeline.
- `linguistic_analysis.py`: POS tagging and NER demonstration.
- `train_model.py`: train/compare models and save best pipeline + evaluation outputs.
- `app.py`: Streamlit application for new text predictions.
- `download_data.py`: dataset downloader and column validation.
- `outputs/`: generated metrics and confusion matrix after training.
- `models/`: trained model files after training.

## Important
Run `train_model.py` before launching `app.py`. The model and output charts are created by training; they are not fabricated or pre-filled.
