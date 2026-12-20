# Fake Product Review Detection

A compact educational Machine Learning project that classifies product review text as `fake` or `genuine`.

## Files

- `app.py` — Streamlit interface, training, evaluation, and prediction.
- `review_dataset.csv` — small demonstration dataset.
- `requirements.txt` — Python dependencies.
- `README.md` — setup and usage instructions.
- `.gitignore` — ignores Python cache and local environment files.

## Run on Windows (CMD / PowerShell)

Open the project folder in VS Code terminal and run:

```bash
py -m venv .venv
```

Activate the environment:

**CMD**
```bat
.venv\Scripts\activate.bat
```

**PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies and start:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app should open in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## How it works

1. Reads labelled review text from `review_dataset.csv`.
2. Splits the dataset into training and test sets.
3. Converts text into TF-IDF features (unigrams and bigrams).
4. Trains a Logistic Regression classifier.
5. Displays accuracy, precision, recall, F1-score, and a confusion matrix.
6. Predicts one review or analyzes an uploaded CSV.

## Dataset format

The training CSV must have exactly these required columns:

```csv
review,label
"The package arrived late but works as described.",genuine
"Best product ever!!! Buy now!!!",fake
```

Labels must be `fake` or `genuine` (case-insensitive). Include both labels.

For bulk prediction, upload a CSV with a `review` column.

## Important limitation

The included CSV is a **small hand-written demonstration dataset**, not a validated real-world dataset. It is provided so the app runs immediately and demonstrates the complete workflow. Its scores are not meaningful evidence of real-world performance, and predictions must not be treated as proof that a review is fake. For a serious project, replace it with a sufficiently large, representative, properly labelled public dataset and evaluate on data from a separate source or time period.
