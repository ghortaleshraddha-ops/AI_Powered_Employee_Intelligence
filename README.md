# AI-Powered Employee Intelligence System
Python 3.14.2 (64-bit). Educational project with synthetic data; not for real employment decisions.

## Run (Windows)
    py -3.14 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python create_dataset.py
    python eda.py
    python sql_analysis.py
    python train_model.py
    streamlit run app.py

macOS/Linux: use `python3.14 -m venv .venv` and `source .venv/bin/activate`.

## Gemini (optional)
Set `GEMINI_API_KEY` in your terminal (PowerShell: `$env:GEMINI_API_KEY="your-key"`).
`GEMINI_MODEL` overrides the default model. Questions and retrieved text are sent to Google.

## Notes
- Retrain the model; a scikit-learn 1.6.1 pickle does not load in newer versions.
- Replace the invented policies in `hr_docs/` with your own text files (blank line between passages).
- The first HR question downloads the embedding model, so it needs internet.
