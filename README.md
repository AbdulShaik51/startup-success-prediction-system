# Startup Success Prediction System

An interactive machine learning web application built with Streamlit that predicts the probability of startup success from early-stage company signals. The app uses a trained scikit-learn pipeline to process startup data, handle missing values, generate predictions, visualize model behavior, and provide AI-assisted business insights for founders, investors, analysts, and students exploring startup growth patterns.

## Project Overview

This project helps estimate whether a startup is likely to succeed based on practical input features such as total funding, number of funding rounds, startup category, founded year, time to first funding, and location-related signals. The prediction workflow is packaged into a Streamlit interface so users can experiment with different startup profiles without writing code.

The application includes:

- A startup success probability predictor
- A trained scikit-learn model pipeline loaded from saved artifacts
- Input handling for missing or unknown startup values
- Probability score visualization
- Feature effect visualization for model interpretation
- AI-backed startup analysis and advisory text
- A training notebook for model experimentation and development

## Tech Stack

- Python
- Streamlit
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- joblib
- Groq API integration for AI insights

## Project Structure

```text
startup-success-prediction-system/
|-- app.py
|-- dataset.csv
|-- Model Training.ipynb
|-- requirements.txt
|-- README.md
`-- models/
    |-- pipeline.joblib
    |-- medians.json
    |-- feature_columns.json
    |-- category_options.json
    `-- coef_importance.csv
```

## Installation

### 1. Clone or Open the Project

```bash
cd startup-success-prediction-system
```

### 2. Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by PowerShell execution policy, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

For macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Streamlit App

After installing the dependencies and activating the virtual environment, run:

```bash
streamlit run app.py
```

Streamlit will start a local server and show a URL similar to:

```text
http://localhost:8501
```

Open that URL in your browser to use the application.

## Optional: Run with Python Module Syntax

If the `streamlit` command is not recognized, use:

```bash
python -m streamlit run app.py
```

## Model Artifacts

The app loads trained model files from the `models/` directory. Make sure the following files are available before running the app:

- `models/pipeline.joblib`
- `models/medians.json`
- `models/feature_columns.json`
- `models/category_options.json`
- `models/coef_importance.csv`

These files are required for prediction, preprocessing, category selection, and feature-importance visualization.

## AI Insight Configuration

The application includes an AI analysis section powered by Groq. For production or shared use, store the API key securely using Streamlit secrets or environment variables instead of hardcoding it in `app.py`.

Example Streamlit secrets location:

```text
.streamlit/secrets.toml
```

Example:

```toml
GROQ_API_KEY = "your_api_key_here"
```

## Usage

1. Start the app with `streamlit run app.py`.
2. Enter startup details such as funding amount, funding rounds, founded year, time to first funding, and category.
3. Submit the form to generate a startup success probability.
4. Review the score, probability chart, feature effects, and AI-generated advisory insights.

## Notes

- Keep `.venv/` out of version control.
- Large datasets such as `dataset.csv` may not be suitable for GitHub if they exceed repository limits.
- Retrain or update the model artifacts after making major changes to the dataset or feature engineering logic.
