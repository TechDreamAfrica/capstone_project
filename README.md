# Students Performance Analytics for Schools in Ghana

This repository contains an integrated Python/Gradio prototype for examination analytics, learning-gap analysis, curriculum-grounded recommendations, and a Gemma-powered assistant.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

For model inference, set `GEMMA_MODEL_ID` only to an exact Gemma checkpoint you are authorised to access, and set `HF_TOKEN` where required. The app remains fully usable with the local deterministic data-query engine if a model is unavailable.

## Synthetic demonstration data

The `data/synthetic_students.csv` file contains clearly simulated records generated for 60 students. Real student data should be validated, authorised, and kept outside public deployments.

## Main modules

- `src/analytics.py`: upload validation, averages, classification, learning gaps, and progress tracking
- `src/curriculum.py`: structured curriculum retrieval
- `src/assistant.py`: grounded numerical chat and optional Gemma/RAG integration
- `src/reports.py`: PDF and Excel report generation
- `src/generate_synthetic_data.py`: reproducible synthetic data generator
- `ghana_performance_analytics.ipynb`: Google Colab implementation notebook

## Responsible use

Rules-based classifications and AI recommendations support rather than replace teacher judgement. Synthetic records must not be presented as real results. The Gemma and curriculum features require separately available and permitted resources.
