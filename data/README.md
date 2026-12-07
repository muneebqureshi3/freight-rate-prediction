# Data

The assessment data is not committed to this repository. Place Spotter's four files here with these names:

| File | Contents |
|---|---|
| `train_test.csv` | 48,000 labelled loads, Jan 1 to Oct 31, 2025 |
| `validation.csv` | 12,000 loads to predict, Nov 1 to Dec 31, 2025 |
| `validation_predictions_template.csv` | `load_id,predicted_rate` template |
| `december_chart_inputs.csv` | 31 fixed December rows; `train.py` fills its `predicted_rate` column |
