TO RECREATE THE SUBMISSION RESULTS:

1. Run `uv sync` to sync the virtual environment.
2. Run `.venv\Scripts\activate` to activate the venv.
3. Run `python entrypoint_ensemble.py` to generate `results/ensemble/[timestamp]_submission.csv`
4. Run `python -m scripts.force_zero results/ensemble/[timestamp]_submission.csv "BuildingA"` to obtain `results/ensemble/[timestamp]_submission_zeroed.csv`
5. Run `python -m scripts.scale_csv results/ensemble/[timestamp]_submission_zeroed.csv results/ensemble/[timestamp]_submission_zeroed_A040_C095.csv "BuildingA:0.4,BuildingC:0.95"` to obtain `results/ensemble/[timestamp]__submission_zeroed_A040_C095.csv`
6. Run `python entrypoint_xgboost_pooled.py` to generate `test.csv`.
7. Copy the Building B rows from test.csv to replace the corresponding rows in the previous csv.

Pre-processing
Raw weather data is found in data/hk_weather/[air_temp, humidity, etc.]/*.zip. `scripts/extract_hk_weather.py` was used to extract the data. 
Raw public holiday is found in `data/en.json`. `scripts/extract_public_holidays.py` were used to convert the data into timeseries.
`scripts/cyclone_dates.py` was used to generate timeseries for cyclone data.