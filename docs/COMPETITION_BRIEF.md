# Kaggle Competition: AI-Powered Cooling Load Prediction

## Overview
You are tasked with leveraging sensor measurement data from four government office buildings (A, B, C, and D) to develop AI models that can accurately predict the hourly cooling load for all four buildings for 30 days after the given data for each building.

## Data Provided
- Historical cooling load of buildings from chilled water systems.
- Related chiller operational information.
- Various types of sensor readings with short reading intervals.
- Datasets are provided separately for Buildings A, B, C, and D.

## External Data
You may use external open data (e.g., Hong Kong Observatory Open Data, The Building Data Genome Project 2, etc.) to build your own model.

## Key Challenge & Opportunity
The participant may leverage the data from Buildings A and B to enhance the predictive accuracy for Buildings C and D, thereby constructing a more robust model for assessing their performance and characteristics. This suggests exploring transfer learning or multi-task learning approaches.

## Prediction Target
- Hourly cooling load.
- For each of the four buildings (A, B, C, D).
- For a 30-day forecast horizon beyond the provided historical data.

## Evaluation Metric
The accuracy of your hourly Cooling Load Prediction base model measured by the Normalised Root Mean Square Error (NRMSE):
NRMSE = 1/(a_max - a_min) * sqrt(sum[(p_i - a_i)^2 from i to n] / n)

## Deliverables
test.csv

csv file should have 3 columns - building_id,prediction_time,predicted_load
building_id: Combination of building letter and index for reading, `Building{letter}_{index}`, e.g. BuildingA_1 is 1st reading from building A
prediction_time: Hourly timestamps covering the prediction time range of Buildings A-D
predicted_load: Predicted total cooling load in kW for that hour

Prediction Range
Buildings: A & B; Date & Time Range: 1/1/2025 00:00 to 30/1/2025 23:00;
Buildings: C & D; Date & Time Range: 1/6/2024 00:00 to 30/6/2024 23:00.