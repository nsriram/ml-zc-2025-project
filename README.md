# Capstone 2 Project - Employee Attrition Prediction

## Problem Description

Employee attrition is a critical issue for many organizations, impacting productivity, morale, and overall business performance. Companies often struggle to retain talented employees, leading to increased recruitment costs and loss of institutional knowledge. Understanding the factors that contribute to employee attrition is essential for developing effective retention strategies. This project focuses on analyzing employee attrition data to uncover patterns and insights that can help organizations mitigate turnover rates.

Data used from Kaggle [here](https://www.kaggle.com/datasets/personacarved/employee-attrition-dataset).

### Dataset Description

The dataset contains employee attributes for 10,000 records. Following are the features in the dataset:

1. EmployeeID
2. Age
3. Department
4. JobLevel
5. YearsAtCompany
6. MonthlyIncome
7. JobSatisfaction
8. WorkLifeBalance
9. OverTime
10. DistanceFromHome
11. PromotionLast5Years
12. PerformanceRating
13. TrainingHoursLastYear
14. Attrition (Yes/No - Target variable)

### Objective

The objective of this project is to build classification models to predict whether an employee will leave the organization (attrition) or stay, based on their attributes and work environment factors.

Five models were built and compared:
1. Decision Tree Classifier
2. Random Forest Classifier
3. XGBoost Classifier
4. Tuned Random Forest Classifier
5. Tuned XGBoost Classifier

## Project Structure

```
ml-zc-2025-project/
├── employee_attrition.csv
├── notebook.ipynb
├── train.py
├── predict.py
├── test.py
├── test_hf.py
├── test_data.py
├── deploy_hf.py
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── README.md
└── employee_attrition_prediction_model_v1_0.joblib
```

## Files

Following are the files in the project folder:

1. `employee_attrition.csv`: Dataset containing employee attributes and attrition labels.
2. `notebook.ipynb`: Jupyter notebook containing data analysis, model building, and evaluation for the project, with each section well commented.
3. `train.py`: Python script to train the model independent of the notebook.
4. `predict.py`: Python script to run the webservice serving the model for making predictions on employee attrition.
5. `test.py`: Python test script for testing the local deployment by sending 2 sample requests to the webservice.
6. `test_hf.py`: Python test script for testing the Hugging Face cloud deployment.
7. `test_data.py`: Shared test data module containing employee examples used by both test.py and test_hf.py.
8. `deploy_hf.py`: Python script to deploy the service to Hugging Face Spaces.
9. `employee_attrition_prediction_model_v1_0.joblib`: Trained model saved using joblib library. This is also loaded by the webservice for making predictions.
10. `Dockerfile`: Dockerfile to create a docker image for the employee attrition prediction webservice.
11. `requirements.txt`: Text file containing the required python packages to run the webservice.
12. `.python-version`: Text file specifying the python version used in the project.
13. `pyproject.toml`: Configuration file for the project specifying the build system requirements.
14. `uv.lock`: UV configuration file containing the dependency graph versions.

## Steps to run the service using Docker

1. Ensure you have the trained model file `employee_attrition_prediction_model_v1_0.joblib` in the project directory. If not, run:
   ```bash
   python train.py
   ```

2. Build the docker image using the command:
   ```bash
   docker build -t employee-attrition-prediction .
   ```

3. Run the docker container using the command:
   ```bash
   docker run -it --rm -p 7860:7860 employee-attrition-prediction
   ```

4. In another terminal, run the test.py script to send sample requests to the webservice and print the responses:
   ```bash
   python test.py
   ```

## Steps to install dependencies and run the service locally

### Using UV (Recommended)

1. Install UV if not already installed:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

3. Run the webservice:
   ```bash
   uv run python predict.py
   ```

## Cloud Deployment (Hugging Face Spaces)

The service is deployed on Hugging Face Spaces and accessible at:
**https://huggingface.co/spaces/nsriram78/EmployeeAttritionPredictionService**

### Deploy to Hugging Face

1. Ensure you have a Hugging Face account and access token.

2. Create a Hugging Face Space (choose "Docker" as the SDK).

3. Create a `.env` file with your Hugging Face token and Space ID:
   ```bash
   HF_TOKEN=your_hugging_face_token_here
   HF_SPACE=your_username/YourSpaceName
   ```
   Example:
   ```bash
   HF_SPACE=nsriram78/EmployeeAttritionPredictionService
   ```

4. Run the deployment script:
   ```bash
   uv run python deploy_hf.py
   ```

5. The script will:
   - Create a `service_deployment` folder
   - Copy necessary files (Dockerfile, predict.py, model, etc.)
   - Upload to your Hugging Face Space
   - Display the Space URL

6. Test the cloud deployment:
   ```bash
   uv run python test_hf.py
   ```

## Model Performance

The best performing model was the **Tuned Random Forest Classifier** with the following performance:

| Dataset            | ROC AUC Score |
|--------------------|---------------|
| Validation ROC AUC | 0.63          |
| Test ROC AUC       | 0.63          |

Key features influencing attrition:
- MonthlyIncome (17.8% importance)
- DistanceFromHome (16.4% importance)
- TrainingHoursLastYear (11.6% importance)
- Age (11.3% importance)
- YearsAtCompany (9.6% importance)


## Screenshots & recording

### Testing Video (Local Docker)

<div style="text-align: left;">
  <img alt="Testing Video" src="media/local-docker-testing.gif" width="960"/>
</div>

### Testing Video (Hugging Face Deployment)

<div style="text-align: left;">
  <img alt="Testing Video" src="media/hugging-face-deployment-testing.gif" width="960"/>
</div>

### Docker Image Build

<div style="text-align: left;">
  <img alt="Docker Image" src="media/docker-local-build.png" width="640"/>
</div>

### Docker Local Run & Invocation Log

<div style="text-align: left;">
  <img alt="Docker Local Run & Invocation Log" src="media/docker-local-run.png" width="640"/>
</div>

### HuggingFace deployment and invocation log        

<div style="text-align: left;">
  <img alt="HuggingFace deployment and invocation log" src="media/hf-deployment-with-invocation-logs.png" width="640"/>
</div>

## API Usage

The prediction service provides the following endpoints:

**Local Deployment:** `http://localhost:7860`
**Cloud Deployment:** `https://nsriram78-EmployeeAttritionPredictionService.hf.space`

### GET /
Returns a welcome message.

**Local:**
```bash
curl http://localhost:7860/
```

**Cloud:**
```bash
curl https://nsriram78-EmployeeAttritionPredictionService.hf.space/
```

### POST /predict
Predicts attrition probability for an employee.

**Request Body:**
```json
{
  "Age": 28,
  "Department": "Sales",
  "JobLevel": 1,
  "YearsAtCompany": 1,
  "MonthlyIncome": 4500,
  "JobSatisfaction": 2,
  "WorkLifeBalance": 1,
  "OverTime": "Yes",
  "DistanceFromHome": 25.0,
  "PromotionLast5Years": "No",
  "PerformanceRating": 2,
  "TrainingHoursLastYear": 5
}
```

**Response:**
```json
{
  "attrition_probability": 0.45,
  "will_leave": false
}
```

**Example cURL requests:**

Local:
```bash
curl -X POST http://localhost:7860/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 28,
    "Department": "Sales",
    "JobLevel": 1,
    "YearsAtCompany": 1,
    "MonthlyIncome": 4500,
    "JobSatisfaction": 2,
    "WorkLifeBalance": 1,
    "OverTime": "Yes",
    "DistanceFromHome": 25.0,
    "PromotionLast5Years": "No",
    "PerformanceRating": 2,
    "TrainingHoursLastYear": 5
  }'
```

Cloud:
```bash
curl -X POST https://nsriram78-EmployeeAttritionPredictionService.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 28,
    "Department": "Sales",
    "JobLevel": 1,
    "YearsAtCompany": 1,
    "MonthlyIncome": 4500,
    "JobSatisfaction": 2,
    "WorkLifeBalance": 1,
    "OverTime": "Yes",
    "DistanceFromHome": 25.0,
    "PromotionLast5Years": "No",
    "PerformanceRating": 2,
    "TrainingHoursLastYear": 5
  }'
```
