import requests
from test_data import employee_1, employee_2

attrition_prediction_service_url = 'http://localhost:7860/predict'

def print_prediction(predictions):
    if predictions['will_leave']:
        print(f"Employee likely to leave (attrition probability: {predictions['attrition_probability']:.2%})")
    else:
        print(f"Employee likely to stay (attrition probability: {predictions['attrition_probability']:.2%})")
response_1 = requests.post(attrition_prediction_service_url, json=employee_1)
print("Employee 1 Prediction (High Risk Profile):")
print_prediction(response_1.json())

response_2 = requests.post(attrition_prediction_service_url, json=employee_2)
print("\nEmployee 2 Prediction (Low Risk Profile):")
print_prediction(response_2.json())