import requests
from test_data import employee_1, employee_2

# Hugging Face Space URL
attrition_prediction_service_url = 'https://nsriram78-EmployeeAttritionPredictionService.hf.space/predict'

def print_prediction(predictions):
    if predictions['will_leave']:
        print(f"Employee likely to leave (attrition probability: {predictions['attrition_probability']:.2%})")
    else:
        print(f"Employee likely to stay (attrition probability: {predictions['attrition_probability']:.2%})")

print("Testing Hugging Face Deployment...")
print(f"API URL: {attrition_prediction_service_url}\n")

try:
    response_1 = requests.post(attrition_prediction_service_url, json=employee_1)
    response_1.raise_for_status()
    print("Employee 1 Prediction (High Risk Profile):")
    print_prediction(response_1.json())
except requests.exceptions.RequestException as e:
    print(f"Error calling API: {e}")

try:
    response_2 = requests.post(attrition_prediction_service_url, json=employee_2)
    response_2.raise_for_status()
    print("\nEmployee 2 Prediction (Low Risk Profile):")
    print_prediction(response_2.json())
except requests.exceptions.RequestException as e:
    print(f"Error calling API: {e}")

print("\n✅ Hugging Face deployment test completed!")
