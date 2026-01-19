from huggingface_hub import login, whoami, HfApi
from dotenv import load_dotenv
import shutil
import os

# load the .env file for HF_TOKEN and HF_SPACE
load_dotenv()

# HuggingFace space id from environment variable
repo_id = os.getenv("HF_SPACE")
if not repo_id:
    raise ValueError("HF_SPACE environment variable not set. Please add it to your .env file")

# login to Hugging Face Hub
login()

# print the username if logged in
try:
    user_info = whoami()
    print(f"Logged in as: {user_info['name']}")
except:
    print("Not logged in")

# create the deployment_folder if it doesn't exist
deployment_folder = "service_deployment"
if not os.path.exists(deployment_folder):
    os.makedirs(deployment_folder)
    print(f"Created deployment folder: {deployment_folder}")
else:
    print(f"Deployment folder already exists: {deployment_folder}")

# copy the files mentioned in Dockerfile to the deployment_folder

files_to_copy = ["Dockerfile", "pyproject.toml", "uv.lock", ".python-version",
                 "predict.py", "employee_attrition_prediction_model_v1_0.joblib"]
for file in files_to_copy:
    shutil.copy(file, deployment_folder)
    print(f"Copied {file} to {deployment_folder}")


# Initialize the API
api = HfApi()

# Upload Streamlit app files stored in the folder called backend_files
response = api.upload_folder(
    folder_path=deployment_folder,  # Local folder path
    repo_id=repo_id,  # Hugging face space id
    repo_type="space",  # Hugging face repo type "space"
)

print("\n=== Hugging Face Upload Response ===")
print(f"Response: {response}")
print(f"Space URL: https://huggingface.co/spaces/{repo_id}")
print("Deployment completed successfully!")


