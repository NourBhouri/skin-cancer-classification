import yaml
from src.data.data_preparation import data_prep_script
from src.model.model_init import model_initialization_script
from src.model.model_train import model_training_script
from src.model.model_val import model_validation
from src.test.model_testing import prediction_script

# Load configuration from config.yaml
with open("config.yaml", "r") as f:
    params = yaml.safe_load(f)


 # Step 1: Data Preparation
print("Preparing data...")
test_set_path = params['data']['test_set_path']
training_set_path = params['data']['training_set_path']
test_set,train_set = data_prep_script()
    
    # Step 2: Initialize Model
print("Initializing model...")
model = model_initialization_script() 
    
    # Step 3: Train Model
print("Training model...")
model,history= model_training_script(model,train_set,test_set)
    
    # Step 4: Validate Model
print("Validating model...")
model_validation(model,test_set,history)

    # Step 4: test Model
print("Testing model...")
prediction_script(model)  


