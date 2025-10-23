import yaml
from tensorflow.keras.callbacks import ModelCheckpoint
import os

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

# Load parameters from config file
with open("config.yaml", "r") as f:
    params = yaml.safe_load(f)

def model_training_script(model, training_set, test_set):
    # Use .keras as the file extension
    save_path = params['model']['save_path'] + "/model_checkpoint.keras"
    
    # Optional: If you want to use .h5 instead
    # save_path = params['model']['save_path'] + "/model_checkpoint.h5"

    # Callbacks (Model checkpointing)
    checkpoint = ModelCheckpoint(
        filepath=save_path,
        save_best_only=True,
        monitor='val_loss',
        mode='min'
    )

    # Train the model
    history = model.fit(
        training_set,
        epochs=params['model']['epochs'],
        validation_data=test_set,
        batch_size=params['model']['batch_size'],
        callbacks=[checkpoint]
    )
    
    print("Training completed!")
    return model, history

if __name__ == "__main__":

    with open("config.yaml", "r") as f:
        params = yaml.safe_load(f) 
    
    
    model_training_script(model, training_set, test_set)