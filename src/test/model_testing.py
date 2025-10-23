import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
import shutil

with open("config.yaml", "r") as f:
    params = yaml.safe_load(f)

def prediction_script(model):
    path_test_real = params['data']['pred_path']
    class_names = params['data']['class_names']
    
    

    # Load and preprocess the image
    for img_name in os.listdir(path_test_real):  # Use a different variable name for clarity
        img_path = os.path.join(path_test_real, img_name)
        test_image = image.load_img(img_path, target_size=(124, 124))  # Use the correct `image` module
        test_image = image.img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)
        test_image = test_image / 255.0  # Rescale the image to match the training preprocessing

        # Display the image (optional, for visualization purposes)
        plt.imshow(test_image[0])
        plt.axis('off')  # Hide axes
        plt.show() 

        # Predict using the model
        result = model.predict(test_image)
        print(f"{img_name}")
        # Print the prediction results
        for i, label in enumerate(class_names): 
            print(f"{label} ==> {result[0][i] * 100:.2f}%") 

if __name__ == "__main__":
    prediction_script(model)
