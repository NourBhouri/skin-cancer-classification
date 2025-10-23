import numpy as np
import yaml
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import  shutil
import os

def data_prep_script(): 
    try: 
        shutil.rmtree(params['data'] ['training_set_path'])
        shutil.rmtree(params['data'] ['test_set_path'])

    except:
        pass
    # Create directory for saving processed images if it doesn't exist
    if not os.path.exists(params['data'] ['training_set_path']):
        os.makedirs(params['data'] ['training_set_path']) 

    if not os.path.exists(params['data'] ['test_set_path']):
        os.makedirs(params['data'] ['test_set_path']) 

    # Augmentation settings from config
    augmentation = params['augmentation']
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=augmentation['shear_range'],
        zoom_range=augmentation['zoom_range'],
        horizontal_flip=augmentation['horizontal_flip'],
        rotation_range=augmentation['rotation_range'],
        width_shift_range=augmentation['width_shift_range'],
        height_shift_range=augmentation['height_shift_range'],
        fill_mode=augmentation['fill_mode']
    ) 
    
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load datasets
    training_set = train_datagen.flow_from_directory(
        params['data'] ['save_path_train'],
        target_size=(124, 124),
        batch_size=params['model']['batch_size'],
        class_mode='categorical',
        save_to_dir = params['data'] ['training_set_path'],
        save_format= "jpeg"
    )
    
    test_set = test_datagen.flow_from_directory(
        params['data'] ['save_path_test'],
        target_size=(124, 124),
        batch_size=params['test']['batch_size'],
        class_mode='categorical',
        save_to_dir= params['data'] ['test_set_path'],
        save_format= "jpeg"
    )


    return training_set, test_set


if __name__ == "__main__":

    with open("config.yaml", "r") as f:
        params = yaml.safe_load(f) 
    
    test_set_path = params['data']['test_set_path']
    training_set_path = params['data']['training_set_path']
    data_prep_script()