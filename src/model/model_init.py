import yaml
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, activation

def model_initialization_script():
    model = Sequential()
    
    # Conv2D and MaxPooling layers
    model.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(32, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Dropout(0.4))

    # Fully connected layers
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.4))

    # Output layer
    num_classes = len(params['data']['categories'])
    model.add(Dense(params['model']['num_classes'], activation='softmax'))

    # Compile model with settings from config.yaml
    model.compile(
        optimizer=params['model']['optimizer'],
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    return model

if __name__ == "__main__":

    print("model train ...")

    with open("config.yaml") as f:
       params = yaml.safe_load(f)

    model_init=model_initialization_script()