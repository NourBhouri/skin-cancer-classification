import yaml
import matplotlib.pyplot as plt

# Load configuration
with open("config.yaml", "r") as f:
    params = yaml.safe_load(f)

def model_validation(model,test_set,hist):
    # Evaluate on the test set
    result = model.evaluate(test_set, steps=len(test_set))
    print(f"Test accuracy: {result[1]*100:.2f}%")
    
    plt.plot(hist.history['accuracy'])
    plt.plot(hist.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend(['Train', 'Val'], loc='upper left')
    plt.show()

    plt.plot(hist.history['loss'])
    plt.plot(hist.history['val_loss'])
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend(['Train', 'Val'], loc='upper left')
    plt.show()

if __name__ == "__main__":
    model_validation(model,test_set,hist) 