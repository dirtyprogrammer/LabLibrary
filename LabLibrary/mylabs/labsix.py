import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import seaborn as sns

#simulated dataset for music generation
num_notes =50 #Total number of unique notes
sequence_length = 30 #Length of each imput sequence
num_sequences= 1000 # Number of sequences in the dataset
#Generate random sequences of notes (dummy data)
np.random.seed(42)
data= np.random.randint(0,num_notes,size=(num_sequences,sequence_length))

#Create imputs and targets for training

x_train = data[:, :-1] #All but the last note as input
y_train = data[:, 1:] #All but the first note as the targety(sequence shited by 1)
print("Shape of x_train before one-hot encoding:", x_train.shape)
#one-hot encode the imput and output sequences
x_train = to_categorical(x_train,num_classes=num_notes)
y_train = to_categorical(y_train,num_classes=num_notes)
#Define the Bidirectional  RNN model
model = models.Sequential()
#Add an Input layer
model.add(layers.Input(shape=(sequence_length - 1,num_notes)))
#Add Bidirectional  LSTM layers
model.add(layers.Bidirectional(layers.LSTM(128,return_sequences=True)))#First layer
model.add(layers.Bidirectional(layers.LSTM(128,return_sequences=True)))#Second laer
#Add TimeDistributed Dense Layer for output
model.add(layers.TimeDistributed(layers.Dense(num_notes,activation='softmax')))
#Compile the model
model.compile(optimizer=Adam(learning_rate=0.001),loss='categorical_crossentropy',metrics=['accuracy'])

history = model.fit(x_train,y_train, epochs=20, batch_size=64, validation_split=0.2)
def plot_training_history(history):
    #Plot training and validation accuracy
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'],label='Training loss')
    plt.plot(history.history['val_loss'],label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()

    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'],label='Training Accuracy')
    plt.plot(history.history['val_accuracy'],label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()
    plot_training_history(history)
    #Music geneartion function
def generate_music(model, start_sequence, num_generated_notes=50):
  """Generate music sequence with visualization."""
  generated= []
  current_sequence = start_sequence
  for _ in range(num_generated_notes):
    #Pedict the note probabilities
    pred =model.predict(current_sequence, verbose=0)
    #Choose the note with the highest probablility
    next_note= np.argmax(pred[:,-1,:], axis= -1)
    generated.append(next_note)
    #Update the current sequence
    next_note_one_hot = to_categorical(next_note, num_classes=num_notes).reshape(1,1,num_notes)
    current_sequence = np.concatenate([current_sequence[:,1:,:],next_note_one_hot],axis=1)
    return generated

#Create a random Starting sequence (for demonstration purposes)
start_sequence =np.random.randint(0,num_notes,size=(1,sequence_length-1))
start_sequence = to_categorical(start_sequence,num_classes=num_notes)
#Generate a new sequence of notes
generated_music = generate_music(model, start_sequence, num_generated_notes=50)

#Visualization of the generateed music
def plot_piano_roll(generated_music, num_notes):
  """Piano-roll style plot for the generated music."""
  piano_roll = np.zeros((num_notes, len(generated_music)))
  for t, note in enumerate(generated_music):
    piano_roll[note, t] = 1 #Mark active note

  plt.figure(figsize=(15, 6))
  sns.heatmap(piano_roll, cmap='coolwarm',cbar=True, xticklabels=10, yticklabels=True, linewidths=0.1, linecolor='gray')
  plt.title("Piano Roll Visualization of Generated Music")
  plt.xlabel("Time Steps")
  plt.ylabel("Notes")
  plt.yticks(ticks=np.arange(0, num_notes, step=5), labels=np.arange(0,num_notes,step=5))
  plt.xticks(ticks=np.arange(0, len(generated_music), step=5), labels=np.arange(0,len(generated_music),step=5))
  plt.show()