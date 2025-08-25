import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Dense, LSTM, Conv1D, Flatten, Dropout,
                                     TimeDistributed, GlobalAveragePooling2D, concatenate, Embedding)
from tensorflow.keras.applications import VGG16
from sklearn.metrics import mean_absolute_error
import pickle
import librosa
from mtcnn import MTCNN
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tqdm import tqdm

# --- Multimodal Model Architecture ---
def build_visual_branch(input_shape=(10, 224, 224, 3), name_prefix="visual"):
    """
    Builds the visual branch of the model for either scene or face.
    """
    input_layer = Input(shape=input_shape, name=f"{name_prefix}_input")
    vgg = VGG16(include_top=False, input_shape=(224, 224, 3))
    vgg.trainable = False
    vgg_out = TimeDistributed(vgg)(input_layer)
    vgg_out = TimeDistributed(GlobalAveragePooling2D())(vgg_out)
    x = LSTM(128, return_sequences=True)(vgg_out)
    x = LSTM(64)(x)
    x = Dense(1024, activation='relu')(x)
    x = Dense(512, activation='relu')(x)
    return Model(inputs=input_layer, outputs=x, name=f"{name_prefix}_model")

def build_audio_branch(input_shape=(None, 128)):
    """
    Builds the audio branch using a Conv1D and LSTM network.
    """
    input_layer = Input(shape=input_shape, name="audio_input")
    x = Conv1D(32, 3, activation='relu')(input_layer)
    x = Conv1D(64, 3, activation='relu')(x)
    x = LSTM(512)(x)
    x = Dense(256, activation='relu')(x)
    return Model(inputs=input_layer, outputs=x, name="audio_model")

def build_text_branch(maxlen=200, vocab_size=20000, embed_dim=100):
    """
    Builds the text branch with an Embedding layer and parallel Conv1D branches.
    """
    input_layer = Input(shape=(maxlen,), name="text_input")
    x = Embedding(vocab_size, embed_dim, input_length=maxlen)(input_layer)
    b1 = Conv1D(64, 3, activation='relu')(x)
    b1 = Flatten()(b1)
    b1 = Dense(50, activation='relu')(b1)
    b2 = Conv1D(64, 5, activation='relu')(x)
    b2 = Flatten()(b2)
    b2 = Dense(50, activation='relu')(b2)
    merged = concatenate([b1, b2])
    merged = Dense(256, activation='relu')(merged)
    return Model(inputs=input_layer, outputs=merged, name="text_model")

def build_fusion_model(maxlen=200, vocab_size=20000, embed_dim=100):
    """
    Combines all four modality branches into a single fusion model.
    """
    visual_scene = build_visual_branch(name_prefix="scene")
    visual_face = build_visual_branch(name_prefix="face")
    audio = build_audio_branch()
    text = build_text_branch(maxlen=maxlen, vocab_size=vocab_size, embed_dim=embed_dim)
    scene_input = visual_scene.input
    face_input = visual_face.input
    audio_input = audio.input
    text_input = text.input
    scene_out = visual_scene.output
    face_out = visual_face.output
    audio_out = audio.output
    text_out = text.output
    merged = concatenate([scene_out, face_out, audio_out, text_out])
    merged = Dense(100, activation='relu')(merged)
    merged = Dropout(0.5)(merged)
    output = Dense(5, activation='sigmoid', name="personality_output")(merged)
    model = Model(inputs=[scene_input, face_input, audio_input, text_input], outputs=output)
    return model

# --- Data Loading and Processing Functions ---
def read_ocean_data(filename, annotation):
    """Reads the OCEAN personality traits from the annotation dictionary."""
    o = annotation['openness'][filename]
    c = annotation['conscientiousness'][filename]
    e = annotation['extraversion'][filename]
    a = annotation['agreeableness'][filename]
    n = annotation['neuroticism'][filename]
    return [o, c, e, a, n]

def extract_frames(video_path, num_frames=10):
    """Extracts a fixed number of scene frames from a video."""
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return np.zeros((num_frames, 224, 224, 3), dtype=np.uint8)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // num_frames)
    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (224, 224))
        frames.append(frame)
    cap.release()
    while len(frames) < num_frames:
        frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
    return np.array(frames)

def extract_audio_features(video_path, num_frames=15):
    """Extracts MFCC audio features from a video."""
    try:
        y, sr = librosa.load(video_path, sr=16000)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=128, hop_length=512)
        mfccs = mfccs.T
        if mfccs.shape[0] < num_frames:
            padding = np.zeros((num_frames - mfccs.shape[0], 128))
            mfccs = np.vstack([mfccs, padding])
        else:
            mfccs = mfccs[:num_frames]
        return mfccs
    except Exception as e:
        print(f"Error processing audio for {video_path}: {e}")
        return np.zeros((num_frames, 128), dtype=np.float32)

def extract_face_data(video_path, num_frames=10):
    """Detects and extracts cropped face frames from a video."""
    detector = MTCNN()
    frames = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // num_frames)
    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if not ret:
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = detector.detect_faces(rgb_frame)
        if detections:
            x, y, width, height = detections[0]['box']
            face_img = rgb_frame[y:y+height, x:x+width]
            face_img = cv2.resize(face_img, (224, 224))
            frames.append(face_img)
        else:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
    cap.release()
    while len(frames) < num_frames:
        frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
    return np.array(frames)

def process_text_data(transcriptions, maxlen=200):
    """Initializes a tokenizer based on all provided transcriptions."""
    texts = list(transcriptions.values())
    tokenizer = Tokenizer(num_words=20000, oov_token="<unk>")
    tokenizer.fit_on_texts(texts)
    return tokenizer

def load_transcriptions(transcription_file_path):
    """Loads transcriptions from a pickle file."""
    try:
        with open(transcription_file_path, 'rb') as f:
            transcriptions = pickle.load(f, encoding='latin1')
        return transcriptions
    except FileNotFoundError:
        print(f"Error: Transcription file not found at {transcription_file_path}")
        return {}

# --- Main Script to Load and Train ---
def train_on_subset():
    # --- Configuration ---
    BASE_DIR = '/Users/Toshiba/Documents/DS_Projects/Personality_Predication/'
    TEST_DIR = os.path.join(BASE_DIR, 'test-1e/test/')
    ANNOTATIONS_FILE = r'test-1e\annotations\annotation_training.pkl'
    TRANSCRIPTION_FILE = r"test-1e\annotations\transcription_training.pkl"
    NUM_VIDEOS_TO_USE = 10
    
    print("--- Starting script ---")
    
    # if not os.path.exists(TEST_DIR) or not os.path.exists(ANNOTATIONS_FILE):
    #     print("Error: Required files and directories not found.")
    #     return

    with open(ANNOTATIONS_FILE, 'rb') as f:
        annotations = pickle.load(f, encoding='latin1')

    # Load transcriptions from the pickle file
    transcriptions = load_transcriptions(TRANSCRIPTION_FILE)
    if not transcriptions:
        print("Could not load transcriptions. Exiting.")
        return

    # Get a list of all video files and sort them to ensure consistent ordering.
    video_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith('.mp4')])
    video_files_subset = video_files[:NUM_VIDEOS_TO_USE]
    
    if not video_files_subset:
        print("Error: No video files found in the specified directory.")
        return
        
    print(f"Loading and preprocessing data for {len(video_files_subset)} videos...")

    x_scene_data = []
    x_face_data = []
    x_audio_data = []
    x_text_data = []
    y_data = []

    # Initialize the tokenizer with all available transcriptions.
    tokenizer = process_text_data(transcriptions)
    
    for video_file in tqdm(video_files_subset, desc="Processing videos"):
        video_path = os.path.join(TEST_DIR, video_file)
        
        # Load visual scene data
        x_scene_data.append(extract_frames(video_path))
        
        # Load audio data
        x_audio_data.append(extract_audio_features(video_path))
        
        # Load face data
        x_face_data.append(extract_face_data(video_path))
        
        # Load and process text data based on the current video file's name.
        transcription = transcriptions.get(video_file, "")
        text_sequence = tokenizer.texts_to_sequences([transcription])
        padded_text = pad_sequences(text_sequence, maxlen=200, padding='post', truncating='post')
        x_text_data.append(padded_text[0])
        
        # Load labels based on the current video file's name.
        y_data.append(read_ocean_data(video_file, annotations))
        
    x_scene_data = np.asarray(x_scene_data, dtype=np.float32)
    x_face_data = np.asarray(x_face_data, dtype=np.float32)
    x_audio_data = np.asarray(x_audio_data, dtype=np.float32)
    x_text_data = np.asarray(x_text_data, dtype=np.int32)
    y_data = np.asarray(y_data, dtype=np.float32)

    print(f"Shape of scene data: {x_scene_data.shape}")
    print(f"Shape of face data: {x_face_data.shape}")
    print(f"Shape of audio data: {x_audio_data.shape}")
    print(f"Shape of text data: {x_text_data.shape}")
    print(f"Shape of labels: {y_data.shape}")
    
    AUTOTUNE = tf.data.experimental.AUTOTUNE
    dataset = tf.data.Dataset.from_tensor_slices(
        (
            (x_scene_data, x_face_data, x_audio_data, x_text_data), 
            y_data
        )
    ).batch(1).prefetch(buffer_size=AUTOTUNE)
    
    print("Loading multimodal fusion model...")
    model = build_fusion_model()
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.summary()
    
    print(f"Training on {len(x_scene_data)} samples...")
    model.fit(dataset, epochs=5)

    # After the model.fit() block in train_on_subset()
    model.save('personality_predictor.keras')
    print("Model saved as personality_predictor.keras")

    print("Evaluating model...")
    loss, mae = model.evaluate(dataset)
    
    print("\n--- Training Results on Subset ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Accuracy (1-MAE): {(1-mae)*100:.2f}%")

if __name__ == '__main__':
    train_on_subset()