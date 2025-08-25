import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tqdm import tqdm
from models import build_late_fusion_model
from utils import (read_ocean_data, load_transcriptions, process_text_data, 
                   extract_frames, extract_audio_features, extract_face_data)

# --- Configuration ---
BASE_DIR = '/Users/Toshiba/Documents/DS_Projects/Personality_Predication/'
TEST_DIR = os.path.join(BASE_DIR, 'test-1e/test/')
ANNOTATIONS_FILE = os.path.join(BASE_DIR, 'test-1e/annotations/annotation_test.pkl')
TRANSCRIPTION_FILE = os.path.join(BASE_DIR, 'test-1e/annotations/transcription_training.pkl')
NUM_VIDEOS_TO_USE = 10
MAXLEN = 50
MAX_VOCAB = 20000
EMBED_DIM = 100

def train_on_subset():
    print("--- Starting script ---")

    if not os.path.exists(TEST_DIR) or not os.path.exists(ANNOTATIONS_FILE):
        print("Error: Required files and directories not found.")
        return

    # Load annotations and transcriptions
    with open(ANNOTATIONS_FILE, 'rb') as f:
        annotations = pickle.load(f, encoding='latin1')
    transcriptions = load_transcriptions(TRANSCRIPTION_FILE)
    if not transcriptions:
        print("Could not load transcriptions. Exiting.")
        return

    # Process text data and load GloVe embeddings
    tokenizer, embedding_matrix = process_text_data(transcriptions, maxlen=MAXLEN, max_vocab=MAX_VOCAB)

    # Get a subset of video files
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

    for video_file in tqdm(video_files_subset, desc="Processing videos"):
        video_path = os.path.join(TEST_DIR, video_file)
        
        # Load visual scene data
        x_scene_data.append(extract_frames(video_path))
        
        # Load audio data
        x_audio_data.append(extract_audio_features(video_path))
        
        # Load face data
        x_face_data.append(extract_face_data(video_path))
        
        # Load and process text data
        transcription = transcriptions.get(video_file, "")
        text_sequence = tokenizer.texts_to_sequences([transcription])
        padded_text = pad_sequences(text_sequence, maxlen=MAXLEN, padding='post', truncating='post')
        x_text_data.append(padded_text[0])
        
        # Load labels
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
    
    # Build and compile the fusion model
    print("Loading multimodal fusion model...")
    model = build_late_fusion_model(maxlen=MAXLEN, vocab_size=MAX_VOCAB, embed_dim=EMBED_DIM, embedding_matrix=embedding_matrix)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.summary()
    
    # Train the model
    print(f"Training on {len(x_scene_data)} samples...")
    model.fit(
        [x_scene_data, x_face_data, x_audio_data, x_text_data],
        y_data,
        epochs=5,
        batch_size=1
    )

    print("Evaluating model...")
    loss, mae = model.evaluate([x_scene_data, x_face_data, x_audio_data, x_text_data], y_data)
    
    print("\n--- Training Results on Subset ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Accuracy (1-MAE): {(1-mae)*100:.2f}%")

if __name__ == '__main__':
    train_on_subset()