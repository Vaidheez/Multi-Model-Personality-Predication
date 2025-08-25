import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
import librosa
from mtcnn import MTCNN
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tqdm import tqdm

# --- Re-use the same data processing functions from your training script ---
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

def load_transcriptions(transcription_file_path):
    """Loads transcriptions from a pickle file."""
    try:
        with open(transcription_file_path, 'rb') as f:
            transcriptions = pickle.load(f, encoding='latin1')
        return transcriptions
    except FileNotFoundError:
        print(f"Error: Transcription file not found at {transcription_file_path}")
        return {}

# --- Main prediction function ---
def predict_personality(video_path, transcription, model, tokenizer):
    """Preprocesses a new video and makes a personality prediction."""
    print(f"Processing video: {video_path}")
    
    # 1. Preprocess each modality
    scene_data = extract_frames(video_path)
    face_data = extract_face_data(video_path)
    audio_data = extract_audio_features(video_path)

    # 2. Preprocess text data using the saved tokenizer
    text_sequence = tokenizer.texts_to_sequences([transcription])
    padded_text = pad_sequences(text_sequence, maxlen=200, padding='post', truncating='post')
    
    # 3. Reshape and format data for the model
    scene_data = np.expand_dims(scene_data, axis=0)
    face_data = np.expand_dims(face_data, axis=0)
    audio_data = np.expand_dims(audio_data, axis=0)
    text_data = np.expand_dims(padded_text[0], axis=0)

    # 4. Make prediction
    print("Making prediction...")
    prediction = model.predict([scene_data, face_data, audio_data, text_data])

    # 5. Format and display results
    traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
    
    print("\n--- Personality Trait Prediction (0.0 - 1.0) ---")
    for i, trait in enumerate(traits):
        print(f"{trait}: {prediction[0][i]:.4f}")
    
    return prediction

if __name__ == '__main__':
    # --- Configuration ---
    # Replace with the path to your new video
    NEW_VIDEO_PATH = 'test-1e\test\_uNup91ZYw0.002.mp4'
    # Provide the transcription for the new video
    NEW_VIDEO_TRANSCRIPTION = "This is a sample transcription for the new video."
    
    # Paths to your saved model and tokenizer
    MODEL_PATH = 'multimodal_model.h5'
    TOKENIZER_PATH = 'tokenizer.pkl'
    
    # Load the trained model and tokenizer
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        print("Error: Model or tokenizer file not found. Please ensure you have trained the model and saved the files.")
    else:
        print("Loading saved model and tokenizer...")
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(TOKENIZER_PATH, 'rb') as f:
            tokenizer = pickle.load(f)

        # Run the prediction
        predict_personality(NEW_VIDEO_PATH, NEW_VIDEO_TRANSCRIPTION, model, tokenizer)