import os
import pickle
import numpy as np
import pandas as pd
import cv2
import librosa
from mtcnn import MTCNN
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tqdm import tqdm

def read_ocean_data(filename, annotation):
    """Reads the OCEAN personality traits from the annotation dictionary."""
    o = annotation['openness'][filename]
    c = annotation['conscientiousness'][filename]
    e = annotation['extraversion'][filename]
    a = annotation['agreeableness'][filename]
    n = annotation['neuroticism'][filename]
    return [o, c, e, a, n]

def load_transcriptions(transcription_file_path):
    """Loads transcriptions from a pickle file."""
    try:
        with open(transcription_file_path, 'rb') as f:
            transcriptions = pickle.load(f, encoding='latin1')
        return transcriptions
    except FileNotFoundError:
        print(f"Error: Transcription file not found at {transcription_file_path}")
        return {}

def load_glove_embedding_matrix(tokenizer, max_vocab, embed_dim=100):
    """
    Loads GloVe embeddings and creates an embedding matrix.
    
    Note: You will need to download and unzip the GloVe file.
    e.g., glove.6B.100d.txt from https://nlp.stanford.edu/projects/glove/
    """
    GLOVE_FILE = './glove.6B.100d.txt'
    
    if not os.path.exists(GLOVE_FILE):
        print(f"Error: GloVe file not found at {GLOVE_FILE}")
        return None

    embeddings_index = {}
    with open(GLOVE_FILE, encoding='utf-8') as f:
        for line in f:
            word, *coefs = line.split()
            embeddings_index[word] = np.asarray(coefs, dtype='float32')

    embedding_matrix = np.zeros((max_vocab, embed_dim))
    for word, i in tokenizer.word_index.items():
        if i < max_vocab:
            embedding_vector = embeddings_index.get(word)
            if embedding_vector is not None:
                embedding_matrix[i] = embedding_vector

    return embedding_matrix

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
    """Extracts VGGish audio features from a video."""
    # This is a placeholder as VGGish requires a specific pre-processing pipeline
    # The actual implementation would use a library that prepares audio for VGGish
    # For now, we return a zero-padded array to match the model's input shape.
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

def process_text_data(transcriptions, maxlen=50, max_vocab=20000):
    """Initializes a tokenizer based on all provided transcriptions."""
    texts = list(transcriptions.values())
    tokenizer = Tokenizer(num_words=max_vocab, oov_token="<unk>")
    tokenizer.fit_on_texts(texts)
    embedding_matrix = load_glove_embedding_matrix(tokenizer, max_vocab)
    return tokenizer, embedding_matrix