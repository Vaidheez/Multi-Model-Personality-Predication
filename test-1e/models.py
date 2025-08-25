import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Dense, LSTM, Conv1D, Embedding, concatenate,
                                     TimeDistributed, GlobalAveragePooling2D, Dropout, Flatten)
import tensorflow_hub as hub
import tensorflow_addons as tfa
import numpy as np

# Load pre-trained VGG16 model for visual feature extraction
vgg16 = keras.applications.VGG16(include_top=False, weights='imagenet', pooling='max')
vgg16.trainable = False

# Load pre-trained VGGish for audio embeddings
vggish_model = hub.KerasLayer("https://www.kaggle.com/models/google/vggish/frameworks/TensorFlow1/variations/vggish/versions/1", trainable=False)

def build_scene_model(input_shape=(10, 224, 224, 3)):
    """
    Builds the visual branch for scene analysis using VGG16 and ViT-B16.
    """
    inputs = Input(shape=input_shape, name='Scene_Input')
    
    # VGG16 branch
    vgg16_branch = TimeDistributed(vgg16)(inputs)
    vgg16_branch = LSTM(128, return_sequences=True)(vgg16_branch)
    vgg16_branch = LSTM(64)(vgg16_branch)
    vgg16_branch = Dropout(0.2)(vgg16_branch)
    
    # ViT-B16 branch
    vit_extractor = hub.KerasLayer("https://www.kaggle.com/models/google/vit-b16/frameworks/TensorFlow/variations/vit-b16/versions/1")
    vit_branch = TimeDistributed(vit_extractor)(inputs)
    vit_branch = LSTM(128, return_sequences=True)(vit_branch)
    vit_branch = LSTM(64)(vit_branch)
    vit_branch = Dropout(0.2)(vit_branch)

    # Concatenate features from both visual models
    merged = concatenate([vgg16_branch, vit_branch], name='Scene_Fusion')
    merged = Dense(1024, activation='relu')(merged)
    merged = Dense(512, activation='relu')(merged)
    
    return Model(inputs=inputs, outputs=merged, name='Scene_Model')

def build_face_model(input_shape=(10, 224, 224, 3)):
    """
    Builds the visual branch for face analysis using VGG16 and ViT-B16.
    """
    inputs = Input(shape=input_shape, name='Face_Input')

    # VGG16 branch
    vgg16_branch = TimeDistributed(vgg16)(inputs)
    vgg16_branch = LSTM(128, return_sequences=True)(vgg16_branch)
    vgg16_branch = LSTM(64)(vgg16_branch)
    vgg16_branch = Dropout(0.2)(vgg16_branch)

    # ViT-B16 branch
    vit_extractor = hub.KerasLayer("https://www.kaggle.com/models/google/vit-b16/frameworks/TensorFlow/variations/vit-b16/versions/1")
    vit_branch = TimeDistributed(vit_extractor)(inputs)
    vit_branch = LSTM(128, return_sequences=True)(vit_branch)
    vit_branch = LSTM(64)(vit_branch)
    vit_branch = Dropout(0.2)(vit_branch)

    merged = concatenate([vgg16_branch, vit_branch], name='Face_Fusion')
    merged = Dense(1024, activation='relu')(merged)
    merged = Dense(512, activation='relu')(merged)

    return Model(inputs=inputs, outputs=merged, name='Face_Model')

def build_audio_model(input_shape=(15, 128)):
    """
    Builds the audio branch using a VGGish model.
    """
    inputs = Input(shape=input_shape, name='Audio_Input')
    x = vggish_model(inputs) # VGGish provides a single 128-D vector per audio segment
    x = Dense(256, activation='relu')(x)
    return Model(inputs=inputs, outputs=x, name='Audio_Model')

def build_text_model(maxlen=50, vocab_size=20000, embed_dim=100, embedding_matrix=None):
    """
    Builds the text branch with a GloVe embedding layer.
    """
    inputs = Input(shape=(maxlen,), name='Text_Input')
    
    if embedding_matrix is not None:
        x = Embedding(input_dim=vocab_size, output_dim=embed_dim, weights=[embedding_matrix], input_length=maxlen, trainable=False)(inputs)
    else:
        x = Embedding(input_dim=vocab_size, output_dim=embed_dim, input_length=maxlen)(inputs)
        
    b1 = Conv1D(64, 3, activation='relu')(x)
    b1 = GlobalAveragePooling2D()(b1)
    b1 = Dense(50, activation='relu')(b1)
    
    b2 = Conv1D(64, 5, activation='relu')(x)
    b2 = GlobalAveragePooling2D()(b2)
    b2 = Dense(50, activation='relu')(b2)

    merged = concatenate([b1, b2])
    merged = Dense(256, activation='relu')(merged)
    return Model(inputs=inputs, outputs=merged, name='Text_Model')

def build_late_fusion_model(maxlen=50, vocab_size=20000, embed_dim=100, embedding_matrix=None):
    """
    Combines all four modality branches into a single fusion model (late fusion).
    """
    scene_model = build_scene_model()
    face_model = build_face_model()
    audio_model = build_audio_model()
    text_model = build_text_model(maxlen, vocab_size, embed_dim, embedding_matrix)

    scene_input = scene_model.input
    face_input = face_model.input
    audio_input = audio_model.input
    text_input = text_model.input
    
    scene_out = scene_model.output
    face_out = face_model.output
    audio_out = audio_model.output
    text_out = text_model.output

    merged = concatenate([scene_out, face_out, audio_out, text_out])
    merged = Dense(100, activation='relu')(merged)
    merged = Dropout(0.5)(merged)
    output = Dense(5, activation='sigmoid', name="personality_output")(merged)
    
    model = Model(inputs=[scene_input, face_input, audio_input, text_input], outputs=output)
    
    return model