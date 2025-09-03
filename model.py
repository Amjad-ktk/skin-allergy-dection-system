import pickle
import spacy

# Load spaCy model once for efficiency
nlp = spacy.load('en_core_web_lg')

def load_model():
    """Load the trained model and other necessary components."""
    with open('naive_bayes_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('label_encoder.pkl', 'rb') as encoder_file:
        encoder = pickle.load(encoder_file)
    with open('scaler.pkl', 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, encoder, scaler

def predict_disease(symptoms, model, encoder, scaler, nlp=nlp):
    """Predict the disease based on symptoms."""
    normalized_text = ' '.join([token.lemma_ for token in nlp(symptoms) if not token.is_punct and not token.is_stop])
    text_vector = nlp(normalized_text).vector
    text_vector_2d = scaler.transform([text_vector])
    prediction_encoded = model.predict(text_vector_2d)
    prediction = encoder.inverse_transform(prediction_encoded)
    return prediction[0]