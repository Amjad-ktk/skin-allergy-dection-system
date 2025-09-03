from flask import jsonify, request, send_file
from model import load_model, predict_disease
from model_2 import predict_image_model2
import spacy
import tempfile
import os
from fpdf import FPDF  # pip install fpdf
from flask_jwt_extended import create_access_token, jwt_required
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

# Load the NLP model
nlp = spacy.load('en_core_web_lg')

# Load the trained model, encoder, and scaler
model, encoder, scaler = load_model()

def register_routes(app):
    @app.route("/", methods=["GET"])
    def home():
        return jsonify({"message": "Welcome to the Flask API!"})

    @app.route("/data", methods=["GET"])
    def get_data():
        return jsonify({"data": "Sample data from the API."})

    @app.route("/predict", methods=["POST"])
    def predict():
        symptoms = request.json.get("symptoms", "")
        if not symptoms:
            return jsonify({"error": "No symptoms provided."}), 400
        try:
            prediction = predict_disease(symptoms, model, encoder, scaler, nlp)
            return jsonify({"prediction": prediction})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route('/signup', methods=['POST'])
    def signup():
        data = request.get_json()
        full_name = data.get('full_name')
        email = data.get('email')
        username = data.get('username')
        password = data.get('password')
        if not full_name or not email or not username or not password:
            return jsonify({'error': 'All fields are required.'}), 400
        hashed_password = generate_password_hash(password)
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute('INSERT INTO users (full_name, email, username, password) VALUES (?, ?, ?, ?)', (full_name, email, username, hashed_password))
            conn.commit()
            conn.close()
            return jsonify({'message': 'User registered successfully.'}), 201
        except sqlite3.IntegrityError:
            return jsonify({'error': 'Username or email already exists.'}), 409

    @app.route('/login', methods=['POST'])
    def login():
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
        if not username or not password:
            return jsonify({'error': 'Username and password required.'}), 400
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT password FROM users WHERE username = ?', (username,))
        row = c.fetchone()
        conn.close()
        if row and check_password_hash(row[0], password):
            access_token = create_access_token(identity=username)
            return jsonify({'access_token': access_token}), 200
        else:
            return jsonify({'error': 'Invalid credentials.'}), 401

    @app.route("/predict_image_model2", methods=["POST"])
    @jwt_required()
    def predict_image_model2_route():
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided."}), 400
        image_file = request.files['image']
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            image_file.save(tmp.name)
            tmp_path = tmp.name
        try:
            from model_2 import predict_image_model2_with_confidence
            prediction, confidence = predict_image_model2_with_confidence(tmp_path)
            os.remove(tmp_path)
            if confidence < 0.9:
                return jsonify({"prediction": "Unknown"})
            return jsonify({"prediction": prediction})
        except Exception as e:
            import traceback
            traceback.print_exc()
            os.remove(tmp_path)
            return jsonify({"error": str(e)}), 500

    @app.route("/treemap", methods=["GET"])
    def treemap():
        return app.send_static_file("treemap.html")

    @app.route("/wordcloud/<disease>", methods=["GET"])
    def wordcloud(disease):
        wordcloud_files = {
            "Vitiligo": "vitiligo_wordcloud.png",
            "Scabies": "scabies_wordcloud.png",
            "Hives": "hives_wordcloud.png",
            "Folliculitis": "folliculitis_wordcloud.png",
            "Eczema": "eczema_wordcloud.png",
            "Ringworm": "ringworm_wordcloud.png",
            "Athlete's Foot": "atheleteFoot_wordcloud.png",
            "Rosacea": "rosacea_wordcloud.png",
            "Psoriasis": "psoriasis_wordcloud.png",
            "Shingles": "shingles_wordcloud.png",
            "Impetigo": "impetigo_wordcloud.png",
            "Contact Dermatitis": "contactDermatitis_wordcloud.png",
            "Acne": "acne_wordcloud.png",
        }

        file_name = wordcloud_files.get(disease)
        if not file_name:
            return jsonify({"error": "Word cloud not found for the specified disease."}), 404

        return app.send_static_file(file_name)

    @app.route('/download_report', methods=['GET'])
    def download_report():
        # Placeholder: In a real app, get these from session, request, or database
        prediction = "Eczema"  # Example prediction
        confidence = "85%"     # Example confidence
        symptoms = "Redness, itching"  # Example symptoms

        # Allergy info mapping (from Home.jsx)
        allergy_info = {
            'Eczema': 'A condition that makes your skin red, inflamed, and itchy. Common in children but can occur at any age.',
            'Psoriasis': 'A chronic autoimmune condition that causes the rapid buildup of skin cells, resulting in scaling on the skin’s surface.',
            'Hives (Urticaria)': 'A skin reaction that causes itchy welts, which can be triggered by allergies, stress, or other factors.',
            'Contact Dermatitis': 'A rash caused by direct contact with an irritant or allergen. Symptoms include redness, itching, and blisters.',
            'Ringworm': 'A common fungal infection that causes a ring-shaped rash. It is highly contagious.',
            'Rosacea': 'A chronic skin condition that causes redness and visible blood vessels, usually on the face.'
        }

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="Skin Allergy Diagnosis Report", ln=True, align='C')
        pdf.ln(10)
        pdf.multi_cell(0, 10, txt=f"Prediction Result: {prediction}\nConfidence: {confidence}\nSymptoms: {symptoms}")

        # If allergy detected, add related info
        if prediction in allergy_info:
            pdf.ln(5)
            pdf.set_font("Arial", style='B', size=12)
            pdf.cell(0, 10, txt="Allergy Information:", ln=True)
            pdf.set_font("Arial", size=12)
            pdf.multi_cell(0, 10, txt=allergy_info[prediction])

        pdf.output("report.pdf")
        return send_file("report.pdf", as_attachment=True)
