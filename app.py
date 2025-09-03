import sqlite3
from flask_jwt_extended import JWTManager
from flask import Flask
from flask_cors import CORS
from routes import register_routes

# Initialize the Flask application
app = Flask(__name__)

# Enable Cross-Origin Resource Sharing
CORS(app)

# Register routes from the routes module
register_routes(app)

# JWT Secret Key
app.config['JWT_SECRET_KEY'] = 'your_jwt_secret_key_here'  # Change this in production
jwt = JWTManager(app)

# Initialize SQLite DB for users
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT,
        email TEXT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )''')
    conn.commit()
    conn.close()

init_db()

if __name__ == "__main__":
    app.run(debug=True)
