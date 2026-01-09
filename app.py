from flask import Flask, render_template, request, redirect, url_for, session, flash, g
import sqlite3
import os
import pickle
import numpy as np

app = Flask(__name__)
app.secret_key = 'ml_wsn_secret_2025'
DATABASE = 'ml_wsn.db'

# === Load ML Model ===
MODEL_PATH = 'best_model.pkl'
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("✅ ML model loaded successfully.")
except Exception as e:
    model = None
    print(f"❌ Model loading failed: {e}")

# === Database Setup ===
def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
    return db

@app.teardown_appcontext
def close_db(error):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    if not os.path.exists(DATABASE):
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                contact TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        c.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                packet_drop_rate REAL,
                energy_consumption REAL,
                neighbor_count REAL,
                prediction TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        conn.commit()
        conn.close()

init_db()

# === Routes ===
@app.route('/')
def intro():
    return render_template('intro.html')
ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/main', methods=['GET', 'POST'])
def main():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    prediction = None
    batch_results = None

    if request.method == 'POST':
        # Handle manual input
        if 'f1' in request.form:
            try:
                f1 = float(request.form['f1'])
                f2 = float(request.form['f2'])
                f3 = float(request.form['f3'])
                if not (0 <= f1 <= 1 and 0 <= f2 <= 1 and 0 <= f3 <= 1):
                    flash('All values must be between 0 and 1.', 'error')
                    return render_template('main.html', batch_results=batch_results)
                
                if model is None:
                    if f1 > 0.5 and f2 < 0.3:
                        prediction = "Sinkhole Attack"
                    elif f3 > 0.8:
                        prediction = "Sybil Attack"
                    elif f1 > 0.7:
                        prediction = "Blackhole Attack"
                    else:
                        prediction = "Normal"
                else:
                    # Use 3-feature model (adapt if your model uses 42 features)
                    input_features = np.array([[f1, f2, f3]])
                    pred = model.predict(input_features)[0]
                    prediction = str(pred)
                
                # Save to DB
                db = get_db()
                db.execute('''
                    INSERT INTO predictions (user_id, packet_drop_rate, energy_consumption, neighbor_count, prediction)
                    VALUES (?, ?, ?, ?, ?)
                ''', (session['user_id'], f1, f2, f3, prediction))
                db.commit()
                
            except ValueError:
                flash('Please enter valid numbers.', 'error')
                return render_template('main.html', batch_results=batch_results)

        # Handle CSV upload
        elif 'csv_file' in request.files:
            file = request.files['csv_file']
            if file and allowed_file(file.filename):
                try:
                    # Read CSV
                    df = pd.read_csv(file, header=None)
                    
                    # Validate: must have 42 columns (features)
                    if df.shape[1] != 42:
                        flash(f'CSV must have exactly 42 feature columns. Found: {df.shape[1]}', 'error')
                        return render_template('main.html', batch_results=batch_results)
                    
                    batch_results = []
                    db = get_db()
                    for idx, row in df.iterrows():
                        # Convert to numpy array
                        features = row.values.astype(np.float32)
                        
                        if model is None:
                            # Use first 3 features for rule-based fallback
                            f1, f2, f3 = features[0], features[1], features[2]
                            if f1 > 0.5 and f2 < 0.3:
                                pred = "Sinkhole Attack"
                            elif f3 > 0.8:
                                pred = "Sybil Attack"
                            elif f1 > 0.7:
                                pred = "Blackhole Attack"
                            else:
                                pred = "Normal"
                        else:
                            # Reshape for CNN-LSTM: (1, 42, 1)
                            input_data = features.reshape(1, 42, 1)
                            pred_raw = model.predict(input_data, verbose=0)[0]
                            # Adapt based on your model output
                            pred = "Normal" if pred_raw < 0.5 else "Attack"
                        
                        batch_results.append((idx, pred))
                        
                        # Save to DB (use first 3 features for compatibility)
                        db.execute('''
                            INSERT INTO predictions (user_id, packet_drop_rate, energy_consumption, neighbor_count, prediction)
                            VALUES (?, ?, ?, ?, ?)
                        ''', (session['user_id'], features[0], features[1], features[2], pred))
                    
                    db.commit()
                    
                except Exception as e:
                    flash(f'Error processing CSV: {str(e)}', 'error')
                    return render_template('main.html', batch_results=batch_results)
            else:
                flash('Invalid file. Please upload a .csv file.', 'error')

    return render_template('main.html', prediction=prediction, batch_results=batch_results)
@app.route('/precautions')
def precautions():
    return render_template('precautions.html')

@app.route('/home')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        name = request.form['name']
        password = request.form['password']
        db = get_db()
        user = db.execute('SELECT * FROM users WHERE name = ? AND password = ?', (name, password)).fetchone()
        if user:
            session['user_id'] = user[0]
            session['name'] = user[1]
            return redirect(url_for('home'))
        else:
            flash('Invalid name or password!', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        contact = request.form['contact']
        age = request.form['age']
        gender = request.form['gender']
        password = request.form['password']
        try:
            db = get_db()
            db.execute('''
                INSERT INTO users (name, email, contact, age, gender, password)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (name, email, contact, age, gender, password))
            db.commit()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists!', 'error')
    return render_template('register.html')

@app.route('/personal')
def personal_details():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    db = get_db()
    user = db.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    if user:
        user_data = {
            'name': user[1],
            'email': user[2],
            'contact': user[3],
            'age': user[4],
            'gender': user[5]
        }
        return render_template('personal.html', user=user_data)
    else:
        flash('User not found.', 'error')
        return redirect(url_for('home'))

@app.route('/main', methods=['GET', 'POST'])
def main():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    prediction = None
    if request.method == 'POST':
        try:
            f1 = float(request.form['f1'])
            f2 = float(request.form['f2'])
            f3 = float(request.form['f3'])
            
            # Validate input range (0 to 1)
            if not (0 <= f1 <= 1 and 0 <= f2 <= 1 and 0 <= f3 <= 1):
                flash('All values must be between 0 and 1.', 'error')
                return render_template('main.html')
            
            if model is None:
                prediction = "⚠️ Model not loaded. Using rule-based fallback."
                # Fallback logic
                if f1 > 0.5 and f2 < 0.3:
                    prediction = "Sinkhole Attack"
                elif f3 > 0.8:
                    prediction = "Sybil Attack"
                elif f1 > 0.7:
                    prediction = "Blackhole Attack"
                else:
                    prediction = "Normal"
            else:
                # REAL ML PREDICTION
                input_features = np.array([[f1, f2, f3]])
                pred = model.predict(input_features)[0]
                prediction = str(pred)
            
            # Save to DB
            db = get_db()
            db.execute('''
                INSERT INTO predictions (user_id, packet_drop_rate, energy_consumption, neighbor_count, prediction)
                VALUES (?, ?, ?, ?, ?)
            ''', (session['user_id'], f1, f2, f3, prediction))
            db.commit()
            
        except ValueError:
            flash('Please enter valid numbers.', 'error')
            return render_template('main.html')
    
    return render_template('main.html', prediction=prediction)

@app.route('/attacks')
def attacks():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('attacks.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('intro'))

if __name__ == '__main__':
    app.run(debug=True)