import os
import sqlite3
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_wtf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'pathas-secret-key')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database'), exist_ok=True)

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database', 'pathas_faq.db')

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'admin_login'

csrf = CSRFProtect(app)

class User(UserMixin):
    def __init__(self, id, username):
        self.id = id
        self.username = username

@login_manager.user_loader
def load_user(user_id):
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    if user:
        return User(user['id'], user['username'])
    return None

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    conn.execute('CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)')
    conn.execute('CREATE TABLE IF NOT EXISTS topics (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE)')
    conn.execute('CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, filepath TEXT NOT NULL, content TEXT, uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.execute('CREATE TABLE IF NOT EXISTS qa_database (id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id INTEGER, question TEXT NOT NULL, answer TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.execute('CREATE TABLE IF NOT EXISTS unanswered_questions (id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id INTEGER, question TEXT NOT NULL, status TEXT DEFAULT \'pending\', answer TEXT, resolved_at TIMESTAMP, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.execute('CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)')

    # Lightweight migration: older databases may lack the answer/resolved_at columns
    uq_columns = [row['name'] for row in conn.execute('PRAGMA table_info(unanswered_questions)').fetchall()]
    if 'answer' not in uq_columns:
        conn.execute('ALTER TABLE unanswered_questions ADD COLUMN answer TEXT')
    if 'resolved_at' not in uq_columns:
        conn.execute('ALTER TABLE unanswered_questions ADD COLUMN resolved_at TIMESTAMP')
    
    default_settings = {
        'website_name': 'PathasFAQ',
        'tagline': 'Your Trusted Knowledge Base for Madhava Philosophy'
    }
    for k, v in default_settings.items():
        if not conn.execute('SELECT * FROM settings WHERE key = ?', (k,)).fetchone():
            conn.execute('INSERT INTO settings (key, value) VALUES (?, ?)', (k, v))
            
    admin_user = os.getenv('ADMIN_DEFAULT_USERNAME', 'admin')
    admin_pass = os.getenv('ADMIN_DEFAULT_PASSWORD', 'admin123')
    if not conn.execute('SELECT * FROM users WHERE username = ?', (admin_user,)).fetchone():
        conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (admin_user, generate_password_hash(admin_pass, method='pbkdf2:sha256')))
        
    if conn.execute('SELECT COUNT(*) as cnt FROM topics').fetchone()['cnt'] == 0:
        for t in ['Tattva (Ontology)', 'Tantra (Epistemology)', 'Pramana (Valid Means of Knowledge)', 'Bhakti & Sadhana', 'General Principles']:
            conn.execute('INSERT OR IGNORE INTO topics (name) VALUES (?)', (t,))
            
    conn.commit()
    conn.close()

init_db()

def get_settings():
    conn = get_db_connection()
    rows = conn.execute('SELECT key, value FROM settings').fetchall()
    conn.close()
    return {row['key']: row['value'] for row in rows}

@app.context_processor
def inject_settings():
    return dict(settings=get_settings())

def extract_text(filepath):
    """Extract plain text from an uploaded knowledge-base document.

    Supported formats:
      - .pdf  -> PyPDF2 (text extracted page by page)
      - .docx -> python-docx (paragraphs + tables)
      - anything else (.txt, legacy .doc, ...) -> naive text-read fallback

    Returns the extracted text, or an empty string if extraction fails.
    """
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == '.pdf':
            from PyPDF2 import PdfReader
            reader = PdfReader(filepath)
            pages = [(page.extract_text() or '') for page in reader.pages]
            return '\n\n'.join(pages).strip()
        if ext == '.docx':
            import docx
            document = docx.Document(filepath)
            parts = [p.text for p in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.append(' '.join(cell.text for cell in row.cells))
            return '\n'.join(parts).strip()
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception as e:
        print('Document extraction error:', e)
        return ''

def generate_ai_answer(query, topic_id):
    conn = get_db_connection()
    docs = conn.execute('SELECT content FROM documents WHERE content IS NOT NULL AND content != ""').fetchall()
    conn.close()
    doc_corpus = "\n\n".join([d['content'] for d in docs])
    if not doc_corpus:
        return None
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        try:
            import openai
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a scholarly assistant for Madhava philosophy (Dvaita Vedanta). Answer the user's question STRICTLY and ONLY using the provided document corpus. If the answer cannot be found in the provided documents, respond with 'NOT_FOUND'."},
                    {"role": "user", "content": f"Documents:\n{doc_corpus}\n\nQuestion: {query}"}
                ],
                temperature=0.2
            )
            ans = response.choices[0].message.content.strip()
            if "NOT_FOUND" in ans or len(ans) < 10:
                return None
            return ans
        except Exception as e:
            print("AI Generation Error:", e)
    query_words = [w for w in query.lower().split() if len(w) > 3]
    best_match = None
    max_overlap = 0
    for paragraph in doc_corpus.split('\n\n'):
        p_lower = paragraph.lower()
        overlap = sum(1 for w in query_words if w in p_lower)
        if overlap > max_overlap and overlap >= 2:
            max_overlap = overlap
            best_match = paragraph.strip()
    if best_match:
        return f"Based on the uploaded documents: {best_match}"
    return None

@app.route('/')
def index():
    conn = get_db_connection()
    topics = conn.execute('SELECT * FROM topics').fetchall()
    conn.close()
    
    selected_topic = request.args.get('topic', '')
    query = request.args.get('q', '').strip()
    results = []
    unanswered_message = None
    
    if query:
        conn = get_db_connection()
        if selected_topic:
            results = conn.execute('SELECT qa.*, t.name as topic_name FROM qa_database qa JOIN topics t ON qa.topic_id = t.id WHERE qa.topic_id = ? AND (qa.question LIKE ? OR qa.answer LIKE ?)', (selected_topic, f'%{query}%', f'%{query}%')).fetchall()
        else:
            results = conn.execute('SELECT qa.*, t.name as topic_name FROM qa_database qa JOIN topics t ON qa.topic_id = t.id WHERE qa.question LIKE ? OR qa.answer LIKE ?', (f'%{query}%', f'%{query}%')).fetchall()
        conn.close()
        
        if not results:
            generated_answer = generate_ai_answer(query, selected_topic)
            if generated_answer:
                conn = get_db_connection()
                t_id = selected_topic if selected_topic else 1
                conn.execute('INSERT INTO qa_database (topic_id, question, answer) VALUES (?, ?, ?)', (t_id, query, generated_answer))
                conn.commit()
                results = conn.execute('SELECT qa.*, t.name as topic_name FROM qa_database qa JOIN topics t ON qa.topic_id = t.id WHERE qa.question = ?', (query,)).fetchall()
                conn.close()
            else:
                conn = get_db_connection()
                t_id = selected_topic if selected_topic else None
                conn.execute('INSERT INTO unanswered_questions (topic_id, question) VALUES (?, ?)', (t_id, query))
                conn.commit()
                conn.close()
                unanswered_message = "Your question is not found in our database. It has been sent to the admin and an answer will be uploaded at a later time."

    return render_template('index.html', topics=topics, results=results, selected_topic=selected_topic, query=query, unanswered_message=unanswered_message)

@app.route('/login', methods=['GET', 'POST'])
def admin_login():
    if current_user.is_authenticated:
        return redirect(url_for('admin_dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user['password_hash'], password):
            login_user(User(user['id'], user['username']))
            return redirect(url_for('admin_dashboard'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/admin')
@login_required
def admin_dashboard():
    conn = get_db_connection()
    topics = conn.execute('SELECT * FROM topics').fetchall()
    documents = conn.execute('SELECT * FROM documents ORDER BY uploaded_at DESC').fetchall()
    qa_list = conn.execute('SELECT qa.*, t.name as topic_name FROM qa_database qa LEFT JOIN topics t ON qa.topic_id = t.id ORDER BY qa.created_at DESC').fetchall()
    unanswered = conn.execute('SELECT uq.*, t.name as topic_name FROM unanswered_questions uq LEFT JOIN topics t ON uq.topic_id = t.id WHERE uq.status = \'pending\' ORDER BY uq.created_at DESC').fetchall()
    resolved = conn.execute('SELECT uq.*, t.name as topic_name FROM unanswered_questions uq LEFT JOIN topics t ON uq.topic_id = t.id WHERE uq.status = \'resolved\' ORDER BY COALESCE(uq.resolved_at, uq.created_at) DESC').fetchall()
    conn.close()
    return render_template('admin.html', topics=topics, documents=documents, qa_list=qa_list, unanswered=unanswered, resolved=resolved)

@app.route('/admin/topic/add', methods=['POST'])
@login_required
def admin_add_topic():
    t_name = request.form.get('topic_name', '').strip()
    if t_name:
        try:
            conn = get_db_connection()
            conn.execute('INSERT INTO topics (name) VALUES (?)', (t_name,))
            conn.commit()
            conn.close()
            flash('Topic added successfully.', 'success')
        except sqlite3.IntegrityError:
            flash('Topic already exists.', 'warning')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/topic/delete/<int:topic_id>', methods=['POST'])
@login_required
def admin_delete_topic(topic_id):
    conn = get_db_connection()
    conn.execute('DELETE FROM topics WHERE id = ?', (topic_id,))
    conn.commit()
    conn.close()
    flash('Topic deleted successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/document/upload', methods=['POST'])
@login_required
def admin_upload_document():
    if 'document' not in request.files:
        return redirect(url_for('admin_dashboard'))
    file = request.files['document']
    if file.filename:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        content = extract_text(filepath)
        conn = get_db_connection()
        conn.execute('INSERT INTO documents (filename, filepath, content) VALUES (?, ?, ?)', (filename, filepath, content))
        conn.commit()
        conn.close()
        flash('Document uploaded successfully.', 'success')
        if not content.strip():
            flash('No readable text could be extracted from this file, so the AI answer generator cannot use it yet.', 'warning')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/document/delete/<int:doc_id>', methods=['POST'])
@login_required
def admin_delete_document(doc_id):
    conn = get_db_connection()
    doc = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    if doc and os.path.exists(doc['filepath']):
        try: os.remove(doc['filepath'])
        except: pass
    conn.execute('DELETE FROM documents WHERE id = ?', (doc_id,))
    conn.commit()
    conn.close()
    flash('Document deleted.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/unanswered/answer/<int:uq_id>', methods=['POST'])
@login_required
def admin_answer_unanswered(uq_id):
    answer = request.form.get('answer', '').strip()
    topic_id = request.form.get('topic_id')
    conn = get_db_connection()
    uq = conn.execute('SELECT * FROM unanswered_questions WHERE id = ?', (uq_id,)).fetchone()
    if uq and answer:
        t_id = topic_id if topic_id else (uq['topic_id'] or 1)
        conn.execute('INSERT INTO qa_database (topic_id, question, answer) VALUES (?, ?, ?)', (t_id, uq['question'], answer))
        conn.execute("UPDATE unanswered_questions SET status = 'resolved', answer = ?, resolved_at = CURRENT_TIMESTAMP WHERE id = ?", (answer, uq_id))
        conn.commit()
        flash('Answer published successfully.', 'success')
    conn.close()
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/unanswered/delete/<int:uq_id>', methods=['POST'])
@login_required
def admin_delete_unanswered(uq_id):
    conn = get_db_connection()
    uq = conn.execute('SELECT status FROM unanswered_questions WHERE id = ?', (uq_id,)).fetchone()
    conn.execute('DELETE FROM unanswered_questions WHERE id = ?', (uq_id,))
    conn.commit()
    conn.close()
    if uq and uq['status'] == 'resolved':
        flash('Resolved question removed from history.', 'info')
    else:
        flash('Unanswered question dismissed.', 'info')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/qa/add', methods=['POST'])
@login_required
def admin_add_qa():
    topic_id = request.form.get('topic_id')
    question = request.form.get('question', '').strip()
    answer = request.form.get('answer', '').strip()
    if question and answer and topic_id:
        conn = get_db_connection()
        conn.execute('INSERT INTO qa_database (topic_id, question, answer) VALUES (?, ?, ?)', (topic_id, question, answer))
        conn.commit()
        conn.close()
        flash('Q&A added successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/qa/edit/<int:qa_id>', methods=['POST'])
@login_required
def admin_edit_qa(qa_id):
    topic_id = request.form.get('topic_id')
    question = request.form.get('question', '').strip()
    answer = request.form.get('answer', '').strip()
    if question and answer and topic_id:
        conn = get_db_connection()
        conn.execute('UPDATE qa_database SET topic_id = ?, question = ?, answer = ? WHERE id = ?', (topic_id, question, answer, qa_id))
        conn.commit()
        conn.close()
        flash('Q&A updated successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/qa/delete/<int:qa_id>', methods=['POST'])
@login_required
def admin_delete_qa(qa_id):
    conn = get_db_connection()
    conn.execute('DELETE FROM qa_database WHERE id = ?', (qa_id,))
    conn.commit()
    conn.close()
    flash('Q&A deleted successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/settings', methods=['POST'])
@login_required
def admin_update_settings():
    w_name = request.form.get('website_name', '').strip()
    tagline = request.form.get('tagline', '').strip()
    conn = get_db_connection()
    if w_name:
        conn.execute('INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)', ('website_name', w_name))
    if tagline:
        conn.execute('INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)', ('tagline', tagline))
    conn.commit()
    conn.close()
    flash('Settings updated successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/password', methods=['POST'])
@login_required
def admin_change_password():
    current_pass = request.form.get('current_password')
    new_pass = request.form.get('new_password')
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (current_user.id,)).fetchone()
    if user and check_password_hash(user['password_hash'], current_pass):
        if new_pass and len(new_pass) >= 6:
            conn.execute('UPDATE users SET password_hash = ? WHERE id = ?', (generate_password_hash(new_pass, method='pbkdf2:sha256'), current_user.id))
            conn.commit()
            flash('Password changed successfully.', 'success')
        else:
            flash('Password must be at least 6 characters.', 'danger')
    else:
        flash('Current password incorrect.', 'danger')
    conn.close()
    return redirect(url_for('admin_dashboard'))

if __name__ == '__main__':
    app.run(debug=True, port=5001)

