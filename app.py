import base64
import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.request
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

    # Migration: qa_database gains provenance + review columns
    qa_columns = [row['name'] for row in conn.execute('PRAGMA table_info(qa_database)').fetchall()]
    if 'source_doc_id' not in qa_columns:
        conn.execute('ALTER TABLE qa_database ADD COLUMN source_doc_id INTEGER')
    if 'verbatim_quote' not in qa_columns:
        conn.execute('ALTER TABLE qa_database ADD COLUMN verbatim_quote TEXT')
    if 'review_status' not in qa_columns:
        conn.execute("ALTER TABLE qa_database ADD COLUMN review_status TEXT DEFAULT 'approved'")
    if 'generated' not in qa_columns:
        conn.execute('ALTER TABLE qa_database ADD COLUMN generated INTEGER DEFAULT 0')

    # Migration: documents gains a detected-language column
    doc_columns = [row['name'] for row in conn.execute('PRAGMA table_info(documents)').fetchall()]
    if 'language' not in doc_columns:
        conn.execute('ALTER TABLE documents ADD COLUMN language TEXT')

    # Embedding stores for semantic search (Q&A) and retrieval-augmented answering (document chunks)
    conn.execute('CREATE TABLE IF NOT EXISTS qa_embeddings (qa_id INTEGER PRIMARY KEY, embedding TEXT NOT NULL)')
    conn.execute('CREATE TABLE IF NOT EXISTS chunk_embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id INTEGER, chunk_idx INTEGER, chunk_text TEXT, embedding TEXT)')
    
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

# ---------------------------------------------------------------------------
# Language support declaration
# ---------------------------------------------------------------------------
# Unicode script ranges detected locally (offline, free). Each label maps to
# the language family the script represents.
SCRIPT_RANGES = [
    ('Kannada', 0x0C80, 0x0CFF),
    ('Hindi / Sanskrit / Marathi', 0x0900, 0x097F),
    ('Tamil', 0x0B80, 0x0BFF),
    ('Telugu', 0x0C00, 0x0C7F),
    ('Bengali / Assamese', 0x0980, 0x09FF),
    ('Gujarati', 0x0A80, 0x0AFF),
    ('Malayalam', 0x0D00, 0x0D7F),
    ('Punjabi (Gurmukhi)', 0x0A00, 0x0A7F),
    ('Odia', 0x0B00, 0x0B7F),
]

# Languages whose texts this version can fully INTERPRET: verbatim FAQ
# generation, semantic search and AI Q&A. Interpretation is performed by
# Google Gemini (free tier) using the key configured through GEMINI_API_KEY.
SUPPORTED_INTERPRETATION_LANGUAGES = [
    'Kannada', 'English', 'Hindi', 'Sanskrit', 'Marathi', 'Tamil', 'Telugu',
    'Bengali', 'Assamese', 'Gujarati', 'Malayalam', 'Punjabi', 'Odia',
]

_SUPPORTED_SCRIPT_LABELS = {'English / Latin'} | {name for name, _, _ in SCRIPT_RANGES}

# File types accepted by the uploader.
TEXT_DOCUMENT_EXTENSIONS = {'.txt', '.pdf', '.doc', '.docx'}
# Audio/video types accepted for speech transcription (Gemini inline upload).
# .mov/.avi/.mkv are NOT accepted because ffmpeg is unavailable on this
# machine for conversion — re-encode to .mp4/.mp3 before uploading.
AUDIO_VIDEO_EXTENSIONS = {'.mp3', '.wav', '.m4a', '.mp4', '.mpeg', '.mpga', '.webm'}
# Files up to 14 MB are sent inline (fast, no processing wait). Larger
# lectures (up to Gemini's 2 GB per-file hard limit) use the resumable Files
# API: upload in chunks, wait for processing, transcribe, then delete.
MAX_INLINE_MEDIA_MB = 14
MAX_FILE_API_MEDIA_MB = 2048
GEMINI_FILES_UPLOAD_BASE = 'https://generativelanguage.googleapis.com/upload/v1beta'

MEDIA_MIME_TYPES = {
    '.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.m4a': 'audio/mp4',
    '.mp4': 'video/mp4', '.mpeg': 'audio/mpeg', '.mpga': 'audio/mpeg', '.webm': 'video/webm',
}


def detect_languages(text):
    """Detect the scripts/languages present in text using Unicode blocks.

    Returns human-readable labels sorted by coverage, e.g.
    ['Kannada', 'English / Latin'].
    """
    counts = {}
    for ch in text:
        code_point = ord(ch)
        for name, low, high in SCRIPT_RANGES:
            if low <= code_point <= high:
                counts[name] = counts.get(name, 0) + 1
                break
    latin = sum(1 for ch in text if ('a' <= ch <= 'z') or ('A' <= ch <= 'Z'))
    if latin >= 20:
        counts['English / Latin'] = latin
    return sorted(counts, key=counts.get, reverse=True)


def is_supported_language(label):
    """Whether texts in this detected language/script can be interpreted."""
    return label in _SUPPORTED_SCRIPT_LABELS


def get_default_topic_id():
    conn = get_db_connection()
    row = conn.execute("SELECT id FROM topics WHERE name = 'General Principles'").fetchone() \
        or conn.execute('SELECT id FROM topics ORDER BY id LIMIT 1').fetchone()
    conn.close()
    return row['id'] if row else None


# ---------------------------------------------------------------------------
# Google Gemini AI layer (free tier via Google AI Studio)
# ---------------------------------------------------------------------------
# All AI features (FAQ generation, semantic search, transcription, content
# screening) run on Google Gemini through its REST API, using only the Python
# standard library. Get a FREE key at: https://aistudio.google.com/apikey
GEMINI_API_BASE = 'https://generativelanguage.googleapis.com/v1beta'
DEFAULT_GEMINI_MODEL = 'gemini-2.5-flash'
DEFAULT_GEMINI_EMBED_MODEL = 'gemini-embedding-001'


def gemini_request(url, payload, timeout=180):
    """POST a JSON payload to the Gemini REST API. Returns parsed JSON or None."""
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        return None
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        detail = ''
        try:
            detail = json.loads(e.read().decode('utf-8')).get('error', {}).get('message', '')
        except Exception:
            pass
        print(f'Gemini API error {e.code}: {detail or e.reason}')
        if e.code == 429:
            print('Gemini free-tier quota exceeded — wait a moment, or set GEMINI_MODEL in .env '
                  'to a lighter model such as gemini-2.5-flash-lite.')
        return None
    except Exception as e:
        print('Gemini API error:', e)
        return None


def extract_gemini_text(data):
    """Pull the generated text out of a Gemini generateContent response."""
    if not data:
        return None
    candidates = data.get('candidates') or []
    if not candidates:
        return None
    parts = (candidates[0].get('content') or {}).get('parts') or []
    return ''.join(part.get('text', '') for part in parts).strip() or None


def gemini_generate(user_prompt, system_prompt, max_output_tokens=8192, timeout=180):
    """Generate text with a Gemini model. Returns the text, or None on failure."""
    model = os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)
    payload = {
        'system_instruction': {'parts': [{'text': system_prompt}]},
        'contents': [{'role': 'user', 'parts': [{'text': user_prompt}]}],
        'generationConfig': {'temperature': 0, 'maxOutputTokens': max_output_tokens},
    }
    data = gemini_request(f'{GEMINI_API_BASE}/models/{model}:generateContent', payload, timeout)
    return extract_gemini_text(data)


def gemini_embed(text):
    """Multilingual embedding vector (supports Kannada) via Gemini.
    Returns the vector as a list of floats, or None on failure."""
    model = os.getenv('GEMINI_EMBED_MODEL', DEFAULT_GEMINI_EMBED_MODEL)
    payload = {'content': {'parts': [{'text': text[:8000]}]}}
    data = gemini_request(f'{GEMINI_API_BASE}/models/{model}:embedContent', payload, timeout=60)
    if not data:
        return None
    return (data.get('embedding') or {}).get('values') or None


# ---------------------------------------------------------------------------
# Offensive / malicious content filter
# ---------------------------------------------------------------------------
# Layer 1: local keyword heuristic (offline, coarse, multilingual). Extend as
# needed; layers 2 and 3 provide the deep screening.
OFFENSIVE_KEYWORDS = [
    # English
    'kill yourself', 'white power', 'nigger', 'faggot', 'retarded', 'hitler was right',
    # Hindi
    'भोसडीके', 'बहनचोद',
    # Kannada
    'ಗಂಡಿಕ',
    # Tamil
    'தேவடியா',
]


def local_moderation_check(text):
    lowered = text.lower()
    hits = [kw for kw in OFFENSIVE_KEYWORDS if kw.lower() in lowered]
    return (len(hits) > 0, hits)


def llm_moderation_check(text):
    """Gemini-based content screen that works for ANY language (Kannada included)."""
    answer = gemini_generate(
        text[:4000],
        'You are a content safety classifier. Decide whether the user-provided text is offensive, hateful, harassing, sexually explicit, or malicious (abuse, slurs, threats, harmful instructions). Ignore religious/philosophical content even if it historically mentions violence or harsh concepts. Respond with exactly YES or NO.')
    if answer is None:
        return None
    return answer.strip().upper().startswith('YES')


def content_moderation(text):
    """Full offensive/malicious content filter. Returns (is_flagged, reason)."""
    if not text or not text.strip():
        return False, ''
    flagged, hits = local_moderation_check(text)
    if flagged:
        return True, 'matched blocked terms: ' + ', '.join(hits[:3])
    if llm_moderation_check(text):
        return True, 'flagged by the AI content screen'
    return False, ''


def _gemini_send_chunk(upload_url, chunk, headers, timeout):
    """Send one resumable-upload chunk; fall back to PUT if POST is rejected."""
    try:
        return urllib.request.urlopen(
            urllib.request.Request(upload_url, data=chunk, headers=headers, method='POST'), timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 405:
            return urllib.request.urlopen(
                urllib.request.Request(upload_url, data=chunk, headers=headers, method='PUT'), timeout=timeout)
        raise


def gemini_upload_file(filepath, mime_type, timeout=1800):
    """Upload a media file to the Gemini Files API using the resumable upload
    protocol. The file is streamed in 4 MB chunks, so multi-hundred-MB
    lectures never need to fit in memory at once.
    Returns the file resource dict {'name': ..., 'uri': ...}, or None."""
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        return None
    size = os.path.getsize(filepath)
    if size == 0:
        return None
    try:
        # Step 1: start the resumable upload session
        start_req = urllib.request.Request(
            f'{GEMINI_FILES_UPLOAD_BASE}/files',
            data=b'',
            method='POST',
            headers={
                'x-goog-api-key': api_key,
                'X-Goog-Upload-Protocol': 'resumable',
                'X-Goog-Upload-Command': 'start',
                'X-Goog-Upload-Header-Content-Length': str(size),
                'X-Goog-Upload-Header-Content-Type': mime_type,
            })
        with urllib.request.urlopen(start_req, timeout=120) as resp:
            upload_url = resp.headers.get('X-Goog-Upload-URL')
        if not upload_url:
            print('Gemini Files API: upload session did not return an upload URL')
            return None
        # Step 2: send the file in chunks, finalizing with the last one
        chunk_size = 4 * 1024 * 1024
        offset = 0
        with open(filepath, 'rb') as media_file:
            while offset < size:
                chunk = media_file.read(min(chunk_size, size - offset))
                if not chunk:
                    break
                chunk_start = offset
                offset += len(chunk)
                is_last = offset >= size
                headers = {
                    'x-goog-api-key': api_key,
                    'X-Goog-Upload-Command': 'upload, finalize' if is_last else 'upload',
                    'X-Goog-Upload-Offset': str(chunk_start),
                    'Content-Length': str(len(chunk)),
                    'Content-Type': mime_type,
                }
                with _gemini_send_chunk(upload_url, chunk, headers, timeout) as resp:
                    body = resp.read()
                    if is_last:
                        return json.loads(body.decode('utf-8')).get('file')
        return None
    except urllib.error.HTTPError as e:
        detail = ''
        try:
            detail = json.loads(e.read().decode('utf-8')).get('error', {}).get('message', '')
        except Exception:
            pass
        print(f'Gemini Files API upload error {e.code}: {detail or e.reason}')
        return None
    except Exception as e:
        print('Gemini Files API upload error:', e)
        return None


def gemini_wait_for_file(file_name, timeout_s=900):
    """Poll the Files API until an uploaded file becomes ACTIVE. Returns bool."""
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key or not file_name:
        return False
    url = f'{GEMINI_API_BASE}/{file_name}'
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, headers={'x-goog-api-key': api_key})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode('utf-8'))
        except Exception as e:
            print('Gemini file status error:', e)
            return False
        state = data.get('state')
        if state == 'ACTIVE':
            return True
        if state == 'FAILED':
            print('Gemini file processing FAILED for', file_name)
            return False
        time.sleep(3)
    print('Gemini file processing timed out for', file_name)
    return False


def gemini_delete_file(file_name):
    """Best-effort deletion of a Files API resource (frees the 48h storage)."""
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key or not file_name:
        return
    try:
        req = urllib.request.Request(f'{GEMINI_API_BASE}/{file_name}',
                                     headers={'x-goog-api-key': api_key}, method='DELETE')
        urllib.request.urlopen(req, timeout=30).close()
    except Exception as e:
        print('Gemini file delete error (ignored):', e)


def transcribe_media(filepath):
    """Transcribe speech in an audio/video file using Gemini (free tier).

    Small files (<= 14 MB) are sent inline for a fast turnaround. Larger
    lectures (up to 2 GB) go through the resumable Files API: chunked upload,
    wait for Gemini to finish processing, transcribe, then delete the stored
    copy so it never occupies project storage.
    """
    if not os.getenv('GEMINI_API_KEY'):
        return ''
    ext = os.path.splitext(filepath)[1].lower()
    mime_type = MEDIA_MIME_TYPES.get(ext, 'application/octet-stream')
    prompt = ('Transcribe ALL speech in this audio/video file verbatim, in its original '
              'language and script. Do not translate, summarize, or add anything. '
              'Output only the transcription text.')
    model = os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)
    generate_url = f'{GEMINI_API_BASE}/models/{model}:generateContent'

    size = os.path.getsize(filepath)
    if size <= MAX_INLINE_MEDIA_MB * 1024 * 1024:
        # Fast path: inline base64 (no upload/processing wait)
        try:
            with open(filepath, 'rb') as media_file:
                encoded = base64.b64encode(media_file.read()).decode('utf-8')
        except OSError as e:
            print('Media read error:', e)
            return ''
        payload = {
            'contents': [{'role': 'user', 'parts': [
                {'text': prompt},
                {'inline_data': {'mime_type': mime_type, 'data': encoded}},
            ]}],
            'generationConfig': {'temperature': 0, 'maxOutputTokens': 65536},
        }
        return extract_gemini_text(gemini_request(generate_url, payload, timeout=600)) or ''

    # Large-file path: Gemini resumable Files API
    file_resource = gemini_upload_file(filepath, mime_type)
    if not file_resource:
        return ''
    file_name = file_resource.get('name')
    file_uri = file_resource.get('uri') or (f'{GEMINI_API_BASE}/{file_name}' if file_name else None)
    if not file_uri:
        print('Gemini Files API: no file URI returned')
        return ''
    try:
        if not gemini_wait_for_file(file_name):
            return ''
        payload = {
            'contents': [{'role': 'user', 'parts': [
                {'text': prompt},
                {'file_data': {'mime_type': mime_type, 'file_uri': file_uri}},
            ]}],
            'generationConfig': {'temperature': 0, 'maxOutputTokens': 65536},
        }
        return extract_gemini_text(gemini_request(generate_url, payload, timeout=1800)) or ''
    finally:
        gemini_delete_file(file_name)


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

def chunk_text(text, max_chars=4000, max_chunks=40):
    """Split text into <=max_chars chunks on line boundaries (hard-splitting
    oversized lines). Used for FAQ generation, embeddings and RAG retrieval."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chunks = []
    current = ''
    for line in lines:
        while len(line) > max_chars:
            if current:
                chunks.append(current)
                current = ''
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        if not line:
            continue
        if len(current) + len(line) + 1 <= max_chars:
            current = f'{current}\n{line}' if current else line
        else:
            if current:
                chunks.append(current)
            current = line
    if current:
        chunks.append(current)
    return chunks[:max_chunks]


def get_embedding(text):
    """Embedding vector via Gemini (multilingual, including Kannada).
    Returns None when no API key or on error."""
    if not os.getenv('GEMINI_API_KEY') or not text or not text.strip():
        return None
    return gemini_embed(text)


def cosine_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


SEMANTIC_THRESHOLD = 0.30
SEMANTIC_TOP_K = 5


def semantic_search(query, topic_id=None, limit=SEMANTIC_TOP_K):
    """Meaning-based search over APPROVED Q&A entries using embeddings.

    Matches paraphrases and logically related questions instead of exact
    substrings. Returns rows ordered by similarity; empty list when
    embeddings are unavailable (caller falls back to keyword search).
    """
    query_embedding = get_embedding(query)
    if not query_embedding:
        return []
    conn = get_db_connection()
    if topic_id:
        rows = conn.execute(
            "SELECT qa.*, e.embedding, t.name as topic_name FROM qa_database qa "
            "JOIN qa_embeddings e ON e.qa_id = qa.id "
            "JOIN topics t ON qa.topic_id = t.id "
            "WHERE qa.review_status = 'approved' AND qa.topic_id = ?", (topic_id,)).fetchall()
    else:
        rows = conn.execute(
            "SELECT qa.*, e.embedding, t.name as topic_name FROM qa_database qa "
            "JOIN qa_embeddings e ON e.qa_id = qa.id "
            "JOIN topics t ON qa.topic_id = t.id "
            "WHERE qa.review_status = 'approved'").fetchall()
    conn.close()
    scored = []
    for row in rows:
        try:
            embedding = json.loads(row['embedding'])
        except (ValueError, TypeError):
            continue
        score = cosine_similarity(query_embedding, embedding)
        if score >= SEMANTIC_THRESHOLD:
            scored.append((score, row))
    scored.sort(key=lambda item: -item[0])
    return [row for _, row in scored[:limit]]


def embed_qa_entry(qa_id):
    """(Re)compute and store the embedding for a Q&A entry."""
    conn = get_db_connection()
    row = conn.execute('SELECT question, answer FROM qa_database WHERE id = ?', (qa_id,)).fetchone()
    conn.close()
    if not row:
        return
    embedding = get_embedding(row['question'] + '\n' + row['answer'])
    if embedding:
        conn = get_db_connection()
        conn.execute('INSERT OR REPLACE INTO qa_embeddings (qa_id, embedding) VALUES (?, ?)',
                     (qa_id, json.dumps(embedding)))
        conn.commit()
        conn.close()


def embed_document_chunks(doc_id, text):
    """Store embeddings of a document's chunks for retrieval-augmented answering."""
    chunks = chunk_text(text)
    conn = get_db_connection()
    for idx, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        if embedding:
            conn.execute('INSERT INTO chunk_embeddings (doc_id, chunk_idx, chunk_text, embedding) VALUES (?, ?, ?, ?)',
                         (doc_id, idx, chunk, json.dumps(embedding)))
    conn.commit()
    conn.close()


FAQ_SYSTEM_PROMPT = (
    'You are a precise text analyst building a knowledge base about Madhava philosophy (Dvaita Vedanta).\n'
    'Extract question-and-answer pairs from the SOURCE TEXT given by the user.\n'
    'ABSOLUTE RULES:\n'
    '1. Every ANSWER must be copied VERBATIM, word-for-word, from the SOURCE TEXT. '
    'Do NOT paraphrase, summarize, translate, reorder, correct, or add a single word.\n'
    '2. verbatim_quote must be the exact sentence(s) from the SOURCE TEXT the answer is taken from.\n'
    '3. Questions may be phrased naturally but must ask only about content literally present in the SOURCE TEXT.\n'
    '4. Never use outside knowledge and never interpret beyond what the text literally says.\n'
    '5. If the SOURCE TEXT contains nothing worth turning into a Q&A, return an empty JSON array.\n'
    'Respond ONLY with a JSON array: [{"question": "...", "answer": "...", "verbatim_quote": "..."}].'
)

RAG_SYSTEM_PROMPT = (
    'You are a scholarly assistant for Madhava philosophy (Dvaita Vedanta). '
    'You answer user questions using ONLY the SOURCE PASSAGES provided by the user.\n'
    'ABSOLUTE RULES:\n'
    '1. Base your answer STRICTLY on what the source passages literally say. '
    'Never add your own knowledge, logic, conclusions, or interpretation.\n'
    '2. Quote the source text VERBATIM (in its original language) wherever you state a fact.\n'
    '3. If the source passages do not clearly contain the answer, reply with exactly: CANNOT_INTERPRET\n'
    '4. Never guess, generalize, or stitch passages together into a conclusion the text does not state.'
)


def normalize_for_verbatim_check(text):
    return ' '.join((text or '').split())


def parse_json_array(content):
    start = (content or '').find('[')
    end = (content or '').rfind(']')
    if start == -1 or end == -1 or end <= start:
        raise ValueError('No JSON array found in model response')
    return json.loads(content[start:end + 1])


def generate_faqs_from_document(doc_id, text, topic_id):
    """Turn a document into VERBATIM Q&A entries (pending admin review).

    Every stored answer is programmatically verified to be an exact
    (whitespace-normalized) substring of the source chunk it came from;
    entries that are not verbatim are rejected and never stored.
    Returns (inserted_count, rejected_count).
    """
    if not os.getenv('GEMINI_API_KEY'):
        return 0, 0
    inserted = rejected = 0
    conn = get_db_connection()
    for chunk in chunk_text(text):
        content = gemini_generate(
            f'SOURCE TEXT:\n"""\n{chunk}\n"""\n\nExtract the Q&A pairs as a JSON array.',
            FAQ_SYSTEM_PROMPT)
        if not content:
            continue
        try:
            pairs = parse_json_array(content)
        except Exception as e:
            print('FAQ generation error:', e)
            continue
        if not isinstance(pairs, list):
            continue
        normalized_chunk = normalize_for_verbatim_check(chunk)
        for pair in pairs:
            if not isinstance(pair, dict):
                continue
            question = (pair.get('question') or '').strip()
            answer = (pair.get('answer') or '').strip()
            quote = (pair.get('verbatim_quote') or '').strip()
            if not question or not answer:
                continue
            # Verbatim enforcement: the answer must appear word-for-word in the source.
            if normalize_for_verbatim_check(answer) not in normalized_chunk:
                rejected += 1
                continue
            conn.execute(
                'INSERT INTO qa_database (topic_id, question, answer, source_doc_id, verbatim_quote, review_status, generated) '
                "VALUES (?, ?, ?, ?, ?, 'pending', 1)",
                (topic_id, question, answer, doc_id, quote or answer))
            inserted += 1
    conn.commit()
    conn.close()
    return inserted, rejected


def generate_ai_answer(query, topic_id):
    """Answer a user question via retrieval-augmented generation.

    Retrieval is embedding-based over stored document chunks when available.
    The model may ONLY answer from the retrieved passages, quoting them
    verbatim, and must refuse with CANNOT_INTERPRET when the sources do not
    cover the question. Falls back to a keyword-overlap heuristic when no
    embeddings exist (e.g. no API key configured).
    """
    api_key = os.getenv('GEMINI_API_KEY')
    conn = get_db_connection()
    passages = []
    if api_key:
        query_embedding = get_embedding(query)
        if query_embedding:
            rows = conn.execute('SELECT chunk_text, embedding FROM chunk_embeddings').fetchall()
            scored = []
            for row in rows:
                try:
                    score = cosine_similarity(query_embedding, json.loads(row['embedding']))
                except (ValueError, TypeError):
                    continue
                scored.append((score, row['chunk_text']))
            scored.sort(key=lambda item: -item[0])
            passages = [text for score, text in scored[:SEMANTIC_TOP_K] if score > 0.15]
    if not passages:
        # Fallback when embeddings are unavailable: keyword overlap over raw content.
        docs = conn.execute('SELECT content FROM documents WHERE content IS NOT NULL AND content != ""').fetchall()
        conn.close()
        doc_corpus = "\n\n".join([d['content'] for d in docs])
        if not doc_corpus:
            return None
        query_words = [w for w in query.lower().split() if len(w) > 3]
        best_match = None
        max_overlap = 0
        for paragraph in doc_corpus.split('\n\n'):
            overlap = sum(1 for w in query_words if w in paragraph.lower())
            if overlap > max_overlap and overlap >= 2:
                max_overlap = overlap
                best_match = paragraph.strip()
        return f"Based on the uploaded documents: {best_match}" if best_match else None
    conn.close()
    context = '\n\n---\n\n'.join(passages)
    answer = gemini_generate(
        f'SOURCE PASSAGES:\n"""\n{context}\n"""\n\nQUESTION: {query}',
        RAG_SYSTEM_PROMPT,
        max_output_tokens=2048)
    if not answer or 'CANNOT_INTERPRET' in answer or len(answer) < 10:
        return None
    return answer

@app.route('/')
def index():
    conn = get_db_connection()
    topics = conn.execute('SELECT * FROM topics').fetchall()
    conn.close()
    
    selected_topic = request.args.get('topic', '')
    query = request.args.get('q', '').strip()
    results = []
    ai_answer = None
    unanswered_message = None
    
    if query:
        # 1) Semantic (meaning-based) search over approved Q&A entries
        results = semantic_search(query, selected_topic or None)
        if not results:
            # 2) Keyword fallback (used when embeddings are unavailable)
            conn = get_db_connection()
            if selected_topic:
                results = conn.execute("SELECT qa.*, t.name as topic_name FROM qa_database qa JOIN topics t ON qa.topic_id = t.id WHERE qa.topic_id = ? AND qa.review_status = 'approved' AND (qa.question LIKE ? OR qa.answer LIKE ?)", (selected_topic, f'%{query}%', f'%{query}%')).fetchall()
            else:
                results = conn.execute("SELECT qa.*, t.name as topic_name FROM qa_database qa JOIN topics t ON qa.topic_id = t.id WHERE qa.review_status = 'approved' AND (qa.question LIKE ? OR qa.answer LIKE ?)", (f'%{query}%', f'%{query}%')).fetchall()
            conn.close()

        if not results:
            # 3) Retrieval-augmented AI answer, strictly grounded in the sources
            generated_answer = generate_ai_answer(query, selected_topic)
            conn = get_db_connection()
            t_id = selected_topic if selected_topic else get_default_topic_id()
            if generated_answer:
                ai_answer = generated_answer
                # Never auto-publish: queue with the AI suggestion for admin review
                conn.execute('INSERT INTO unanswered_questions (topic_id, question, answer) VALUES (?, ?, ?)', (t_id, query, generated_answer))
            else:
                conn.execute('INSERT INTO unanswered_questions (topic_id, question) VALUES (?, ?)', (t_id, query))
                unanswered_message = ("We could not find or interpret an answer to this question from the available texts. "
                                      "It has been sent to the admin, and an answer will be reviewed and published later.")
            conn.commit()
            conn.close()

    return render_template('index.html', topics=topics, results=results, selected_topic=selected_topic, query=query, unanswered_message=unanswered_message, ai_answer=ai_answer, supported_languages=SUPPORTED_INTERPRETATION_LANGUAGES)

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
    pending_faqs = conn.execute("SELECT qa.*, t.name as topic_name FROM qa_database qa LEFT JOIN topics t ON qa.topic_id = t.id WHERE qa.review_status = 'pending' ORDER BY qa.id DESC").fetchall()
    conn.close()
    return render_template('admin.html', topics=topics, documents=documents, qa_list=qa_list, unanswered=unanswered, resolved=resolved,
                           pending_faqs=pending_faqs, ai_enabled=bool(os.getenv('GEMINI_API_KEY')),
                           supported_languages=SUPPORTED_INTERPRETATION_LANGUAGES)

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
    if not file.filename:
        return redirect(url_for('admin_dashboard'))
    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in TEXT_DOCUMENT_EXTENSIONS and ext not in AUDIO_VIDEO_EXTENSIONS:
        flash(f'Unsupported file type "{ext}". Accepted: text documents (.txt, .pdf, .doc, .docx) '
              f'and audio/video (.mp3, .wav, .m4a, .mp4, .mpeg, .mpga, .webm, max {MAX_FILE_API_MEDIA_MB} MB).', 'danger')
        return redirect(url_for('admin_dashboard'))
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # --- 1. Extract text (documents directly; audio/video via transcription) ---
    if ext in AUDIO_VIDEO_EXTENSIONS:
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        if size_mb > MAX_FILE_API_MEDIA_MB:
            os.remove(filepath)
            flash(f'Audio/video file is {size_mb:.1f} MB — exceeds the {MAX_FILE_API_MEDIA_MB} MB Gemini limit (2 GB per file). '
                  'Please split or compress the file and upload again.', 'danger')
            return redirect(url_for('admin_dashboard'))
        content = transcribe_media(filepath)
        if not content.strip():
            flash('No speech could be transcribed from this audio/video file. Transcription requires '
                  'GEMINI_API_KEY to be configured and the file to contain audible speech.', 'warning')
            content = ''
    else:
        content = extract_text(filepath)

    # --- 2. Language detection (declare what can be interpreted) ---
    detected = detect_languages(content) if content.strip() else []
    if content.strip() and not detected:
        # Text exists but no known script matched (e.g. Chinese, Arabic, Cyrillic)
        detected = ['Unknown / unsupported script']
    unsupported = [label for label in detected if not is_supported_language(label)]
    language_label = ', '.join(detected) if detected else 'No text detected'

    # --- 3. Offensive / malicious content filter (reject flagged uploads) ---
    flagged, reason = content_moderation(content)
    if flagged:
        try:
            os.remove(filepath)
        except OSError:
            pass
        flash(f'Upload REJECTED: the content was flagged as offensive or malicious ({reason}). '
              'Offensive content is not accepted into the knowledge base.', 'danger')
        return redirect(url_for('admin_dashboard'))

    # --- 4. Store document ---
    conn = get_db_connection()
    cursor = conn.execute('INSERT INTO documents (filename, filepath, content, language) VALUES (?, ?, ?, ?)',
                          (filename, filepath, content, language_label))
    doc_id = cursor.lastrowid
    conn.commit()
    conn.close()
    flash('Document uploaded successfully.', 'success')

    if not content.strip():
        flash('No readable text could be extracted from this file, so it cannot be used for FAQ generation, search or AI answers yet.', 'warning')
        return redirect(url_for('admin_dashboard'))

    if unsupported:
        flash(f'Detected language/script: {language_label}. WARNING: this version can only INTERPRET texts in: '
              f'{", ".join(SUPPORTED_INTERPRETATION_LANGUAGES)}. The "{", ".join(unsupported)}" portion will be '
              'stored but NOT interpreted (no FAQ generation, search or AI answers for it).', 'warning')
    if not os.getenv('GEMINI_API_KEY'):
        flash('GEMINI_API_KEY is not configured: the text was stored, but FAQ generation, semantic search and '
              'AI answers are disabled until a free Google Gemini key is added to .env. Only keyword search works.', 'warning')
        return redirect(url_for('admin_dashboard'))

    # --- 5. Verbatim FAQ generation (pending admin review) + chunk embeddings ---
    topic_id = request.form.get('topic_id') or get_default_topic_id()
    inserted, rejected = generate_faqs_from_document(doc_id, content, topic_id)
    embed_document_chunks(doc_id, content)
    message = f'{inserted} verbatim Q&A entries were generated from this document and are awaiting admin review.'
    if rejected:
        message += f' {rejected} generated entries were REJECTED automatically because they were not verbatim quotes of the source.'
    flash(message, 'success' if inserted else 'info')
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
    conn.execute('DELETE FROM chunk_embeddings WHERE doc_id = ?', (doc_id,))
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
    new_qa_id = None
    if uq and answer:
        flagged, reason = content_moderation(answer)
        if flagged:
            conn.close()
            flash(f'Answer REJECTED: flagged as offensive or malicious ({reason}).', 'danger')
            return redirect(url_for('admin_dashboard'))
        t_id = topic_id if topic_id else (uq['topic_id'] or get_default_topic_id())
        cursor = conn.execute('INSERT INTO qa_database (topic_id, question, answer) VALUES (?, ?, ?)', (t_id, uq['question'], answer))
        new_qa_id = cursor.lastrowid
        conn.execute("UPDATE unanswered_questions SET status = 'resolved', answer = ?, resolved_at = CURRENT_TIMESTAMP WHERE id = ?", (answer, uq_id))
        conn.commit()
        flash('Answer published successfully.', 'success')
    conn.close()
    if new_qa_id:
        embed_qa_entry(new_qa_id)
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
        flagged, reason = content_moderation(question + '\n' + answer)
        if flagged:
            flash(f'Q&A REJECTED: flagged as offensive or malicious ({reason}).', 'danger')
            return redirect(url_for('admin_dashboard'))
        conn = get_db_connection()
        cursor = conn.execute('INSERT INTO qa_database (topic_id, question, answer) VALUES (?, ?, ?)', (topic_id, question, answer))
        new_qa_id = cursor.lastrowid
        conn.commit()
        conn.close()
        embed_qa_entry(new_qa_id)
        flash('Q&A added successfully.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/qa/approve/<int:qa_id>', methods=['POST'])
@login_required
def admin_approve_qa(qa_id):
    conn = get_db_connection()
    conn.execute("UPDATE qa_database SET review_status = 'approved' WHERE id = ?", (qa_id,))
    conn.commit()
    conn.close()
    embed_qa_entry(qa_id)
    flash('Q&A entry approved and published to the website.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/qa/reject/<int:qa_id>', methods=['POST'])
@login_required
def admin_reject_qa(qa_id):
    conn = get_db_connection()
    conn.execute("UPDATE qa_database SET review_status = 'rejected' WHERE id = ?", (qa_id,))
    conn.commit()
    conn.close()
    flash('Q&A entry rejected; it will not appear in search.', 'info')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/qa/edit/<int:qa_id>', methods=['POST'])
@login_required
def admin_edit_qa(qa_id):
    topic_id = request.form.get('topic_id')
    question = request.form.get('question', '').strip()
    answer = request.form.get('answer', '').strip()
    if question and answer and topic_id:
        flagged, reason = content_moderation(question + '\n' + answer)
        if flagged:
            flash(f'Q&A REJECTED: flagged as offensive or malicious ({reason}).', 'danger')
            return redirect(url_for('admin_dashboard'))
        conn = get_db_connection()
        conn.execute('UPDATE qa_database SET topic_id = ?, question = ?, answer = ? WHERE id = ?', (topic_id, question, answer, qa_id))
        conn.execute('DELETE FROM qa_embeddings WHERE qa_id = ?', (qa_id,))
        conn.commit()
        conn.close()
        embed_qa_entry(qa_id)
        flash('Q&A updated successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/qa/delete/<int:qa_id>', methods=['POST'])
@login_required
def admin_delete_qa(qa_id):
    conn = get_db_connection()
    conn.execute('DELETE FROM qa_database WHERE id = ?', (qa_id,))
    conn.execute('DELETE FROM qa_embeddings WHERE qa_id = ?', (qa_id,))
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

