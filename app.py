import base64
import io
import json
import math
import os
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, make_response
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


def normalize_question(text):
    """Canonical form used to recognize the same question asked repeatedly
    (case-insensitive, collapses runs of whitespace). Used both for the
    duplicate-merge migration in init_db and for deduplicating asks at
    request time, so the two always agree."""
    return ' '.join((text or '').split()).lower()

def init_db():
    conn = get_db_connection()
    conn.execute('CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)')
    conn.execute('CREATE TABLE IF NOT EXISTS topics (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE)')
    conn.execute('CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, filepath TEXT NOT NULL, content TEXT, uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.execute('CREATE TABLE IF NOT EXISTS qa_database (id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id INTEGER, question TEXT NOT NULL, answer TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.execute('CREATE TABLE IF NOT EXISTS unanswered_questions (id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id INTEGER, question TEXT NOT NULL, status TEXT DEFAULT \'pending\', answer TEXT, resolved_at TIMESTAMP, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.execute('CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)')
    # Admin self-feedback: improvement suggestions and bug reports for the website
    conn.execute("CREATE TABLE IF NOT EXISTS suggestions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                 "kind TEXT NOT NULL DEFAULT 'suggestion', title TEXT NOT NULL, details TEXT, "
                 "status TEXT NOT NULL DEFAULT 'open', created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")

    # Lightweight migration: older databases may lack the answer/resolved_at columns
    uq_columns = [row['name'] for row in conn.execute('PRAGMA table_info(unanswered_questions)').fetchall()]
    if 'answer' not in uq_columns:
        conn.execute('ALTER TABLE unanswered_questions ADD COLUMN answer TEXT')
    if 'resolved_at' not in uq_columns:
        conn.execute('ALTER TABLE unanswered_questions ADD COLUMN resolved_at TIMESTAMP')
    # Repeated asks of the same question increment a counter on the existing
    # pending entry instead of creating duplicates for the admin.
    if 'ask_count' not in uq_columns:
        conn.execute('ALTER TABLE unanswered_questions ADD COLUMN ask_count INTEGER DEFAULT 1')
    if 'last_asked_at' not in uq_columns:
        conn.execute('ALTER TABLE unanswered_questions ADD COLUMN last_asked_at TIMESTAMP')
    conn.execute('UPDATE unanswered_questions SET ask_count = 1 WHERE ask_count IS NULL')
    # Merge pre-existing duplicate pending questions (same text under
    # normalize_question) into the oldest row with a summed ask count.
    pending_rows = conn.execute(
        "SELECT id, question, ask_count FROM unanswered_questions WHERE status = 'pending' ORDER BY id").fetchall()
    ask_groups = {}
    for row in pending_rows:
        ask_groups.setdefault(normalize_question(row['question']), []).append(row)
    for group in ask_groups.values():
        if len(group) > 1:
            keep = group[0]  # oldest entry (rows are ordered by id)
            total_asks = sum((row['ask_count'] or 1) for row in group)
            conn.execute('UPDATE unanswered_questions SET ask_count = ? WHERE id = ?', (total_asks, keep['id']))
            for row in group[1:]:
                conn.execute('DELETE FROM unanswered_questions WHERE id = ?', (row['id'],))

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

    # Background document-processing state (upload -> read/OCR -> FAQ generation -> embeddings)
    conn.execute("CREATE TABLE IF NOT EXISTS processing_jobs (doc_id INTEGER PRIMARY KEY, "
                 "status TEXT NOT NULL DEFAULT 'queued', stage TEXT, message TEXT, topic_id INTEGER, "
                 "total_units INTEGER DEFAULT 0, done_units INTEGER DEFAULT 0, "
                 "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    conn.execute('CREATE TABLE IF NOT EXISTS processing_progress (doc_id INTEGER, chunk_idx INTEGER, stage TEXT, '
                 'PRIMARY KEY (doc_id, chunk_idx, stage))')
    # Migration: jobs paused at the readability warning can be force-continued
    # past the gate by explicit admin decision.
    job_columns = [row['name'] for row in conn.execute('PRAGMA table_info(processing_jobs)').fetchall()]
    if 'force_continue' not in job_columns:
        conn.execute('ALTER TABLE processing_jobs ADD COLUMN force_continue INTEGER DEFAULT 0')
    # A cancel request that never reached its worker (server restarted) is a
    # cancellation, not an interruption.
    conn.execute("UPDATE processing_jobs SET status = 'cancelled', "
                 "message = 'Cancelled by admin (server restarted before the worker stopped).' "
                 "WHERE status = 'cancel_requested'")
    # Jobs left queued/processing by a previous server run can never finish;
    # surface them as interrupted so the admin can resume them with Reprocess.
    conn.execute("UPDATE processing_jobs SET status = 'interrupted', "
                 "message = 'Processing was interrupted (server restart). Press Reprocess to continue.' "
                 "WHERE status IN ('queued', 'processing')")
    
    default_settings = {
        'website_name': 'PathasFAQ',
        'tagline': 'Your Trusted Knowledge Base for Madhwa Philosophy'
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

    # Migration: AI-suggested answers used to be stored inside
    # unanswered_questions, which left those questions stuck in the
    # Unanswered list even though the site had already answered them.
    # Move such pending suggestions into the Pending FAQ review queue.
    # (get_default_topic_id is not available yet at this point, so the
    # default topic is looked up inline.)
    suggested = conn.execute(
        "SELECT * FROM unanswered_questions "
        "WHERE status = 'pending' AND answer IS NOT NULL AND TRIM(answer) != ''").fetchall()
    if suggested:
        default_topic = (conn.execute("SELECT id FROM topics WHERE name = 'General Principles'").fetchone()
                         or conn.execute('SELECT id FROM topics ORDER BY id LIMIT 1').fetchone())
        fallback_topic_id = default_topic['id'] if default_topic else None
        for row in suggested:
            conn.execute(
                'INSERT INTO qa_database (topic_id, question, answer, review_status, generated) '
                "VALUES (?, ?, ?, 'pending', 1)",
                (row['topic_id'] if row['topic_id'] else fallback_topic_id,
                 row['question'], row['answer']))
        conn.execute(
            "DELETE FROM unanswered_questions "
            "WHERE status = 'pending' AND answer IS NOT NULL AND TRIM(answer) != ''")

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

# Script labels that count as interpretable. 'Sanskrit' is a refinement of the
# combined Devanagari label (see detect_languages) and must be listed too.
_SUPPORTED_SCRIPT_LABELS = ({'English / Latin', 'Sanskrit'}
                            | {name for name, _, _ in SCRIPT_RANGES})

# Devanagari is shared by Sanskrit, Hindi and Marathi; the combined label is
# upgraded to plain 'Sanskrit' when classical Sanskrit markers are present.
DEVANAGARI_LABEL = 'Hindi / Sanskrit / Marathi'
SANSKRIT_MARKERS = ('इति', 'उवाच', 'श्लोक', 'नमः', 'इदम्', 'अस्मिन्')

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


def _looks_like_sanskrit(text):
    """Heuristic: is this Devanagari text classical Sanskrit rather than
    Hindi/Marathi prose? Uses the verse-separator double danda (॥) and the
    density of classical Sanskrit markers."""
    if text.count('\u0965') >= 3:  # ॥ DOUBLE DANDA — classical verse separator
        return True
    devanagari = sum(1 for ch in text if 0x0900 <= ord(ch) <= 0x097F)
    if not devanagari:
        return False
    markers = sum(text.count(marker) for marker in SANSKRIT_MARKERS)
    return markers >= 10 and markers / devanagari > 0.002


def detect_languages(text):
    """Detect the scripts/languages present in text using Unicode blocks.

    Returns human-readable labels sorted by coverage, e.g.
    ['Kannada', 'English / Latin']. Devanagari keeps the combined
    'Hindi / Sanskrit / Marathi' label unless classical Sanskrit markers
    upgrade it to 'Sanskrit'. Latin letters only produce an 'English / Latin'
    label when they are a meaningful share of the text, so stray Latin
    characters inside an Indic book no longer mislabel the whole document.
    """
    counts = {}
    for ch in text:
        code_point = ord(ch)
        for name, low, high in SCRIPT_RANGES:
            if low <= code_point <= high:
                counts[name] = counts.get(name, 0) + 1
                break
    latin = sum(1 for ch in text if ('a' <= ch <= 'z') or ('A' <= ch <= 'Z'))
    indic = sum(counts.values())
    if latin >= 20 and (not indic or latin > 0.05 * (latin + indic)):
        counts['English / Latin'] = latin
    if counts.get(DEVANAGARI_LABEL) and _looks_like_sanskrit(text):
        counts['Sanskrit'] = counts.pop(DEVANAGARI_LABEL)
    return sorted(counts, key=counts.get, reverse=True)


def is_supported_language(label):
    """Whether texts in this detected language/script can be interpreted."""
    return label in _SUPPORTED_SCRIPT_LABELS


def is_probably_garbled(text):
    """True when extracted text looks like mis-decoded legacy-font garbage
    (e.g. Kannada/Devanagari PDFs whose fonts lack Unicode mappings) rather
    than real text. Used to trigger the visual-OCR fallback for PDFs.

    Signals, sampled from three windows across the whole document:
      - many Latin-1/Latin-Extended characters (Ä ø ã Ò « Š …),
      - almost no genuine Indic-script characters,
      - Latin letters dominate (the file is *supposed* to be text),
      - symbol clutter (\\ ` ^ { } | ~) or implausibly long word-tokens.
    Legitimate text — English, Kannada, Devanagari, even heavily accented
    European prose — scores ~0 on the symbol/long-token signals, so it is
    never flagged.
    """
    if not text or len(text) < 1500:
        return False
    windows = [text[:20000], text[len(text) // 3:][:20000], text[-40000:]]
    weird = indic = letters = symbols = total = 0
    token_lens = []
    for sample in windows:
        if not sample:
            continue
        total += len(sample)
        weird += sum(1 for ch in sample if 0x00A1 <= ord(ch) <= 0x02AF)
        indic += sum(1 for ch in sample if 0x0900 <= ord(ch) <= 0x0FFF)
        letters += sum(1 for ch in sample if ('a' <= ch <= 'z') or ('A' <= ch <= 'Z'))
        symbols += sum(1 for ch in sample if ch in '\\`^{}|~')
        token_lens.extend(len(tok) for tok in sample.split()[:2000])
    if not total or not letters:
        return False
    if not (weird / total > 0.03 and indic / total < 0.01 and letters / total > 0.20):
        return False
    mean_token = sum(token_lens) / len(token_lens) if token_lens else 0
    return symbols / letters > 0.02 or mean_token > 9


ILLEGIBLE_MARKER = '[ILLEGIBLE]'


def assess_text_readability(text):
    """Sample the whole document and report how readable it is.

    The AI visual reader is asked to mark genuinely unreadable pages with
    [ILLEGIBLE]; beyond that, this measures the share of characters in
    scripts this version can interpret (Indic scripts, Latin/ASCII including
    accented Latin-1/Latin-Extended prose) versus scripts it cannot read
    (CJK, Cyrillic, ...). Returns a dict with 'readable_ratio',
    'unreadable_ratio', 'illegible_pages' and a list of human-readable
    'concerns' (empty when the text looks fully readable). The pipeline uses
    it to pause a job (status 'needs_review') so the admin can decide
    whether to continue processing or cancel.
    """
    if not text or not text.strip():
        return {'readable_ratio': 0.0, 'unreadable_ratio': 0.0, 'illegible_pages': 0,
                'concerns': ['No readable text could be extracted.']}
    illegible_pages = text.count(ILLEGIBLE_MARKER)
    windows = [text[:20000], text[len(text) // 2:][:20000], text[-40000:]]
    readable = unreadable = total = 0
    for sample in windows:
        if not sample:
            continue
        total += len(sample)
        for ch in sample:
            code_point = ord(ch)
            # Whitespace, ASCII + Latin-1/Latin-Extended (accented European
            # prose is readable) and the known Indic script blocks count as
            # readable; everything else (CJK, Cyrillic, Arabic, ...) does not.
            if ch.isspace() or code_point <= 0x02FF or 0x0900 <= code_point <= 0x0FFF:
                readable += 1
            else:
                unreadable += 1
    unreadable_ratio = (unreadable / total) if total else 0.0
    concerns = []
    if illegible_pages:
        concerns.append(f'the AI reader marked {illegible_pages} page(s) as illegible')
    if unreadable_ratio > 0.05:
        concerns.append(f'about {unreadable_ratio * 100:.0f}% of the text is in scripts or '
                        'characters this version cannot interpret')
    if is_probably_garbled(text):
        concerns.append('parts of the text still look corrupted (mis-decoded legacy fonts)')
    return {'readable_ratio': 1.0 - unreadable_ratio, 'unreadable_ratio': unreadable_ratio,
            'illegible_pages': illegible_pages, 'concerns': concerns}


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
# gemini-2.5-flash was retired for this API key (HTTP 404); the API itself
# recommends these replacements. Override in .env via GEMINI_MODEL / GEMINI_VISION_MODEL.
DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite'
DEFAULT_GEMINI_VISION_MODEL = 'gemini-3.5-flash'
DEFAULT_GEMINI_EMBED_MODEL = 'gemini-embedding-001'
# When the configured model is retired/unavailable (HTTP 404), these are tried
# automatically so uploads and searches keep working across model deprecations.
GEMINI_MODEL_FALLBACKS = ('gemini-3.5-flash', 'gemini-flash-latest')
# Transient free-tier failures (429 quota, 503 high demand) are retried with
# these delays (seconds) between attempts.
GEMINI_RETRY_BACKOFFS = (10, 30, 90)
# Maximum number of document chunks converted into FAQs / search embeddings.
# Raise FAQ_MAX_CHUNKS in .env for very large books.
FAQ_MAX_CHUNKS = int(os.getenv('FAQ_MAX_CHUNKS', '800'))
# Pages per batch when Gemini visually reads (OCRs) a PDF whose text layer
# cannot be decoded (e.g. legacy Kannada/Devanagari fonts without Unicode maps).
PDF_VISION_BATCH_PAGES = int(os.getenv('PDF_VISION_BATCH_PAGES', '12'))


def _gemini_model_from_url(url):
    """Extract the model name from a Gemini REST URL (or None)."""
    try:
        return url.split('/models/')[1].split(':')[0]
    except (IndexError, AttributeError):
        return None


def gemini_request(url, payload, timeout=180, max_retries=1):
    """POST a JSON payload to the Gemini REST API. Returns parsed JSON or None.

    Resilience built in (the free tier fails in characteristic ways):
      - 429 (quota) / 503 (high demand): retried with backoff (GEMINI_RETRY_BACKOFFS).
      - 404 (model retired for this key): the URL is transparently rewritten to
        the next model in GEMINI_MODEL_FALLBACKS and the call is retried.
    """
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        return None
    tried_models = set()
    attempt = 0
    while True:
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
            model = _gemini_model_from_url(url)
            # Retired/unavailable model: switch to a fallback and retry.
            if e.code == 404 and model and ':generateContent' in url:
                tried_models.add(model)
                next_model = next((fb for fb in GEMINI_MODEL_FALLBACKS if fb not in tried_models), None)
                if next_model:
                    print(f'Gemini model "{model}" unavailable ({detail or e.reason}); '
                          f'retrying with "{next_model}".')
                    url = url.replace(f'/models/{model}', f'/models/{next_model}')
                    continue
            # Transient free-tier failure: back off and retry.
            if e.code in (429, 503) and attempt < max_retries:
                wait = GEMINI_RETRY_BACKOFFS[min(attempt, len(GEMINI_RETRY_BACKOFFS) - 1)]
                print(f'Gemini API {e.code} ({detail or e.reason}) — retrying in {wait}s '
                      f'(attempt {attempt + 1}/{max_retries})')
                time.sleep(wait)
                attempt += 1
                continue
            print(f'Gemini API error {e.code}: {detail or e.reason}')
            if e.code == 429:
                print('Gemini free-tier quota exceeded — wait a moment, or set GEMINI_MODEL in .env '
                      'to a lighter model such as gemini-3.5-flash-lite.')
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


def gemini_generate(user_prompt, system_prompt, max_output_tokens=8192, timeout=180, max_retries=1):
    """Generate text with a Gemini model. Returns the text, or None on failure."""
    model = os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)
    payload = {
        'system_instruction': {'parts': [{'text': system_prompt}]},
        'contents': [{'role': 'user', 'parts': [{'text': user_prompt}]}],
        'generationConfig': {'temperature': 0, 'maxOutputTokens': max_output_tokens},
    }
    data = gemini_request(f'{GEMINI_API_BASE}/models/{model}:generateContent', payload, timeout, max_retries)
    return extract_gemini_text(data)


def gemini_embed(text, max_retries=1):
    """Multilingual embedding vector (supports Kannada) via Gemini.
    Returns the vector as a list of floats, or None on failure."""
    model = os.getenv('GEMINI_EMBED_MODEL', DEFAULT_GEMINI_EMBED_MODEL)
    payload = {'content': {'parts': [{'text': text[:8000]}]}}
    data = gemini_request(f'{GEMINI_API_BASE}/models/{model}:embedContent', payload, timeout=60,
                          max_retries=max_retries)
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
              'language and script. These talks are typically in Kannada and/or Sanskrit — '
              'keep the printed/spoken language exactly (Kannada script, Devanagari for '
              'Sanskrit); do NOT romanize, transliterate, translate, summarize or add '
              'anything. Output only the transcription text.')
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
        return extract_gemini_text(gemini_request(generate_url, payload, timeout=600, max_retries=2)) or ''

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
        return extract_gemini_text(gemini_request(generate_url, payload, timeout=1800, max_retries=2)) or ''
    finally:
        gemini_delete_file(file_name)


def ocr_cache_dir(doc_id):
    """Directory where per-batch visual-OCR results are cached so a cancelled
    or interrupted reading never repeats AI work (each batch is one file)."""
    return os.path.join(app.config['UPLOAD_FOLDER'], 'ocr_cache', f'doc_{doc_id}')


def transcribe_pdf_visually(filepath, progress_cb=None, should_cancel=None, cache_dir=None):
    """Recover text from a PDF whose embedded text layer cannot be decoded
    (legacy Indic fonts without Unicode mappings) by having Gemini VISUALLY
    read the rendered pages, batch by batch.

    progress_cb(pages_done, pages_total) is invoked after every batch so the
    admin dashboard can show live progress. should_cancel() is checked before
    every batch; when it returns True a PipelineCancelled is raised so the
    caller can stop cleanly. When cache_dir is given, every successfully read
    batch is stored there as a small text file and reused on later runs —
    cancelling or a server restart then never repeats (or re-pays for) OCR
    work. Returns the concatenated transcription (empty string on total failure).
    """
    if not os.getenv('GEMINI_API_KEY'):
        return ''
    from PyPDF2 import PdfReader, PdfWriter
    try:
        reader = PdfReader(filepath)
        total_pages = len(reader.pages)
    except Exception as e:
        print('Visual OCR: cannot open PDF:', e)
        return ''
    vision_model = os.getenv('GEMINI_VISION_MODEL', DEFAULT_GEMINI_VISION_MODEL)
    generate_url = f'{GEMINI_API_BASE}/models/{vision_model}:generateContent'
    prompt = ('Transcribe ALL text visible on these pages verbatim, in the original '
              'language and script. These books are typically written in Kannada and '
              'Sanskrit — keep the printed scripts (Kannada, Devanagari for Sanskrit) '
              'exactly; do NOT romanize, transliterate, translate, summarize or add '
              'anything. If a page is genuinely illegible, output [ILLEGIBLE] for that '
              'page. Output only the transcription text.')
    # batch start page -> transcribed text (seeded from the on-disk cache)
    transcribed = {}
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        for name in os.listdir(cache_dir):
            if not (name.startswith('pages_') and name.endswith('.txt')):
                continue
            try:
                start_page = int(name[len('pages_'):-len('.txt')])
            except ValueError:
                continue
            try:
                with open(os.path.join(cache_dir, name), 'r', encoding='utf-8') as f:
                    cached = f.read()
                if cached.strip():
                    transcribed[start_page] = cached
            except OSError:
                pass
    for start in range(0, total_pages, PDF_VISION_BATCH_PAGES):
        if should_cancel is not None and should_cancel():
            raise PipelineCancelled()
        end = min(start + PDF_VISION_BATCH_PAGES, total_pages)
        if start in transcribed:
            # Already read in a previous run (cache hit) — no AI call needed.
            if progress_cb:
                progress_cb(end, total_pages)
            continue
        writer = PdfWriter()
        for page_no in range(start, end):
            writer.add_page(reader.pages[page_no])
        buf = io.BytesIO()
        writer.write(buf)
        data = buf.getvalue()
        text = ''
        if len(data) <= MAX_INLINE_MEDIA_MB * 1024 * 1024:
            # Fast path: send the page batch inline (no upload/processing wait).
            payload = {
                'contents': [{'role': 'user', 'parts': [
                    {'text': prompt},
                    {'inline_data': {'mime_type': 'application/pdf',
                                     'data': base64.b64encode(data).decode()}},
                ]}],
                'generationConfig': {'temperature': 0, 'maxOutputTokens': 65536},
            }
            text = extract_gemini_text(
                gemini_request(generate_url, payload, timeout=600, max_retries=3)) or ''
        else:
            # Oversized batch: resumable Files API, then delete the stored copy.
            tmp_path = f'{filepath}.ocr_batch_{start}.pdf'
            try:
                with open(tmp_path, 'wb') as f:
                    f.write(data)
                resource = gemini_upload_file(tmp_path, 'application/pdf')
                if resource:
                    file_name = resource.get('name')
                    file_uri = resource.get('uri') or (f'{GEMINI_API_BASE}/{file_name}' if file_name else None)
                    if file_uri and gemini_wait_for_file(file_name):
                        payload = {
                            'contents': [{'role': 'user', 'parts': [
                                {'text': prompt},
                                {'file_data': {'mime_type': 'application/pdf', 'file_uri': file_uri}},
                            ]}],
                            'generationConfig': {'temperature': 0, 'maxOutputTokens': 65536},
                        }
                        text = extract_gemini_text(
                            gemini_request(generate_url, payload, timeout=1800, max_retries=3)) or ''
                    if file_name:
                        gemini_delete_file(file_name)
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        if text:
            transcribed[start] = text
            if cache_dir:
                # Persist the batch so a cancel/restart/resume never repeats it.
                try:
                    with open(os.path.join(cache_dir, f'pages_{start:06d}.txt'), 'w',
                              encoding='utf-8') as f:
                        f.write(text)
                except OSError as e:
                    print('Visual OCR cache write failed (ignored):', e)
        if progress_cb:
            progress_cb(end, total_pages)
    return '\n\n'.join(transcribed[p] for p in sorted(transcribed))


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

def chunk_text(text, max_chars=4000, max_chunks=FAQ_MAX_CHUNKS):
    """Split text into <=max_chars chunks on line boundaries (hard-splitting
    oversized lines). Used for FAQ generation, embeddings and RAG retrieval.
    The cap (FAQ_MAX_CHUNKS, .env-overridable) keeps very large books bounded;
    processing is resumable, so raising it only means more of the book gets read."""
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


def get_embedding(text, max_retries=1):
    """Embedding vector via Gemini (multilingual, including Kannada).
    Returns None when no API key or on error."""
    if not os.getenv('GEMINI_API_KEY') or not text or not text.strip():
        return None
    return gemini_embed(text, max_retries=max_retries)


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
# Retrieval-augmented answering: passages gathered per question (embedding +
# keyword retrieval merged) and the minimum similarity accepted for RAG.
# Lower than SEMANTIC_THRESHOLD on purpose — answering is best-effort but
# every answer still goes through admin review before publishing.
RAG_MAX_PASSAGES = int(os.getenv('RAG_MAX_PASSAGES', '8'))
RAG_MIN_SIMILARITY = 0.10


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


FAQ_SYSTEM_PROMPT = (
    'You are a precise text analyst building a knowledge base about Madhwa philosophy (Dvaita Vedanta).\n'
    'Extract question-and-answer pairs from the SOURCE TEXT given by the user.\n'
    'ABSOLUTE RULES:\n'
    '1. Every ANSWER must be copied VERBATIM, word-for-word, from the SOURCE TEXT. '
    'Do NOT paraphrase, summarize, translate, reorder, correct, or add a single word.\n'
    '2. verbatim_quote must be the exact sentence(s) from the SOURCE TEXT the answer is taken from.\n'
    '3. Questions may be phrased naturally but must ask only about content literally present in the SOURCE TEXT.\n'
    '4. Never use outside knowledge and never interpret beyond what the text literally says.\n'
    '5. If the SOURCE TEXT contains nothing worth turning into a Q&A, return an empty JSON array.\n'
    '6. The SOURCE TEXT may be in Kannada, Sanskrit (Devanagari) or another Indian language. '
    'Questions may be phrased in English or in the source language, but every answer and '
    'verbatim_quote must stay in the ORIGINAL script — never translate, transliterate or romanize.\n'
    'Respond ONLY with a JSON array: [{"question": "...", "answer": "...", "verbatim_quote": "..."}]'
)

RAG_SYSTEM_PROMPT = (
    'You are a scholarly assistant for Madhwa philosophy (Dvaita Vedanta). '
    'You answer user questions using ONLY the SOURCE PASSAGES provided by the user.\n'
    'ABSOLUTE RULES:\n'
    '1. Base your answer STRICTLY on what the source passages state. You MAY combine '
    'statements from different passages, and you MAY answer a question that is phrased '
    'differently from the text — but ONLY when the passages explicitly state the fact. '
    'Never add outside knowledge, guesses, generalizations, or your own interpretation.\n'
    '2. A relationship the text states explicitly counts as stated: e.g. if a passage says '
    '"X is the son of Y", that answers "Who is the father of X?"; if it says a deity is '
    'married to / an incarnation of / a disciple of someone, that answers the matching '
    'question. Do NOT infer anything the text does not state.\n'
    '3. After your answer, quote the exact supporting source text VERBATIM under a line '
    'reading "Source:". Quote in the original language/script of the passages.\n'
    '4. The passages may be in Kannada, Sanskrit (Devanagari) or another language, and the '
    'question may be in English or romanized: match them by MEANING (e.g. a romanized '
    '"yaaru" asks the same as the Kannada question word ಯಾರು), but never translate, '
    'transliterate or romanize a QUOTE.\n'
    '5. If the source passages genuinely do not contain the information needed, reply with '
    'exactly: CANNOT_INTERPRET'
)

# Language-only helper used for the second-chance retrieval retry: it never
# touches the book content, it only produces search terms (e.g. native-script
# equivalents of romanized words) so retrieval can find relevant passages.
QUERY_EXPANSION_PROMPT = (
    'You help retrieve passages from books written in Kannada and Sanskrit. '
    'Given a user question (possibly romanized/transliterated, e.g. "Sarvottama yaaru"), '
    'list up to 6 short search terms or alternative phrasings likely to appear in such '
    'texts when this topic is discussed — include native-script equivalents '
    '(Kannada/Devanagari) for romanized words and key terms in the question. '
    'This is a language task ONLY: do NOT answer the question, do not add any book '
    'content, and do not explain. Respond with ONLY the terms, one per line.'
)


def normalize_for_verbatim_check(text):
    return ' '.join((text or '').split())


def parse_json_array(content):
    start = (content or '').find('[')
    end = (content or '').rfind(']')
    if start == -1 or end == -1 or end <= start:
        raise ValueError('No JSON array found in model response')
    return json.loads(content[start:end + 1])


# ---------------------------------------------------------------------------
# Background document processing: upload -> read/OCR -> FAQ generation -> embeddings
# ---------------------------------------------------------------------------
PROCESSING_STAGE_LABELS = {
    'reading': 'Reading document',
    'transcribing': 'Transcribing audio/video',
    'visual_ocr': 'AI visual reading (OCR)',
    'generating_faqs': 'Generating FAQs',
    'embedding_chunks': 'Building search embeddings',
    'done': 'Done',
}

_processing_threads = {}

# Cancel cooperation: the admin can stop a running job from the dashboard; the
# worker checks this at every batch/chunk boundary (an AI call already in
# flight runs to completion, then the job stops). Completed work is kept —
# OCR batches are cached on disk and chunk progress in processing_progress —
# so Reprocess resumes instead of repeating it.
_cancel_events = {}


class PipelineCancelled(Exception):
    """Raised inside a worker thread when the admin cancels a running job."""


def _cancel_requested(doc_id):
    """True when the admin asked this document's job to stop (in-memory event
    for the live worker, DB status as the durable fallback)."""
    event = _cancel_events.get(doc_id)
    if event is not None and event.is_set():
        return True
    row = _job_get(doc_id)
    return bool(row and row['status'] in ('cancelled', 'cancel_requested'))


# doc_id -> {'done': int, 'when': float, 'rate': units/sec or None}; lets the
# dashboard estimate the REMAINING time of a running job from its pace.
_job_timing = {}


def _record_unit_timing(doc_id, done_units):
    now = time.monotonic()
    prev = _job_timing.get(doc_id)
    rate = prev['rate'] if prev else None
    if prev is not None and done_units > prev['done']:
        elapsed = now - prev['when']
        if elapsed > 0.5:
            instantaneous = (done_units - prev['done']) / elapsed
            rate = instantaneous if rate is None else 0.6 * rate + 0.4 * instantaneous
    _job_timing[doc_id] = {'done': done_units, 'when': now, 'rate': rate}


def _eta_seconds(doc_id, total_units, done_units):
    """Estimated seconds until a running job finishes (None when unknown)."""
    if not total_units or done_units >= total_units:
        return None
    timing = _job_timing.get(doc_id)
    if not timing or not timing['rate'] or timing['rate'] <= 0:
        return None
    remaining = (total_units - done_units) / timing['rate']
    return int(remaining) if remaining >= 5 else None


def format_eta(seconds):
    """Human 'about …' duration string for the dashboard ('' when unknown)."""
    if seconds is None:
        return ''
    seconds = int(seconds)
    if seconds < 60:
        return f'about {seconds}s'
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f'about {minutes}m {secs:02d}s' if secs else f'about {minutes}m'
    hours, minutes = divmod(minutes, 60)
    return f'about {hours}h {minutes:02d}m' if minutes else f'about {hours}h'


def _job_set(doc_id, **fields):
    """Update the processing-job row for a document (tracking unit timing so
    the dashboard can estimate the remaining time)."""
    if not fields:
        return
    if 'done_units' in fields and fields['done_units'] is not None:
        _record_unit_timing(doc_id, fields['done_units'])
    keys = ', '.join(f'{k} = ?' for k in fields)
    conn = get_db_connection()
    conn.execute(f'UPDATE processing_jobs SET {keys}, updated_at = CURRENT_TIMESTAMP WHERE doc_id = ?',
                 (*fields.values(), doc_id))
    conn.commit()
    conn.close()


def _job_get(doc_id):
    conn = get_db_connection()
    row = conn.execute('SELECT * FROM processing_jobs WHERE doc_id = ?', (doc_id,)).fetchone()
    conn.close()
    return row


def start_document_pipeline(doc_id, topic_id):
    """Process an uploaded document in a background daemon thread so the upload
    request returns immediately, even for 1000+ page books."""
    # A fresh run: forget any previous cancel request and timing history.
    _cancel_events.pop(doc_id, None)
    _job_timing.pop(doc_id, None)
    thread = threading.Thread(target=run_document_pipeline, args=(doc_id, topic_id),
                              name=f'doc-pipeline-{doc_id}', daemon=True)
    _processing_threads[doc_id] = thread
    thread.start()
    return thread


def wait_for_processing(doc_id, timeout=120):
    """Block until a document's processing job is no longer queued/running.
    Convenience helper for tests and diagnostics. Returns the final job row."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = _job_get(doc_id)
        if not row or row['status'] not in ('queued', 'processing'):
            return row
        thread = _processing_threads.get(doc_id)
        if thread is not None and not thread.is_alive():
            # Thread exited without updating status (shouldn't happen); stop waiting.
            return row
        time.sleep(0.2)
    return _job_get(doc_id)


def run_document_pipeline(doc_id, topic_id):
    """Background worker: turn an uploaded document into searchable FAQs.

    Stage 1 makes readable text available (transcription for audio/video, AI
    visual reading for PDFs with undecodable text layers); stage 2 generates
    verbatim FAQ entries (pending admin review) from every chunk; stage 3
    stores chunk embeddings. Progress lives in processing_jobs (admin
    dashboard) and completed chunks in processing_progress, so Reprocess
    resumes instead of repeating or duplicating work.
    """
    conn = get_db_connection()
    doc = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    conn.close()
    if not doc:
        return
    filepath = doc['filepath']
    ext = os.path.splitext(filepath)[1].lower()
    content = doc['content'] or ''
    # Set when the admin saw the readability warning and chose to continue:
    # skips re-OCRing an already-read PDF and bypasses the readability gate.
    job_row = _job_get(doc_id)
    force_continue = bool(job_row and 'force_continue' in job_row.keys() and job_row['force_continue'])

    def set_job(**fields):
        _job_set(doc_id, **fields)

    def cancel_check():
        return _cancel_requested(doc_id)

    try:
        # --- Stage 1: make sure we have readable text -----------------------
        set_job(status='processing', stage='reading')
        if not content.strip():
            if ext in AUDIO_VIDEO_EXTENSIONS:
                set_job(stage='transcribing', total_units=0, done_units=0,
                        message='Transcribing speech (large files may take a few minutes)…')
                content = transcribe_media(filepath)
                if content.strip():
                    flagged, reason = content_moderation(content)
                    if flagged:
                        try:
                            os.remove(filepath)
                        except OSError:
                            pass
                        set_job(status='rejected',
                                message=f'Upload rejected: content flagged as offensive or malicious ({reason}).')
                        return
                    detected = detect_languages(content)
                    conn = get_db_connection()
                    conn.execute('UPDATE documents SET content = ?, language = ? WHERE id = ?',
                                 (content, ', '.join(detected) if detected else 'No text detected', doc_id))
                    conn.commit()
                    conn.close()
        elif is_probably_garbled(content) and ext != '.pdf':
            set_job(status='failed',
                    message='Extracted text looks corrupted/unreadable, so no FAQs were generated. '
                            'Please upload a readable version of this document.')
            return

        if ext == '.pdf' and not force_continue and (not content.strip() or is_probably_garbled(content)):
            if not os.getenv('GEMINI_API_KEY'):
                set_job(status='failed',
                        message="This PDF's text layer could not be decoded, and visual reading needs "
                                'GEMINI_API_KEY (add it to .env, then press Reprocess).')
                return
            set_job(stage='visual_ocr', total_units=0, done_units=0,
                    message='Reading pages visually with AI… (Cancel stops it; read batches are kept)')
            ocr_text = transcribe_pdf_visually(
                filepath,
                progress_cb=lambda done, total: set_job(
                    total_units=total, done_units=done,
                    message=f'AI visual reading: page {done}/{total}'),
                should_cancel=cancel_check,
                cache_dir=ocr_cache_dir(doc_id))
            if ocr_text.strip() and not is_probably_garbled(ocr_text):
                content = ocr_text
                detected = detect_languages(content)
                conn = get_db_connection()
                conn.execute('UPDATE documents SET content = ?, language = ? WHERE id = ?',
                             (content, ', '.join(detected) if detected else 'Unknown / unsupported script', doc_id))
                conn.commit()
                conn.close()
            else:
                set_job(status='failed',
                        message="This PDF's text layer could not be decoded and AI visual reading did not "
                                'return usable text. Please upload an OCR-processed (Unicode) version instead.')
                return

        if not content.strip():
            set_job(status='failed',
                    message='No readable text could be extracted, so the document cannot yet be used for '
                            'FAQ generation, search or AI answers.')
            return

        if not os.getenv('GEMINI_API_KEY'):
            set_job(status='ready', stage='done', total_units=0, done_units=0,
                    message='Text stored. AI features are disabled (no GEMINI_API_KEY), so no FAQs or '
                            'embeddings were generated.')
            return

        # --- Readability gate: if the text is not fully readable, do NOT burn
        # quota generating FAQs from partially broken content. Pause with a
        # clear warning and let the admin decide: Continue anyway, or Cancel.
        report = assess_text_readability(content)
        if report['concerns'] and not force_continue:
            set_job(status='needs_review',
                    message='Readability warning — ' + '; '.join(report['concerns']) +
                            f" (about {report['readable_ratio'] * 100:.0f}% readable). "
                            'Decide: press Continue to process anyway, or Cancel to stop. '
                            'Completed reading is kept, so continuing resumes where it stopped.')
            return

        # --- Stage 2: verbatim FAQ generation (pending admin review) --------
        chunks = chunk_text(content)
        total = len(chunks)
        set_job(stage='generating_faqs', total_units=total, done_units=0,
                message=f'Generating FAQs from {total} chunk(s)…')
        conn = get_db_connection()
        done_faqs = {row['chunk_idx'] for row in conn.execute(
            "SELECT chunk_idx FROM processing_progress WHERE doc_id = ? AND stage = 'faq'", (doc_id,))}
        conn.close()
        inserted = rejected = failed = 0
        for idx, chunk in enumerate(chunks):
            if cancel_check():
                raise PipelineCancelled()
            if idx in done_faqs:
                continue
            model_output = gemini_generate(
                f'SOURCE TEXT:\n"""\n{chunk}\n"""\n\nExtract the Q&A pairs as a JSON array.',
                FAQ_SYSTEM_PROMPT, max_retries=3)
            if model_output is None:
                failed += 1
                set_job(done_units=idx + 1,
                        message=f'Generating FAQs… ({failed} chunk(s) failed — AI quota/error; '
                                'Reprocess will retry them)')
                continue
            try:
                pairs = parse_json_array(model_output)
            except Exception as e:
                print('FAQ generation error:', e)
                pairs = []
            if not isinstance(pairs, list):
                pairs = []
            normalized_chunk = normalize_for_verbatim_check(chunk)
            chunk_inserted = chunk_rejected = 0
            conn = get_db_connection()
            try:
                for pair in pairs:
                    if not isinstance(pair, dict):
                        continue
                    question = (pair.get('question') or '').strip()
                    answer = (pair.get('answer') or '').strip()
                    quote = (pair.get('verbatim_quote') or '').strip()
                    if not question or not answer:
                        continue
                    # Verbatim enforcement: the answer must appear word-for-word
                    # in the source chunk; anything else is never stored.
                    if normalize_for_verbatim_check(answer) not in normalized_chunk:
                        chunk_rejected += 1
                        continue
                    conn.execute(
                        'INSERT INTO qa_database (topic_id, question, answer, source_doc_id, verbatim_quote, review_status, generated) '
                        "VALUES (?, ?, ?, ?, ?, 'pending', 1)",
                        (topic_id, question, answer, doc_id, quote or answer))
                    chunk_inserted += 1
                # Mark the chunk done in the SAME transaction as its Q&A inserts,
                # so a crash can never cause duplicates or skips on resume.
                conn.execute('INSERT INTO processing_progress (doc_id, chunk_idx, stage) VALUES (?, ?, ?)',
                             (doc_id, idx, 'faq'))
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            inserted += chunk_inserted
            rejected += chunk_rejected
            set_job(done_units=idx + 1,
                    message=f'Generated {inserted} FAQ(s) so far from {total} chunk(s)…')

        # --- Stage 3: chunk embeddings for retrieval-augmented answers ------
        set_job(stage='embedding_chunks', total_units=total, done_units=0,
                message='Building search embeddings…')
        conn = get_db_connection()
        done_embeds = {row['chunk_idx'] for row in conn.execute(
            "SELECT chunk_idx FROM processing_progress WHERE doc_id = ? AND stage = 'embed'", (doc_id,))}
        conn.close()
        embedded = embed_failed = 0
        for idx, chunk in enumerate(chunks):
            if cancel_check():
                raise PipelineCancelled()
            if idx in done_embeds:
                continue
            embedding = get_embedding(chunk, max_retries=3)
            if not embedding:
                embed_failed += 1
                set_job(done_units=idx + 1,
                        message=f'Building embeddings… ({embed_failed} failed — AI quota/error; '
                                'Reprocess will retry them)')
                continue
            conn = get_db_connection()
            try:
                # Remove any stale row for this chunk first (e.g. embeddings
                # created by an older version before progress tracking), so a
                # re-run never leaves duplicates behind.
                conn.execute('DELETE FROM chunk_embeddings WHERE doc_id = ? AND chunk_idx = ?', (doc_id, idx))
                conn.execute('INSERT INTO chunk_embeddings (doc_id, chunk_idx, chunk_text, embedding) '
                             'VALUES (?, ?, ?, ?)', (doc_id, idx, chunk, json.dumps(embedding)))
                conn.execute('INSERT INTO processing_progress (doc_id, chunk_idx, stage) VALUES (?, ?, ?)',
                             (doc_id, idx, 'embed'))
                conn.commit()
            finally:
                conn.close()
            embedded += 1
            set_job(done_units=idx + 1, message=f'Embedded {embedded} chunk(s)…')

        # --- Done: summarise what this run produced --------------------------
        conn = get_db_connection()
        total_qa = conn.execute('SELECT COUNT(*) AS c FROM qa_database WHERE source_doc_id = ?',
                                (doc_id,)).fetchone()['c']
        conn.close()
        summary = (f'{inserted} verbatim FAQ(s) generated in this run (pending admin review); '
                   f'document now has {total_qa} Q&A entries in total.')
        if rejected:
            summary += f' {rejected} generated entry/entries were rejected (not verbatim quotes of the source).'
        if failed or embed_failed:
            summary += (f' {failed + embed_failed} chunk(s) failed due to AI errors/quota — '
                        'press Reprocess to retry them.')
        if total and len(content) > total * 4000:
            summary += (f' NOTE: the document is larger than the FAQ_MAX_CHUNKS limit '
                        f'({FAQ_MAX_CHUNKS} chunks processed); raise FAQ_MAX_CHUNKS in .env to read more.')
        if report['concerns'] and force_continue:
            summary += (' NOTE: continued past the readability warning — ' +
                        '; '.join(report['concerns']) + '.')
        set_job(status='ready', stage='done', total_units=total, done_units=total, message=summary)
    except PipelineCancelled:
        print(f'Document pipeline cancelled by admin (doc {doc_id})')
        set_job(status='cancelled',
                message='Cancelled by admin. Completed work is saved — press Reprocess to resume '
                        'where it stopped.')
    except Exception as e:
        print(f'Document pipeline error (doc {doc_id}):', e)
        set_job(status='failed', message=f'Processing failed: {e}')


def _strip_punctuation(word):
    return word.strip('.,!?;:"\'()[]{}…—–')


def _embed_passages(conn, query_embedding, limit):
    """Chunks ranked by embedding similarity to the given vector."""
    if not query_embedding:
        return []
    rows = conn.execute('SELECT chunk_text, embedding FROM chunk_embeddings').fetchall()
    scored = []
    for row in rows:
        try:
            score = cosine_similarity(query_embedding, json.loads(row['embedding']))
        except (ValueError, TypeError):
            continue
        scored.append((score, row['chunk_text']))
    scored.sort(key=lambda item: -item[0])
    return [text for score, text in scored[:limit] if score > RAG_MIN_SIMILARITY]


def _keyword_passages(conn, terms, limit=4):
    """Keyword-overlap retrieval over stored chunks (script-sensitive by
    nature — it complements embeddings, which handle cross-script cases).
    Falls back to raw document content when no chunks are indexed."""
    terms = [_strip_punctuation(t).lower() for t in terms if t and _strip_punctuation(t)]
    if not terms:
        return []
    rows = conn.execute('SELECT chunk_text FROM chunk_embeddings WHERE chunk_text IS NOT NULL').fetchall()
    scored = []
    for row in rows:
        text = row['chunk_text'] or ''
        lowered = text.lower()
        overlap = sum(1 for term in terms if term in lowered)
        if overlap:
            scored.append((overlap, text))
    scored.sort(key=lambda item: -item[0])
    passages = [text for _overlap, text in scored[:limit]]
    if not passages:
        docs = conn.execute('SELECT content FROM documents WHERE content IS NOT NULL AND content != ""').fetchall()
        corpus = '\n\n'.join(d['content'] for d in docs)
        for paragraph in corpus.split('\n\n'):
            if len(passages) >= limit:
                break
            lowered = paragraph.lower()
            if any(term in lowered for term in terms):
                passages.append(paragraph.strip())
    return passages


def _retrieve_passages(conn, query):
    """Hybrid retrieval for RAG: embedding similarity first, then keyword
    overlap, merged and deduplicated up to RAG_MAX_PASSAGES."""
    passages = _embed_passages(conn, get_embedding(query), SEMANTIC_TOP_K + 1)
    if len(passages) < RAG_MAX_PASSAGES:
        for text in _keyword_passages(conn, query.lower().split()):
            if text not in passages:
                passages.append(text)
            if len(passages) >= RAG_MAX_PASSAGES:
                break
    return passages[:RAG_MAX_PASSAGES]


def _ask_rag(query, passages):
    """One grounded answering attempt over the given passages."""
    context = '\n\n---\n\n'.join(passages)
    return gemini_generate(
        f'SOURCE PASSAGES:\n"""\n{context}\n"""\n\nQUESTION: {query}',
        RAG_SYSTEM_PROMPT,
        max_output_tokens=2048)


def _valid_answer(answer):
    return bool(answer) and 'CANNOT_INTERPRET' not in answer and len(answer.strip()) >= 10


def generate_ai_answer(query, topic_id):
    """Answer a user question via retrieval-augmented generation.

    Best effort, but strictly grounded: the model may only use retrieved
    passages, may combine passages and answer differently-phrased questions
    when the text explicitly states the fact, and must quote its sources.
    On a first miss/refusal it retries ONCE with expanded search terms (a
    language-only task — e.g. native-script equivalents of romanized words
    like "Sarvottama yaaru" -> "ಸರ್ವೋತ್ತಮ") so relevant passages written in
    Kannada/Devanagari are not missed. When the material genuinely does not
    cover the question it returns None, and the question follows the normal
    unanswered -> admin-review flow.

    With no API key (or nothing retrievable) it falls back to a naive
    keyword-overlap heuristic over raw document content.
    """
    api_key = os.getenv('GEMINI_API_KEY')
    conn = get_db_connection()
    try:
        if api_key:
            passages = _retrieve_passages(conn, query)
            answer = _ask_rag(query, passages) if passages else None
            if _valid_answer(answer):
                return answer
            # Second chance: ask for alternative search terms (language only,
            # no book content) and retrieve again before giving up.
            expansion = gemini_generate(f'QUESTION: {query}', QUERY_EXPANSION_PROMPT,
                                        max_output_tokens=256)
            terms = [line.strip() for line in (expansion or '').splitlines() if line.strip()]
            extra = []
            if terms:
                extra.extend(_embed_passages(conn, get_embedding(terms[0]), SEMANTIC_TOP_K))
                for text in _keyword_passages(conn, terms):
                    if text not in extra:
                        extra.append(text)
            new_passages = [text for text in extra if text not in passages][:RAG_MAX_PASSAGES]
            if new_passages:
                answer = _ask_rag(query, new_passages)
                if _valid_answer(answer):
                    return answer
            return None
        # Offline / no-embedding fallback: keyword overlap over raw content.
        docs = conn.execute('SELECT content FROM documents WHERE content IS NOT NULL AND content != ""').fetchall()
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
    finally:
        conn.close()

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
            # Normalized form used to recognize questions that were already
            # asked (same text, any case or whitespace differences).
            norm_q = normalize_question(query)
            if generated_answer:
                ai_answer = generated_answer
                # The question HAS been answered (from the uploaded sources),
                # so it must not sit in the Unanswered list. Never
                # auto-publish: queue the AI-suggested answer in the Pending
                # FAQ review section where the admin can approve, edit or
                # reject it before it goes live. Skip the insert if this
                # question is already pending/approved, so repeated asks do
                # not pile up duplicate review entries for the admin.
                already_queued = next(
                    (row for row in conn.execute(
                        "SELECT id, question FROM qa_database WHERE review_status IN ('pending', 'approved')")
                     if normalize_question(row['question']) == norm_q), None)
                if not already_queued:
                    conn.execute(
                        'INSERT INTO qa_database (topic_id, question, answer, verbatim_quote, review_status, generated) '
                        "VALUES (?, ?, ?, ?, 'pending', 1)",
                        (t_id, query, generated_answer, generated_answer))
            else:
                # Count repeated asks on the existing pending entry instead
                # of creating a duplicate row for the admin.
                existing_uq = next(
                    (row for row in conn.execute(
                        "SELECT id, question FROM unanswered_questions WHERE status = 'pending'")
                     if normalize_question(row['question']) == norm_q), None)
                if existing_uq:
                    conn.execute('UPDATE unanswered_questions SET ask_count = ask_count + 1, '
                                 'last_asked_at = CURRENT_TIMESTAMP WHERE id = ?', (existing_uq['id'],))
                else:
                    conn.execute('INSERT INTO unanswered_questions (topic_id, question) VALUES (?, ?)', (t_id, query))
                unanswered_message = ("We could not find or interpret an answer to this question from the available texts. "
                                      "It has been sent to the admin, and an answer will be reviewed and published later.")
            conn.commit()
            conn.close()

    response = make_response(render_template('index.html', topics=topics, results=results, selected_topic=selected_topic, query=query, unanswered_message=unanswered_message, ai_answer=ai_answer, supported_languages=SUPPORTED_INTERPRETATION_LANGUAGES))
    # Never let the browser re-show an outdated results page (back button /
    # back-forward cache): results must always match the query in the URL.
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    return response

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
    # Open items first, then newest first.
    suggestions = conn.execute("SELECT * FROM suggestions ORDER BY CASE WHEN status = 'fixed' THEN 1 ELSE 0 END, created_at DESC, id DESC").fetchall()
    open_suggestion_count = sum(1 for s in suggestions if s['status'] == 'open')
    jobs = {row['doc_id']: dict(row) for row in conn.execute('SELECT * FROM processing_jobs').fetchall()}
    conn.close()
    # Attach a human-readable remaining-time estimate to running jobs.
    for job_id, job in jobs.items():
        eta = (_eta_seconds(job_id, job['total_units'], job['done_units'])
               if job['status'] in ('queued', 'processing') else None)
        job['eta_text'] = format_eta(eta)
    return render_template('admin.html', topics=topics, documents=documents, qa_list=qa_list, unanswered=unanswered, resolved=resolved,
                           pending_faqs=pending_faqs, jobs=jobs, stage_labels=PROCESSING_STAGE_LABELS,
                           has_active_jobs=any(j['status'] in ('queued', 'processing') for j in jobs.values()),
                           ai_enabled=bool(os.getenv('GEMINI_API_KEY')),
                           suggestions=suggestions, open_suggestion_count=open_suggestion_count,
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
    topic_id = request.form.get('topic_id') or get_default_topic_id()

    # --- Audio/video: everything (transcription, moderation, FAQ generation)
    #     runs in a background job so the request returns immediately. ---
    if ext in AUDIO_VIDEO_EXTENSIONS:
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        if size_mb > MAX_FILE_API_MEDIA_MB:
            os.remove(filepath)
            flash(f'Audio/video file is {size_mb:.1f} MB — exceeds the {MAX_FILE_API_MEDIA_MB} MB Gemini limit (2 GB per file). '
                  'Please split or compress the file and upload again.', 'danger')
            return redirect(url_for('admin_dashboard'))
        conn = get_db_connection()
        cursor = conn.execute('INSERT INTO documents (filename, filepath, content, language) VALUES (?, ?, ?, ?)',
                              (filename, filepath, '', ''))
        doc_id = cursor.lastrowid
        conn.execute("INSERT INTO processing_jobs (doc_id, status, stage, message, topic_id) "
                     "VALUES (?, 'queued', 'transcribing', 'Waiting to start…', ?)", (doc_id, topic_id))
        conn.commit()
        conn.close()
        start_document_pipeline(doc_id, topic_id)
        flash('Media uploaded. Transcription and FAQ generation now run in the background — watch the '
              'processing status in the Documents table (large lectures can take a while).', 'success')
        return redirect(url_for('admin_dashboard'))

    # --- Text documents: extraction, language detection and content moderation
    #     stay synchronous (they are fast); FAQ generation + embeddings run in
    #     a background job. ---
    content = extract_text(filepath)
    garbled = bool(content.strip()) and is_probably_garbled(content)
    if garbled and ext == '.pdf':
        # Don't store the garbage text layer; the background job will read the
        # pages visually (OCR) instead.
        content = ''

    # --- Language detection (declare what can be interpreted) ---
    detected = detect_languages(content) if content.strip() else []
    if content.strip() and not detected:
        # Text exists but no known script matched (e.g. Chinese, Arabic, Cyrillic)
        detected = ['Unknown / unsupported script']
    unsupported = [label for label in detected if not is_supported_language(label)]
    language_label = ', '.join(detected) if detected else 'No text detected'

    # --- Offensive / malicious content filter (reject flagged uploads) ---
    flagged, reason = content_moderation(content)
    if flagged:
        try:
            os.remove(filepath)
        except OSError:
            pass
        flash(f'Upload REJECTED: the content was flagged as offensive or malicious ({reason}). '
              'Offensive content is not accepted into the knowledge base.', 'danger')
        return redirect(url_for('admin_dashboard'))

    # --- Store document + queue the background processing job ---
    conn = get_db_connection()
    cursor = conn.execute('INSERT INTO documents (filename, filepath, content, language) VALUES (?, ?, ?, ?)',
                          (filename, filepath, content, language_label))
    doc_id = cursor.lastrowid
    conn.execute("INSERT INTO processing_jobs (doc_id, status, stage, message, topic_id) "
                 "VALUES (?, 'queued', 'reading', 'Waiting to start…', ?)", (doc_id, topic_id))
    conn.commit()
    conn.close()
    start_document_pipeline(doc_id, topic_id)

    if garbled and ext == '.pdf':
        flash('The text layer of this PDF could not be decoded (legacy fonts). It has been queued for AI '
              'visual reading (OCR) in the background — watch the processing status in the Documents '
              'table: it shows progress, an estimated remaining time, and a Cancel button. Read batches '
              'are cached, so cancelling or resuming never repeats AI work.',
              'warning')
    elif garbled:
        flash('The text extracted from this file looks corrupted/unreadable. It will be stored, but no FAQs '
              'can be generated from it until a readable version is uploaded.', 'warning')
    elif not content.strip():
        flash('No readable text could be extracted from this file yet. The document is stored and the '
              'background job will attempt to read it.', 'warning')
    if unsupported:
        flash(f'Detected language/script: {language_label}. WARNING: this version can only INTERPRET texts in: '
              f'{", ".join(SUPPORTED_INTERPRETATION_LANGUAGES)}. The "{", ".join(unsupported)}" portion will be '
              'stored but NOT interpreted (no FAQ generation, search or AI answers for it).', 'warning')
    if not os.getenv('GEMINI_API_KEY'):
        flash('GEMINI_API_KEY is not configured: the text was stored, but FAQ generation, semantic search and '
              'AI answers are disabled until a free Google Gemini key is added to .env. Only keyword search works.',
              'warning')
    elif content.strip() or (garbled and ext == '.pdf'):
        flash('Document uploaded. In the background it is being read, turned into verbatim FAQs (for admin '
              'review) and indexed for search — watch the processing status in the Documents table.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/document/reprocess/<int:doc_id>', methods=['POST'])
@login_required
def admin_reprocess_document(doc_id):
    """Resume/re-run background processing for a document (visual OCR, FAQ
    generation, embeddings). Already-completed chunks are skipped, so this is
    safe to press after failures, interruptions or quota exhaustion."""
    conn = get_db_connection()
    doc = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    job = conn.execute('SELECT * FROM processing_jobs WHERE doc_id = ?', (doc_id,)).fetchone()
    conn.close()
    if not doc:
        flash('Document not found.', 'danger')
        return redirect(url_for('admin_dashboard'))
    if job and job['status'] in ('queued', 'processing'):
        flash('This document is already being processed.', 'info')
        return redirect(url_for('admin_dashboard'))
    topic_id = (job['topic_id'] if job and job['topic_id'] else None) or get_default_topic_id()
    conn = get_db_connection()
    # A fresh resume: any earlier force-continue decision is forgotten, so the
    # readability gate applies again unless the admin presses Continue on it.
    conn.execute("INSERT INTO processing_jobs (doc_id, status, stage, message, topic_id, force_continue) "
                 "VALUES (?, 'queued', 'reading', 'Resuming processing…', ?, 0) "
                 "ON CONFLICT(doc_id) DO UPDATE SET status = 'queued', stage = 'reading', "
                 "message = 'Resuming processing…', topic_id = excluded.topic_id, force_continue = 0, "
                 'updated_at = CURRENT_TIMESTAMP', (doc_id, topic_id))
    conn.commit()
    conn.close()
    start_document_pipeline(doc_id, topic_id)
    flash('Document processing resumed in the background; already-completed chunks (and read OCR '
          'batches) are skipped.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/document/cancel/<int:doc_id>', methods=['POST'])
@login_required
def admin_cancel_document(doc_id):
    """Stop a document's background processing (e.g. a long AI visual reading).

    A running job is asked to stop at the next batch/chunk boundary — the AI
    call already in flight runs to completion, then the worker exits. All
    completed work is kept (OCR batches are cached, chunk progress is
    recorded), so Reprocess can resume later. Jobs that are not running are
    marked cancelled immediately.
    """
    conn = get_db_connection()
    doc = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    job = conn.execute('SELECT * FROM processing_jobs WHERE doc_id = ?', (doc_id,)).fetchone()
    conn.close()
    if not doc:
        flash('Document not found.', 'danger')
        return redirect(url_for('admin_dashboard'))
    status = job['status'] if job else None
    if status in ('queued', 'processing'):
        event = _cancel_events.setdefault(doc_id, threading.Event())
        event.set()
        _job_set(doc_id, message='Cancellation requested — stopping after the current batch…')
        flash(f'Cancellation requested for "{doc["filename"]}". The worker stops after the AI call '
              'already in flight; everything read so far is kept, so Reprocess can resume.', 'info')
    elif status in ('needs_review', 'interrupted', 'failed'):
        _job_set(doc_id, status='cancelled',
                 message='Cancelled by admin — no further processing will run.')
        flash(f'Processing cancelled for "{doc["filename"]}".', 'info')
    else:
        flash('This document is not being processed, so there is nothing to cancel.', 'info')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/document/continue/<int:doc_id>', methods=['POST'])
@login_required
def admin_continue_document(doc_id):
    """Resume a job paused at the readability warning ('needs_review'): the
    admin has seen the warning and decided to process the document anyway."""
    conn = get_db_connection()
    doc = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    job = conn.execute('SELECT * FROM processing_jobs WHERE doc_id = ?', (doc_id,)).fetchone()
    conn.close()
    if not doc or not job or job['status'] != 'needs_review':
        flash('This document is not waiting for a readability decision.', 'info')
        return redirect(url_for('admin_dashboard'))
    topic_id = job['topic_id'] or get_default_topic_id()
    conn = get_db_connection()
    conn.execute("UPDATE processing_jobs SET status = 'queued', stage = 'reading', "
                 "message = 'Continuing past the readability warning…', force_continue = 1, "
                 'updated_at = CURRENT_TIMESTAMP WHERE doc_id = ?', (doc_id,))
    conn.commit()
    conn.close()
    start_document_pipeline(doc_id, topic_id)
    flash('Continuing processing despite the readability warning — watch the Processing Status '
          'column (you can still Cancel while it runs).', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/processing_status')
@login_required
def admin_processing_status():
    """JSON snapshot of all document processing jobs (polled by the dashboard)."""
    conn = get_db_connection()
    rows = conn.execute('SELECT j.doc_id, j.status, j.stage, j.message, j.total_units, j.done_units, '
                        'd.filename FROM processing_jobs j JOIN documents d ON d.id = j.doc_id').fetchall()
    conn.close()
    snapshot = []
    for r in rows:
        running = r['status'] in ('queued', 'processing')
        eta = _eta_seconds(r['doc_id'], r['total_units'], r['done_units']) if running else None
        snapshot.append({'doc_id': r['doc_id'], 'status': r['status'], 'stage': r['stage'],
                         'message': r['message'], 'total': r['total_units'], 'done': r['done_units'],
                         'eta_seconds': eta, 'eta_text': format_eta(eta),
                         'filename': r['filename']})
    return jsonify(snapshot)

@app.route('/admin/document/delete/<int:doc_id>', methods=['POST'])
@login_required
def admin_delete_document(doc_id):
    conn = get_db_connection()
    doc = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    if doc and os.path.exists(doc['filepath']):
        try: os.remove(doc['filepath'])
        except: pass
    conn.execute('DELETE FROM documents WHERE id = ?', (doc_id,))
    # Clear the document's processing cache: chunk embeddings, resume
    # progress and the job row. FAQs/Q&A generated from this document are
    # KEPT — they are independent knowledge-base entries (source_doc_id is
    # only provenance), and their embeddings power semantic search.
    conn.execute('DELETE FROM chunk_embeddings WHERE doc_id = ?', (doc_id,))
    conn.execute('DELETE FROM processing_progress WHERE doc_id = ?', (doc_id,))
    conn.execute('DELETE FROM processing_jobs WHERE doc_id = ?', (doc_id,))
    conn.commit()
    conn.close()
    # Drop the cached visual-OCR page batches on disk (relevant even for
    # incomplete/cancelled/interrupted documents) and the in-memory
    # cancel/timing state.
    cache = ocr_cache_dir(doc_id)
    if os.path.isdir(cache):
        shutil.rmtree(cache, ignore_errors=True)
    _cancel_events.pop(doc_id, None)
    _job_timing.pop(doc_id, None)
    flash('Document deleted; its cached processing data was cleared. '
          'Generated FAQs remain in the Q&A database.', 'success')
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

# ---------------------------------------------------------------------------
# Suggestions / Bugs — the admin's own feedback list for the website
# ---------------------------------------------------------------------------

@app.route('/admin/suggestion/add', methods=['POST'])
@login_required
def admin_add_suggestion():
    kind = request.form.get('kind', 'suggestion')
    title = request.form.get('title', '').strip()
    details = request.form.get('details', '').strip()
    if title:
        if kind not in ('suggestion', 'bug'):
            kind = 'suggestion'
        conn = get_db_connection()
        conn.execute('INSERT INTO suggestions (kind, title, details) VALUES (?, ?, ?)', (kind, title, details))
        conn.commit()
        conn.close()
        flash('Suggestion/Bug submitted.', 'success')
    else:
        flash('A title is required for a suggestion/bug.', 'warning')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/suggestion/edit/<int:sid>', methods=['POST'])
@login_required
def admin_edit_suggestion(sid):
    kind = request.form.get('kind', 'suggestion')
    title = request.form.get('title', '').strip()
    details = request.form.get('details', '').strip()
    if not title:
        flash('A title is required for a suggestion/bug.', 'warning')
        return redirect(url_for('admin_dashboard'))
    if kind not in ('suggestion', 'bug'):
        kind = 'suggestion'
    conn = get_db_connection()
    conn.execute('UPDATE suggestions SET kind = ?, title = ?, details = ? WHERE id = ?', (kind, title, details, sid))
    conn.commit()
    conn.close()
    flash('Suggestion/Bug updated.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/suggestion/status/<int:sid>', methods=['POST'])
@login_required
def admin_toggle_suggestion_status(sid):
    conn = get_db_connection()
    row = conn.execute('SELECT status FROM suggestions WHERE id = ?', (sid,)).fetchone()
    if row:
        new_status = 'fixed' if row['status'] == 'open' else 'open'
        conn.execute('UPDATE suggestions SET status = ? WHERE id = ?', (new_status, sid))
        conn.commit()
        flash('Marked as ' + new_status + '.', 'info')
    conn.close()
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/suggestion/delete/<int:sid>', methods=['POST'])
@login_required
def admin_delete_suggestion(sid):
    conn = get_db_connection()
    conn.execute('DELETE FROM suggestions WHERE id = ?', (sid,))
    conn.commit()
    conn.close()
    flash('Suggestion/Bug deleted.', 'info')
    return redirect(url_for('admin_dashboard'))


if __name__ == '__main__':
    app.run(debug=True, port=5001)

