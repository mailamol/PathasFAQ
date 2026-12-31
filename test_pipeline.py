# -*- coding: utf-8 -*-
"""End-to-end smoke test for the PathasFAQ pipeline (run without an API key)."""
import io
import os

os.environ['GEMINI_API_KEY'] = ''  # simulate unconfigured AI features
import app as m

m.app.config['WTF_CSRF_ENABLED'] = False
m.app.config['TESTING'] = True

client = m.app.test_client()

# --- 0. Login ---
r = client.post('/login', data={'username': 'admin', 'password': 'admin123'}, follow_redirects=True)
assert r.status_code == 200 and 'Admin Panel'.encode() in r.data, 'login failed'
print('1. LOGIN OK')

# --- 1. Migration sanity ---
conn = m.get_db_connection()
qa_cols = [x['name'] for x in conn.execute('PRAGMA table_info(qa_database)').fetchall()]
doc_cols = [x['name'] for x in conn.execute('PRAGMA table_info(documents)').fetchall()]
job_cols = [x['name'] for x in conn.execute('PRAGMA table_info(processing_jobs)').fetchall()]
tables = [x['name'] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
conn.close()
assert {'review_status', 'verbatim_quote', 'generated', 'source_doc_id'} <= set(qa_cols), qa_cols
assert 'language' in doc_cols, doc_cols
assert 'force_continue' in job_cols, job_cols
assert {'qa_embeddings', 'chunk_embeddings'} <= set(tables), tables
assert {'processing_jobs', 'processing_progress'} <= set(tables), tables
print('2. MIGRATIONS OK')

# --- 2. Unit checks ---
assert m.detect_languages('ಜ್ಞಾನವು ಬಹು ಮುಖ್ಯವಾದದ್ದು. ಜ್ಞಾನವು ಬಹು ಮುಖ್ಯವಾದದ್ದು. ಜ್ಞಾನವು ಬಹು ಮುಖ್ಯವಾದದ್ದು.') == ['Kannada']
assert m.is_supported_language('Kannada') and not m.is_supported_language('Unknown / unsupported script')
flagged, reason = m.content_moderation('go kill yourself now')
assert flagged and 'blocked terms' in reason
assert not m.content_moderation('ಜ್ಞಾನ, ಭಕ್ತಿ ಮತ್ತು ಸಾಧನ')[0]
chunks = m.chunk_text('line one\nline two\n' * 60)
assert chunks and max(len(c) for c in chunks) <= 4000
assert m.parse_json_array('```json\n[{"a": 1}]\n```') == [{'a': 1}]
assert m.normalize_for_verbatim_check('a  b\n c') == 'a b c'
# Garbled (mis-decoded legacy-font) text detection used for the OCR fallback
garbled_sample = ('{\\"Ä\\"X\\"R\\"X`pT"qZ^"O"o BpøSP"X"p"p - 38\ndrX"QpS"SQO"rP"êW"Bp\\"OT"pQpE"pY"ê{\\"Z{E"O"# ' * 25)
assert m.is_probably_garbled(garbled_sample), 'garbled legacy-font extract not detected'
assert not m.is_probably_garbled('ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. ಭಗವಂತನು ಸರ್ವಜ್ಞನು. ' * 40)
assert not m.is_probably_garbled('The quick brown fox jumps over the lazy dog. ' * 200)
assert not m.is_probably_garbled('Le naïve résumé français est très récent à l’ère du développement. ' * 100)
# Sanskrit labeling: Devanagari with classical markers upgrades the combined label
sanskrit_text = '॥ इति ॥\n' + ('इति उवाच श्लोक नमः इदम् अस्मिन् ' * 10) + '\n॥ इति ॥'
assert m.detect_languages(sanskrit_text)[0] == 'Sanskrit', m.detect_languages(sanskrit_text)
assert m.is_supported_language('Sanskrit')
# Stray Latin letters inside an Indic book must NOT mislabel it as English / Latin
mixed = ('ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. ' * 50) + ('x' * 25)
assert 'English / Latin' not in m.detect_languages(mixed), m.detect_languages(mixed)
assert 'English / Latin' in m.detect_languages('The quick brown fox jumps over the lazy dog. ' * 10)
# Readability assessment drives the "continue or cancel?" warning gate
report = m.assess_text_readability('ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. ' * 500)
assert not report['concerns'] and report['readable_ratio'] == 1.0, report
report = m.assess_text_readability('Le naïve résumé français est très récent. ' * 100)
assert not report['concerns'], report
report = m.assess_text_readability('这是中文测试文本内容用于检测不受支持的书写系统。' * 200)
assert report['concerns'] and report['unreadable_ratio'] > 0.05, report
report = m.assess_text_readability('A readable page.\n[ILLEGIBLE]\nAnother page.')
assert report['illegible_pages'] == 1 and report['concerns'], report
assert m.assess_text_readability(garbled_sample)['concerns']
# Remaining-time (ETA) formatting for the dashboard
assert m.format_eta(None) == ''
assert m.format_eta(45) == 'about 45s'
assert m.format_eta(125) == 'about 2m 05s'
assert m.format_eta(3600) == 'about 1h'
assert m.format_eta(7540) == 'about 2h 05m'
print('3. UNIT CHECKS OK (detection, sanskrit, moderation, chunking, json, verbatim, garbled-text, readability, eta)')

# --- 3. Upload clean Kannada text (no API key -> stored, warnings, no FAQs) ---
kannada_text = 'ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. ಭಗವಂತನು ಸರ್ವಜ್ಞನು. ಜೀವಾತ್ಮ ಅನಾದಿ ಮತ್ತು ಅನಂತ.'
conn = m.get_db_connection()
qa_before = conn.execute('SELECT COUNT(*) c FROM qa_database').fetchone()['c']
conn.close()
r = client.post('/admin/document/upload',
                data={'document': (io.BytesIO(kannada_text.encode('utf-8')), 'kannada_text.txt'),
                      'topic_id': '1'},
                content_type='multipart/form-data', follow_redirects=True)
assert r.status_code == 200
conn = m.get_db_connection()
doc = conn.execute('SELECT * FROM documents ORDER BY id DESC LIMIT 1').fetchone()
assert doc and doc['language'] == 'Kannada'
job = m.wait_for_processing(doc['id'], timeout=30)
assert job and job['status'] == 'ready', f'background job did not finish: {dict(job) if job else None}'
assert conn.execute('SELECT COUNT(*) c FROM qa_database').fetchone()['c'] == qa_before, 'FAQs must not be generated without API key'
conn.close()
assert 'GEMINI_API_KEY is not configured'.encode() in r.data
print('4. KANNADA UPLOAD OK (stored, language detected, background job ready, no-key warning shown)')

# --- 4. Upload offensive text -> rejected, file removed ---
r = client.post('/admin/document/upload',
                data={'document': (io.BytesIO(b'you are a nigger, go kill yourself'), 'bad.txt'),
                      'topic_id': '1'},
                content_type='multipart/form-data', follow_redirects=True)
assert b'Upload REJECTED' in r.data
conn = m.get_db_connection()
assert conn.execute("SELECT COUNT(*) c FROM documents WHERE filename='bad.txt'").fetchone()['c'] == 0
conn.close()
assert not os.path.exists(os.path.join(m.app.config['UPLOAD_FOLDER'], 'bad.txt'))
print('5. OFFENSIVE CONTENT REJECTED OK')

# --- 5. Upload unsupported-script text (Chinese) -> stored with warning ---
chinese = '这是中文测试文本内容用于检测不受支持的书写系统的情况发生在这里' * 3
r = client.post('/admin/document/upload',
                data={'document': (io.BytesIO(chinese.encode('utf-8')), 'chinese.txt'),
                      'topic_id': '1'},
                content_type='multipart/form-data', follow_redirects=True)
assert 'NOT interpreted'.encode() in r.data
conn = m.get_db_connection()
doc = conn.execute("SELECT * FROM documents WHERE filename='chinese.txt'").fetchone()
assert doc and doc['language'] == 'Unknown / unsupported script'
conn.close()
print('6. UNSUPPORTED SCRIPT WARNING OK')

# --- 6. Unsupported file type (.mov) -> rejected ---
r = client.post('/admin/document/upload',
                data={'document': (io.BytesIO(b'x' * 100), 'movie.mov')},
                content_type='multipart/form-data', follow_redirects=True)
assert b'Unsupported file type' in r.data
print('7. UNSUPPORTED MEDIA TYPE REJECTED OK')

# --- 7. Approved vs pending Q&A visibility in search ---
conn = m.get_db_connection()
cur = conn.execute("INSERT INTO qa_database (topic_id, question, answer, review_status, verbatim_quote) VALUES (1, ?, ?, 'approved', ?)",
                   ('ಜ್ಞಾನವು ಏನು?', 'ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ.', 'ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ.'))
approved_id = cur.lastrowid
conn.execute("INSERT INTO qa_database (topic_id, question, answer, review_status) VALUES (1, 'ಗೂಢ ಪ್ರಶ್ನೆ', 'ಗೂಢ ಉತ್ತರ', 'pending')")
conn.commit()
conn.close()

r = client.get('/?q=' + 'ಜ್ಞಾನವು ಏನು?')
assert 'ಮೋಕ್ಷ'.encode() in r.data, 'approved Q&A not found via keyword fallback'
assert 'ಗೂಢ ಉತ್ತರ'.encode() not in r.data, 'PENDING entry leaked into search!'
print('8. SEARCH OK (approved found, pending hidden from users)')

# --- 8. Approve + reject workflow ---
r = client.post(f'/admin/qa/approve/{approved_id}', follow_redirects=True)
assert r.status_code == 200
conn = m.get_db_connection()
assert conn.execute('SELECT review_status FROM qa_database WHERE id = ?', (approved_id,)).fetchone()['review_status'] == 'approved'
prow = conn.execute("SELECT id FROM qa_database WHERE review_status='pending' LIMIT 1").fetchone()
conn.close()
if prow:
    client.post(f'/admin/qa/reject/{prow["id"]}', follow_redirects=True)
    conn = m.get_db_connection()
    assert conn.execute('SELECT review_status FROM qa_database WHERE id = ?', (prow['id'],)).fetchone()['review_status'] == 'rejected'
    conn.close()
print('9. APPROVE/REJECT WORKFLOW OK')

# --- 9. Dashboard + home render ---
r = client.get('/admin')
assert r.status_code == 200 and b'Pending FAQ Review' in r.data and b'AI features are disabled' in r.data
r = client.get('/')
assert r.status_code == 200 and b'Search understands' in r.data
print('10. PAGES RENDER OK')

# --- cleanup test artifacts ---
conn = m.get_db_connection()
conn.execute("DELETE FROM processing_progress WHERE doc_id IN (SELECT id FROM documents WHERE filename IN ('kannada_text.txt','chinese.txt'))")
conn.execute("DELETE FROM processing_jobs WHERE doc_id IN (SELECT id FROM documents WHERE filename IN ('kannada_text.txt','chinese.txt'))")
conn.execute("DELETE FROM chunk_embeddings WHERE doc_id IN (SELECT id FROM documents WHERE filename IN ('kannada_text.txt','chinese.txt'))")
conn.execute("DELETE FROM documents WHERE filename IN ('kannada_text.txt','chinese.txt')")
conn.execute("DELETE FROM qa_database WHERE question IN ('ಜ್ಞಾನವು ಏನು?','ಗೂಢ ಪ್ರಶ್ನೆ')")
conn.commit()
conn.close()
for f in ('kannada_text.txt', 'chinese.txt'):
    p = os.path.join(m.app.config['UPLOAD_FOLDER'], f)
    if os.path.exists(p):
        os.remove(p)
print('ALL TESTS PASSED')