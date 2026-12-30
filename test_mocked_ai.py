# -*- coding: utf-8 -*-
"""Mocked-AI test: verifies FAQ generation, verbatim enforcement, RAG answering
and semantic search against faked Gemini calls (no network, no cost)."""
import io
import os

os.environ['GEMINI_API_KEY'] = 'fake-key-for-testing'
import app as m

KANNADA_SOURCE = 'ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. ಭಗವಂತನು ಸರ್ವಜ್ಞನು. ಜೀವಾತ್ಮ ಅನಾದಿ ಮತ್ತು ಅನಂತ.'


def fake_generate(user_prompt, system_prompt, max_output_tokens=8192, timeout=180):
    if 'safety classifier' in system_prompt:
        return 'NO'
    if 'text analyst' in system_prompt:
        chunk = user_prompt.split('"""\n', 1)[1].rsplit('\n"""', 1)[0]
        first_line = chunk.splitlines()[0]
        return ('[{"question": "ಮೋಕ್ಷದ ಮಾರ್ಗವು ಏನು?", "answer": "' + first_line +
                '", "verbatim_quote": "' + first_line + '"},'
                '{"question": "ಬೇರೆ ಪ್ರಶ್ನೆ?", "answer": "paraphrased answer not in source", "verbatim_quote": "nope"}]')
    # RAG answering prompt
    return 'ಆರಂಭಿಕ ಉಲ್ಲೇಖ: ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. (ಇದು ಮೂಲ ಪಠ್ಯದಿಂದ ಉಲ್ಲೇಖಿಸಲ್ಪಟ್ಟಿದೆ.)'


def fake_embed(text):
    return [1.0, 0.0, 0.0]


m.gemini_generate = fake_generate
m.gemini_embed = fake_embed

m.app.config['WTF_CSRF_ENABLED'] = False
client = m.app.test_client()
client.post('/login', data={'username': 'admin', 'password': 'admin123'})

# --- 1. Upload -> verbatim FAQ generation with enforcement ---
r = client.post('/admin/document/upload',
                data={'document': (io.BytesIO(KANNADA_SOURCE.encode('utf-8')), 'mock_kannada.txt'),
                      'topic_id': '1'},
                content_type='multipart/form-data', follow_redirects=True)
assert r.status_code == 200
conn = m.get_db_connection()
pending = conn.execute("SELECT * FROM qa_database WHERE review_status='pending'").fetchall()
chunks = conn.execute('SELECT COUNT(*) c FROM chunk_embeddings').fetchone()['c']
conn.close()
assert len(pending) == 1, f'expected 1 verbatim FAQ (1 non-verbatim rejected), got {len(pending)}'
assert pending[0]['question'] == 'ಮೋಕ್ಷದ ಮಾರ್ಗವು ಏನು?'
assert m.normalize_for_verbatim_check(pending[0]['answer']) in m.normalize_for_verbatim_check(KANNADA_SOURCE)
assert chunks == 1
assert b'awaiting admin review' in r.data and b'REJECTED automatically' in r.data
print('1. FAQ GENERATION + VERBATIM ENFORCEMENT OK (1 stored, 1 rejected, chunks embedded)')

# --- 2. User search: pending hidden -> RAG answer shown, queued for review ---
r = client.get('/?q=' + 'ಮೋಕ್ಷವು ಹೇಗೆ ಸಿಗುತ್ತದೆ?')
assert 'AI answer from the source texts'.encode() in r.data
assert 'ಆರಂಭಿಕ ಉಲ್ಲೇಖ'.encode() in r.data
conn = m.get_db_connection()
uq = conn.execute("SELECT * FROM unanswered_questions WHERE question='ಮೋಕ್ಷವು ಹೇಗೆ ಸಿಗುತ್ತದೆ?'").fetchone()
assert uq and uq['answer'], 'AI suggestion was not queued for admin review'
assert conn.execute("SELECT COUNT(*) c FROM qa_database WHERE question='ಮೋಕ್ಷವು ಹೇಗೆ ಸಿಗುತ್ತದೆ?'").fetchone()['c'] == 0, 'AI answer was auto-published!'
conn.close()
print('2. RAG ANSWER OK (shown, NOT auto-published, queued with suggestion)')

# --- 3. Approve pending FAQ -> becomes semantically searchable ---
conn = m.get_db_connection()
qa_id = pending[0]['id']
conn.close()
client.post(f'/admin/qa/approve/{qa_id}', follow_redirects=True)
r = client.get('/?q=' + 'ಮೋಕ್ಷದ ಮಾರ್ಗವು ಏನು?')
assert 'ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ'.encode() in r.data, 'approved entry not found via semantic search'
assert b'Source text (verbatim)' in r.data, 'verbatim quote not displayed'
print('3. SEMANTIC SEARCH + VERBATIM DISPLAY OK')

# --- 4. Large-file transcription via the Gemini Files API (mocked) ---
m.MAX_INLINE_MEDIA_MB = 0  # force the Files API path for any file
big_file = os.path.join(m.app.config['UPLOAD_FOLDER'], 'big_mock.mp4')
with open(big_file, 'wb') as f:
    f.write(b'x' * 10)

waited, deleted = [], []
m.gemini_upload_file = lambda path, mime, timeout=1800: {'name': 'files/mock123', 'uri': 'https://mock.example/files/mock123'}
m.gemini_wait_for_file = lambda name, timeout_s=900: (waited.append(name), True)[1]
m.gemini_delete_file = lambda name: deleted.append(name)
captured = {}
def fake_request(url, payload, timeout=180):
    captured['url'] = url
    captured['payload'] = payload
    return {'candidates': [{'content': {'parts': [{'text': 'ದೀರ್ಘ ಉಪನ್ಯಾಸದ ಪಠ್ಯಪಾಟು ಪೂರ್ಣಗೊಂಡಿದೆ. ಪರಿವರ್ತನೆ ಯಶಸ್ವಿಯಾಗಿದೆ.'}]}}]}
m.gemini_request = fake_request

result = m.transcribe_media(big_file)
assert 'ಪರಿವರ್ತನೆ ಯಶಸ್ವಿಯಾಗಿದೆ' in result
assert waited == ['files/mock123'] and deleted == ['files/mock123'], 'file lifecycle not managed'
assert captured['payload']['contents'][0]['parts'][1]['file_data']['file_uri'] == 'https://mock.example/files/mock123'
assert 'generateContent' in captured['url']
print('4. LARGE-FILE FILES-API TRANSCRIPTION OK (upload -> wait -> transcribe -> delete)')

# --- 5. Small files still use the fast inline path (no Files API) ---
m.MAX_INLINE_MEDIA_MB = 14
small_file = os.path.join(m.app.config['UPLOAD_FOLDER'], 'small_mock.mp3')
with open(small_file, 'wb') as f:
    f.write(b'x' * 10)
result = m.transcribe_media(small_file)
assert 'ಪರಿವರ್ತನೆ ಯಶಸ್ವಿಯಾಗಿದೆ' in result
assert 'inline_data' in captured['payload']['contents'][0]['parts'][1]
assert deleted == ['files/mock123'], 'Files API must not be involved for small files'
print('5. INLINE TRANSCRIPTION PATH OK')

# --- cleanup ---
for name in ('big_mock.mp4', 'small_mock.mp3'):
    p = os.path.join(m.app.config['UPLOAD_FOLDER'], name)
    if os.path.exists(p):
        os.remove(p)
conn = m.get_db_connection()
conn.execute("DELETE FROM documents WHERE filename='mock_kannada.txt'")
conn.execute('DELETE FROM chunk_embeddings')
conn.execute("DELETE FROM qa_database WHERE question IN ('ಮೋಕ್ಷದ ಮಾರ್ಗವು ಏನು?','ಬೇರೆ ಪ್ರಶ್ನೆ?')")
conn.execute("DELETE FROM qa_embeddings")
conn.execute("DELETE FROM unanswered_questions WHERE question='ಮೋಕ್ಷವು ಹೇಗೆ ಸಿಗುತ್ತದೆ?'")
conn.commit()
conn.close()
p = os.path.join(m.app.config['UPLOAD_FOLDER'], 'mock_kannada.txt')
if os.path.exists(p):
    os.remove(p)
print('ALL MOCKED-AI TESTS PASSED')