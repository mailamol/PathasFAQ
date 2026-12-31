# -*- coding: utf-8 -*-
"""Mocked-AI test: verifies FAQ generation, verbatim enforcement, RAG answering
and semantic search against faked Gemini calls (no network, no cost)."""
import io
import os

os.environ['GEMINI_API_KEY'] = 'fake-key-for-testing'
import app as m

KANNADA_SOURCE = 'ಜ್ಞಾನವು ಮೋಕ್ಷದ ಮಾರ್ಗವಾಗಿದೆ. ಭಗವಂತನು ಸರ್ವಜ್ಞನು. ಜೀವಾತ್ಮ ಅನಾದಿ ಮತ್ತು ಅನಂತ.'


def fake_generate(user_prompt, system_prompt, max_output_tokens=8192, timeout=180, max_retries=1):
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


def fake_embed(text, max_retries=1):
    return [1.0, 0.0, 0.0]


m.gemini_generate = fake_generate
m.gemini_embed = fake_embed

m.app.config['WTF_CSRF_ENABLED'] = False
client = m.app.test_client()
client.post('/login', data={'username': 'admin', 'password': 'admin123'})

# --- 1. Upload -> background pipeline -> verbatim FAQ generation with enforcement ---
r = client.post('/admin/document/upload',
                data={'document': (io.BytesIO(KANNADA_SOURCE.encode('utf-8')), 'mock_kannada.txt'),
                      'topic_id': '1'},
                content_type='multipart/form-data', follow_redirects=True)
assert r.status_code == 200
conn = m.get_db_connection()
doc = conn.execute("SELECT * FROM documents WHERE filename='mock_kannada.txt'").fetchone()
conn.close()
assert doc, 'document row was not created by the upload'
job = m.wait_for_processing(doc['id'], timeout=60)
assert job and job['status'] == 'ready', f'background job did not finish: {dict(job) if job else None}'
conn = m.get_db_connection()
pending = conn.execute("SELECT * FROM qa_database WHERE review_status='pending' AND source_doc_id = ?",
                       (doc['id'],)).fetchall()
chunks = conn.execute('SELECT COUNT(*) c FROM chunk_embeddings WHERE doc_id = ?', (doc['id'],)).fetchone()['c']
conn.close()
assert len(pending) == 1, f'expected 1 verbatim FAQ (1 non-verbatim rejected), got {len(pending)}'
assert pending[0]['question'] == 'ಮೋಕ್ಷದ ಮಾರ್ಗವು ಏನು?'
assert m.normalize_for_verbatim_check(pending[0]['answer']) in m.normalize_for_verbatim_check(KANNADA_SOURCE)
assert chunks == 1
assert 'pending admin review' in (job['message'] or ''), job['message']
assert 'rejected' in (job['message'] or '').lower(), job['message']
print('1. FAQ GENERATION + VERBATIM ENFORCEMENT OK (1 stored, 1 rejected, chunks embedded, job ready)')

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

# --- 3b. Readability gate pauses unreadable content for an admin decision,
#         and the Cancel / Continue routes work for running + paused jobs ---
conn = m.get_db_connection()
cur = conn.execute('INSERT INTO documents (filename, filepath, content, language) VALUES (?, ?, ?, ?)',
                   ('mock_gate.txt', os.path.join(m.app.config['UPLOAD_FOLDER'], 'mock_gate_missing.pdf'),
                    '这是中文测试文本内容用于检测不受支持的书写系统。' * 20, 'Unknown / unsupported script'))
gate_id = cur.lastrowid
conn.execute("INSERT INTO processing_jobs (doc_id, status, stage, message, topic_id) "
             "VALUES (?, 'queued', 'reading', '', 1)", (gate_id,))
conn.commit()
conn.close()
m.start_document_pipeline(gate_id, 1)
job = m.wait_for_processing(gate_id, timeout=60)
assert job and job['status'] == 'needs_review', f'gate did not pause job: {dict(job) if job else None}'
assert 'Readability warning' in (job['message'] or ''), job['message']
# Admin decides to continue anyway -> force_continue skips the gate and processes
client.post(f'/admin/document/continue/{gate_id}', follow_redirects=True)
job = m.wait_for_processing(gate_id, timeout=60)
assert job and job['status'] == 'ready', f'continue did not finish: {dict(job) if job else None}'
# Cancel route while a worker is "mid-run" -> the worker's cancel check sees it
conn = m.get_db_connection()
conn.execute("UPDATE processing_jobs SET status='processing', stage='visual_ocr' WHERE doc_id = ?", (gate_id,))
conn.commit()
conn.close()
client.post(f'/admin/document/cancel/{gate_id}', follow_redirects=True)
assert m._cancel_requested(gate_id) is True, 'cancel request not visible to the worker'
# A job that is not running (e.g. interrupted) is cancelled outright
conn = m.get_db_connection()
conn.execute("UPDATE processing_jobs SET status='interrupted' WHERE doc_id = ?", (gate_id,))
conn.commit()
conn.close()
client.post(f'/admin/document/cancel/{gate_id}', follow_redirects=True)
conn = m.get_db_connection()
row = conn.execute('SELECT status FROM processing_jobs WHERE doc_id = ?', (gate_id,)).fetchone()
conn.close()
assert row['status'] == 'cancelled', row['status']
print('3b. READABILITY GATE + CANCEL/CONTINUE ROUTES OK')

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
def fake_request(url, payload, timeout=180, max_retries=1):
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
conn.execute("DELETE FROM processing_progress WHERE doc_id IN (SELECT id FROM documents WHERE filename='mock_kannada.txt')")
conn.execute("DELETE FROM processing_jobs WHERE doc_id IN (SELECT id FROM documents WHERE filename='mock_kannada.txt')")
conn.execute("DELETE FROM qa_database WHERE source_doc_id IN (SELECT id FROM documents WHERE filename='mock_gate.txt')")
conn.execute("DELETE FROM processing_progress WHERE doc_id IN (SELECT id FROM documents WHERE filename='mock_gate.txt')")
conn.execute("DELETE FROM processing_jobs WHERE doc_id IN (SELECT id FROM documents WHERE filename='mock_gate.txt')")
conn.execute("DELETE FROM documents WHERE filename='mock_gate.txt'")
conn.execute("DELETE FROM documents WHERE filename='mock_kannada.txt'")
conn.execute('DELETE FROM chunk_embeddings')
conn.execute("DELETE FROM qa_database WHERE question IN ('ಮೋಕ್ಷದ ಮಾರ್ಗವು ಏನು?','ಬೇರೆ ಪ್ರಶ್ನೆ?')")
conn.execute("DELETE FROM qa_embeddings")
conn.execute("DELETE FROM unanswered_questions WHERE question='ಮೋಕ್ಷವು ಹೇಗೆ ಸಿಗುತ್ತದೆ?'")
conn.commit()
conn.close()
m._cancel_events.pop(gate_id, None)
m._job_timing.pop(gate_id, None)
p = os.path.join(m.app.config['UPLOAD_FOLDER'], 'mock_kannada.txt')
if os.path.exists(p):
    os.remove(p)
print('ALL MOCKED-AI TESTS PASSED')