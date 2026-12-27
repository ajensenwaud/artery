"""The shared, non-streaming completion protocol. Time the HTTP request separately."""
import hashlib
import json
import math
import time
from http.client import HTTPConnection
from urllib.parse import urlsplit


LABELS = ('reference', 'artery')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(encode(data)).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    temp.replace(path)


def token_sha(ids):
    require(isinstance(ids, list) and all(type(i) is int and 0 <= i < 248320 for i in ids),
            'invalid token IDs')
    return hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()


def post(base, route, body, *, timeout=1800):
    url = urlsplit(base)
    require(url.scheme == 'http' and url.hostname in ('localhost', '127.0.0.1', '::1')
            and not url.username and url.path in ('', '/') and not url.query and not url.fragment,
            'expected a local HTTP server root')
    conn = HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        data = encode(body)
        start = time.perf_counter()
        conn.request('POST', '/v1/' + route, data, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        raw = response.read()
        elapsed = time.perf_counter() - start
        require(response.status == 200, f'HTTP {response.status}: {raw[:512]!r}')
        reply = json.loads(raw)
        require('error' not in reply, f"server error: {reply.get('error')}")
        return reply, elapsed
    finally:
        conn.close()


def complete(base, label, body, *, timeout=None):
    require(label in LABELS, 'unknown server')
    chat = 'messages' in body
    # The reference returns generated IDs only. Its tokenizer also renders chat templates.
    if label == 'reference':
        if not chat and isinstance(body.get('prompt'), list):
            # Stock /tokenize only accepts text. /completions takes raw IDs verbatim.
            prompt = body['prompt']
        else:
            rendered, _ = post(base, 'tokenize', body)
            prompt = rendered['tokens']
            require(rendered['count'] == len(prompt), 'tokenizer count mismatch')
    options = {} if timeout is None else {'timeout': timeout}
    reply, elapsed = post(base, 'chat/completions' if chat else 'completions', body, **options)
    require(reply.get('model', body['model']) == body['model'], 'wrong model')
    require(len(reply['choices']) == 1, 'expected one completion')
    choice = reply['choices'][0]
    usage = reply['usage']
    if label == 'reference':
        meta = reply['tensorfold']
        mtp = meta['drafts']
        drafted, accepted = reply['speculative']['drafted'], reply['speculative']['accepted']
        prefill, decode = meta['prefill_seconds'], meta['seconds']
        require(token_sha(meta['token_ids']) == meta['token_sha256'], 'token SHA-256 mismatch')
    else:
        meta = reply['artery']
        require(meta['engine'] == 'artery', 'wrong engine')
        prompt = meta['prompt_token_ids']
        mtp, drafted, accepted = meta['mtp'], meta['drafts'], meta['accepted']
        prefill, decode = meta['prefill_ns'] / 1e9, meta['decode_ns'] / 1e9
    require(meta['sampling'] == 'greedy', 'not greedy')
    require(meta['enable_thinking'] is False and not usage.get('completion_tokens_details', {}).get('reasoning_tokens'),
            'server enabled thinking')
    require(type(usage['total_tokens']) is int and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'],
            'wrong total tokens')
    return {
        'label': label, 'engine': meta['engine'], 'request_sha256': digest(body),
        'response': choice['message']['content'] if chat else choice['text'],
        'finish_reason': choice['finish_reason'], 'seconds': elapsed,
        'prompt_tokens': usage['prompt_tokens'], 'completion_tokens': usage['completion_tokens'],
        'prompt_token_ids': prompt, 'token_ids': meta['token_ids'],
        'prompt_sha256': token_sha(prompt), 'token_sha256': token_sha(meta['token_ids']),
        'cached_tokens': usage.get('prompt_tokens_details', {}).get('cached_tokens'),
        'mtp': mtp, 'drafted': drafted, 'accepted': accepted,
        'prefill_s': prefill, 'decode_s': decode,
    }


def validate(row, label, body, mode='plain'):
    """Recheck the evidence on disk too. A length finish is valid only at the requested cap."""
    require(row['label'] == label and row['request_sha256'] == digest(body), 'different inputs or server')
    require(row['engine'] and (label != 'artery' or row['engine'] == label), 'wrong engine')
    for count, ids, sha in [('prompt_tokens', 'prompt_token_ids', 'prompt_sha256'),
                            ('completion_tokens', 'token_ids', 'token_sha256')]:
        require(token_sha(row[ids]) == row[sha], f'inconsistent {sha}')
        require(type(row[count]) is int and row[count] == len(row[ids]), f'inconsistent {count}')
    n, limit, finish = row['completion_tokens'], body['max_tokens'], row['finish_reason']
    require((finish == 'length' and n == limit) or
            (finish == 'stop' and n <= limit and not body.get('ignore_eos')), 'inconsistent completion')
    require(row['prompt_tokens'] > 0, 'missing prompt')
    require(isinstance(row['response'], str), 'missing response text')
    if 'messages' in body:
        # An immediate EOS is a real, incorrect answer, not a lost HTTP reply.
        require((n == 0 and row['response'] == '') or (n > 0 and row['response'].strip()),
                'inconsistent chat completion')
    cached = row['cached_tokens']
    require(cached is None or (type(cached) is int and 0 <= cached <= row['prompt_tokens']), 'invalid cache count')
    d, a = row['drafted'], row['accepted']
    require(row['mtp'] is (mode == 'mtp') and type(d) is int and type(a) is int and 0 <= a <= d
            and (mode == 'mtp' or d == 0), f'inconsistent {mode} draft counters')
    for field in ('seconds', 'prefill_s', 'decode_s'):
        t = row[field]
        require(type(t) in (float, int) and math.isfinite(t) and t >= 0 and
                (t > 0 or (field == 'decode_s' and n <= 1)), f'invalid {field}')
