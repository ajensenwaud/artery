"""Zero-shot short reasoning checks, not the official few-shot benchmark protocols."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DATA = Path(__file__).resolve().parents[1] / 'build' / 'data'
SOURCES = {
    'mmlu-pro': {
        'url': 'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/'
               'b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet',
        'sha256': '0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8',
        'jsonl_sha256': '090500171db56bf1284c3cdec548be69610ba70a7099eb6b514582751c0c228f',
    },
    'gsm8k': {
        'url': 'https://raw.githubusercontent.com/openai/grade-school-math/'
               '3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl',
        'sha256': '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14',
    },
}
# Only preparation needs a Parquet reader. Pin its projection as well as its input.
PROJECT = """
import duckdb, json
rows = duckdb.read_parquet('mmlu-pro.parquet').project(
    'question_id, question, options, answer, category').order('question_id')
for row in rows.fetchall():
    print(json.dumps(dict(zip(rows.columns, row))))
"""


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('dataset SHA-256 mismatch')
    return data


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, source in SOURCES.items():
        path = DATA / (name + Path(source['url']).suffix)
        if not path.exists():
            with urlopen(source['url'], timeout=120) as response:
                path.write_bytes(checked(response.read(), source['sha256']))
        checked(path.read_bytes(), source['sha256'])
        if path.suffix == '.parquet' and not path.with_suffix('.jsonl').exists():
            data = subprocess.check_output([
                'uv', 'run', '--no-project', '--python', '3.12', '--with', 'duckdb==1.4.3',
                'python', '-c', PROJECT,
            ], cwd=DATA)
            path.with_suffix('.jsonl').write_bytes(checked(data, source['jsonl_sha256']))
        print(f'{name}: {len(load(name))} test questions')


def load(name):
    source = SOURCES[name]
    path = DATA / (name + '.jsonl')
    if not path.exists():
        raise FileNotFoundError(f'{path} missing; run python3 bench/quality.py --prepare')
    data = path.read_bytes()
    checked(data, source.get('jsonl_sha256', source['sha256']))
    return [json.loads(line) for line in data.splitlines()]


def select(name, rows, seed, limit):
    """Round-robin across subjects or question word-count quartiles, without replacement."""
    def rank(key):
        return hashlib.sha256(f'{seed}:{name}:{key}'.encode()).digest()

    groups = defaultdict(list)
    indexed = list(enumerate(rows))
    if name == 'gsm8k':
        indexed.sort(key=lambda pair: len(pair[1]['question'].split()))
    for pos, (index, row) in enumerate(indexed):
        group = row.get('category', f'length_q{1 + pos * 4 // len(rows)}')
        groups[group].append((row.get('question_id', index), group, row))
    strata = [sorted(groups[g], key=lambda item: rank(item[0])) for g in sorted(groups, key=rank)]
    ordered = [item for batch in zip_longest(*strata) for item in batch if item is not None]
    return ordered[:limit]


def prompt(row):
    if 'options' in row:
        choices = '\n'.join(f'{chr(65+i)}. {text}' for i, text in enumerate(row['options']))
        question = f"{row['question']}\n{choices}"
        form = 'the uppercase letter of the correct option'
    else:
        question = row['question']
        form = 'the final integer without units'
    return (question + '\nShow brief working. Finish on a separate line with "Answer: " '
            f'followed by {form}. Use plain text, no Markdown.')


def parse(row, text):
    text = text.strip()
    if 'options' in row:
        if len(text) == 1 and 'A' <= text < chr(65 + len(row['options'])):
            return text
    elif re.fullmatch(r'-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)', text):
        return str(int(text.replace(',', '')))
    return None


def final_answer(row, text):
    # Only a labelled final line or a standalone answer counts. Never fish a
    # letter or number out of the reasoning, which can include all the options.
    lines = text.strip().splitlines()
    if not lines:
        return None
    last = lines[-1].strip().replace('**', '')
    if last.startswith('Answer:'):
        last = last[len('Answer:'):].strip()
    elif len(lines) != 1:
        return None
    return parse(row, last)


def evaluate(url, settings, item):
    qid, group, row = item
    expected = parse(row, row['answer'].split('#### ')[-1])
    if expected is None:
        raise ValueError(f'invalid gold answer at {qid}')
    messages = [{'role': 'user', 'content': prompt(row)}]
    body = json.dumps(dict(settings, messages=messages), sort_keys=True).encode()
    request = Request(url + '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urlopen(request, timeout=300) as response:
        reply = json.load(response)
    seconds = time.perf_counter() - start
    choice = reply['choices'][0]
    usage = reply['usage']
    runtime = reply['tensorfold']
    if runtime.get('enable_thinking') or usage.get('completion_tokens_details', {}).get('reasoning_tokens'):
        raise ValueError('server enabled thinking')
    text = choice['message']['content']
    answer = final_answer(row, text) if choice['finish_reason'] == 'stop' else None
    return {
        'id': qid, 'stratum': group, 'request_sha256': hashlib.sha256(body).hexdigest(),
        'expected': expected, 'prediction': answer, 'correct': expected == answer,
        'response': text, 'finish_reason': choice['finish_reason'], 'seconds': seconds,
        'prompt_tokens': usage['prompt_tokens'], 'completion_tokens': usage['completion_tokens'],
        'token_ids': runtime['token_ids'], 'engine': runtime.get('engine'),
        'sampling': runtime.get('sampling'), 'drafts': runtime.get('drafts'),
    }


def run(url, model, seed, limit):
    settings = {
        'model': model, 'temperature': 0, 'seed': seed, 'max_tokens': 512, 'stream': False,
        'chat_template_kwargs': {'enable_thinking': False}, 'return_token_ids': True,
    }
    report = {
        'started_utc': datetime.now(timezone.utc).isoformat(), 'url': url,
        'protocol': 'zero-shot short reasoning v1', 'split': 'test', 'limit': limit,
        'settings': settings, 'sources': SOURCES, 'datasets': {},
    }
    start = time.perf_counter()
    for name in SOURCES:
        rows = load(name)
        items = [evaluate(url, settings, item) for item in select(name, rows, seed, limit)]
        correct = sum(i['correct'] for i in items)
        report['datasets'][name] = {
            'scope': 'full' if len(items) == len(rows) else 'subset',
            'population': len(rows), 'evaluated': len(items), 'correct': correct,
            'invalid': sum(i['prediction'] is None for i in items),
            'accuracy': correct / len(items), 'items': items,
        }
    report['seconds'] = time.perf_counter() - start
    return report


def compare(left, right):
    def inputs(dataset):
        return [(i['id'], i['request_sha256'], i['expected']) for i in dataset['items']]

    for key in ('sources', 'protocol', 'split', 'settings'):
        if left[key] != right[key]:
            raise ValueError(f'different {key}')
    results = {}
    for name in SOURCES:
        a, b = left['datasets'][name], right['datasets'][name]
        if inputs(a) != inputs(b):
            raise ValueError(f'different inputs for {name}')
        pairs = list(zip(a['items'], b['items']))
        results[name] = {
            'scope': a['scope'], 'evaluated': len(pairs), 'population': a['population'],
            'left_correct': a['correct'], 'right_correct': b['correct'],
            'accuracy_delta': b['accuracy'] - a['accuracy'],
            'changed_predictions': [x['id'] for x, y in pairs if x['prediction'] != y['prediction']],
            'changed_tokens': [x['id'] for x, y in pairs if x['token_ids'] != y['token_ids']],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true', help='cache pinned test sets (requires uv)')
    mode.add_argument('--compare', nargs=2, type=Path, metavar=('LEFT', 'RIGHT'))
    mode.add_argument('--output', type=Path, help='evaluate a local server and save JSON')
    parser.add_argument('--url', help='server root, e.g. http://127.0.0.1:8080')
    parser.add_argument('--model', help='served model ID (use the same ID on both servers)')
    parser.add_argument('--seed', type=int, default=42)
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--limit', type=int, default=14, help='questions per dataset (default 14)')
    size.add_argument('--full', action='store_true', help='run both complete test splits')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.compare:
        print(json.dumps(compare(*(json.loads(p.read_bytes()) for p in args.compare)), indent=2))
    else:
        server = urlsplit(args.url or '')
        if (not args.model or server.scheme != 'http' or server.hostname not in ('localhost', '127.0.0.1', '::1')
                or server.username is not None or server.path.strip('/') or server.query or server.fragment):
            parser.error('provide --model and a local HTTP --url')
        if not 1 <= args.limit <= 1319:
            parser.error('--limit must be 1 to 1319, or use --full')
        report = run(args.url.rstrip('/'), args.model, args.seed, None if args.full else args.limit)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        for name, result in report['datasets'].items():
            print(f"{name} {result['scope']}: {result['correct']}/{result['evaluated']} correct "
                  f"({result['population']} test questions available)")


if __name__ == '__main__':
    main()
