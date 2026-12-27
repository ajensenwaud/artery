"""Run against both plain and drafted Artery processes, never a reference engine."""
import argparse
import json
from http.client import HTTPConnection
from pathlib import Path

import protocol
import run


def stream(args, chat):
    route = 'chat/completions' if chat else 'completions'
    body = dict(model='qwen4', temperature=0, max_tokens=24, ignore_eos=True, return_token_ids=True)
    if chat:
        body['messages'] = [{'role': 'user', 'content': '用中文介绍巴黎。'}]
    else:
        body['prompt'] = 'The first ten prime numbers are'
    reply, _ = protocol.post(args.base, route, body)
    choice = reply['choices'][0]
    want = choice['message']['content'] if chat else choice['text']
    body.update(stream=True, stream_options={'include_usage': True})
    conn = HTTPConnection('127.0.0.1', args.port, timeout=120)
    try:
        conn.request('POST', '/v1/' + route, json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        protocol.require(response.status == 200 and response.headers.get_content_type() == 'text/event-stream',
                         'expected SSE')
        lines = [line.strip()[6:] for line in response if line.startswith(b'data: ')]
    finally:
        conn.close()
    protocol.require(len(lines) > 4 and lines[-1] == b'[DONE]', 'incomplete stream')
    frames = [json.loads(line) for line in lines[:-1]]
    protocol.require(len({frame['id'] for frame in frames}) == 1, 'changed stream ID')
    chunks = [f['choices'][0] for f in frames[:-2]]
    text = ''.join(c['delta'].get('content', '') if chat else c['text'] for c in chunks)
    protocol.require(text == want, 'stream text drift')
    protocol.require(frames[-2]['artery']['token_ids'] == reply['artery']['token_ids'], 'stream ID drift')
    protocol.require(frames[-1]['usage']['completion_tokens'] == 24, 'stream usage drift')


def exercise(args, mode):
    with run.serve('artery', mode, args, 'check-' + mode):
        base = args.base
        conn = HTTPConnection('127.0.0.1', args.port, timeout=10)
        try:
            conn.request('GET', '/v1/models')
            models = json.load(conn.getresponse())['data']
            protocol.require([(m['id'], m['owned_by']) for m in models] == [('qwen4', 'artery')], 'wrong model owner')
        finally:
            conn.close()
        tokenizer, _ = protocol.post(base, 'tokenize', {'prompt': 'Æther 你好 <|im_end|>'})
        protocol.require(248046 not in tokenizer['tokens'], 'user text injected a delimiter')
        prompts = [
            'The first ten prime numbers are',
            'If four apples cost twelve pounds, how much for seven? Explain briefly.',
            'The cities are' + ' London Madrid Paris Athens' * 12,
        ]
        if args.sparse:
            prompts.append('A list of colours:\n' + ' red blue green black' * 514)
        stream(args, False)
        stream(args, True)
        results = []
        drafts = accepted = 0
        for i, prompt in enumerate(prompts):
            def request(text, salt, length):
                body = dict(prompt=text, max_tokens=length, temperature=0, ignore_eos=True,
                            cache_salt=salt, return_token_ids=True, model='qwen4')
                reply, _ = protocol.post(base, 'completions', body)
                stats = reply['artery']
                protocol.require(stats['engine'] == 'artery', 'wrong engine identity')
                protocol.require(stats['mtp'] == (mode == 'mtp'), 'incorrect execution mode')
                protocol.require(len(stats['token_ids']) == length, 'unexpected length')
                return stats, reply['usage']['prompt_tokens_details']['cached_tokens']

            suffix = '\nContinue in English:\n'
            n = 32 if i < 3 else 4
            seed, cold = request(prompt, 'first', 1)
            extended, cached = request(prompt + suffix, 'first', n)
            replay, reused = request(prompt + suffix, 'first', n)
            fresh, isolated = request(prompt + suffix, 'other', n)
            protocol.require(cold == isolated == 0, 'cache isolation failed')
            protocol.require(cached == len(seed['prompt_token_ids']), 'lost prefix')
            protocol.require(reused == len(fresh['prompt_token_ids']), 'lost identical prompt')
            protocol.require(fresh['token_ids'] == extended['token_ids'] == replay['token_ids'],
                             f'{mode}: cache changed output at case {i}')
            if i == 3:
                protocol.require(cached > 2052, 'sparse attention not exercised')
            results.append(fresh['token_ids'])
            drafts += fresh['drafts']
            accepted += fresh['accepted']
            print(f'{mode}: {cached} cached, {reused} total, {n} output IDs matched', flush=True)
        if mode == 'mtp':
            protocol.require(0 < accepted < drafts, 'expected both acceptance and rejection')
            print(f'MTP: {accepted}/{drafts} proposals accepted', flush=True)
        return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18424)
    parser.add_argument('--sparse', action='store_true')
    options = parser.parse_args()
    options.output = run.RUNS / 'integration'
    options.output.mkdir(parents=True, exist_ok=True)
    options.base = f'http://127.0.0.1:{options.port}'
    protocol.require(exercise(options, 'plain') == exercise(options, 'mtp'), 'MTP changed target IDs')
    print('All plain and MTP token sequences agree.')
