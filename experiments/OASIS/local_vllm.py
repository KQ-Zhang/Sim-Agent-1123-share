"""Constrained action completions on loopback-only vLLM replicas."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class LocalChatClient:
    def __init__(self, pool, folder, args):
        self.folder, self.args = folder, args

    @staticmethod
    def prompt(system, user):
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]

    def request(self, number, messages, letters, sample_slot=None):
        args = self.args
        slot = number if sample_slot is None else sample_slot
        port = args.local_vllm_ports[(slot - 1) % len(args.local_vllm_ports)]
        base = self.folder / f'{number:06d}'
        payload = dict(model=args.model, messages=messages, temperature=args.temperature,
                       seed=(args.seed * 1000003 + slot) % (2**31), max_tokens=8,
                       chat_template_kwargs={'enable_thinking': False},
                       structured_outputs={'choice': list(letters)})
        compact = getattr(args, 'compact_requests', False)
        if not compact:
            write(base.with_suffix('.request.json'), dict(body=payload, allowed_letters=letters, vllm_port=port))
        req = Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(payload).encode(),
                      {'Content-Type': 'application/json'})
        opener = build_opener(ProxyHandler({}))
        for attempt in range(1, 4):
            try:
                with opener.open(req, timeout=90) as response:
                    body = json.load(response)
                choice = body['choices'][0]
                letter = (choice['message'].get('content') or '').strip()
                if len(letter) != 1 or letter not in letters or choice.get('finish_reason') != 'stop':
                    raise ValueError('Model did not return one allowed action')
                if not compact:
                    write(base.with_suffix('.response.json'), body)
                return dict(request=number, attempts=attempt, selected_letter=letter, vllm_port=port,
                            model_returned=body.get('model'), usage=body.get('usage'))
            except (URLError, TimeoutError, ValueError, KeyError, IndexError) as error:
                status = error.code if isinstance(error, HTTPError) else None
                detail = error.read(8192).decode(errors='replace') if isinstance(error, HTTPError) else str(error)
                write(base.with_suffix(f'.attempt-{attempt}.error.json'),
                      dict(status=status, error=type(error).__name__, detail=detail))
                if attempt == 3 or status is not None and status not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f'Local decision {number} failed on port {port}: {detail[:300]}') from None
                time.sleep(attempt)
