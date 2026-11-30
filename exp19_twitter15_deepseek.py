"""E19 engine, EXP-2 Prince source, 300 accounts and mean degree 4.

No remote inference unless invoked without --fixture. Historical inputs are read-only.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from threading import Event
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

import numpy as np
import exp19_dual_channel_replay as engine
import exp01_small_world_pilot as network

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'llm-collective-dynamics/experiments/EXP-2/inputs.manifest.json'
PROFILES = ROOT / 'outputs/feed-interest-scale/inputs/profiles.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_action(choice, order, draw, letters='ABC'):
    # The provider samples the letter. Do not manufacture missing log-probabilities.
    letter = choice['selected_letter']
    if letter not in letters or len(order) != len(letters):
        raise ValueError('Invalid model action')
    return order[letters.index(letter)], None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ProviderError(Exception):
    """Some gateways return an error object with HTTP 200."""
    def __init__(self, error):
        self.code = error.get('code') if isinstance(error, dict) else None
        self.detail = json.dumps({'error': error}, ensure_ascii=False)
        super().__init__('Provider returned an error envelope')


class OutputTruncated(ValueError):
    pass


class ChatClient:
    def __init__(self, pool, folder, args):
        self.pool, self.folder, self.args = pool, folder, args
        self.prompts_scored = 0
        self.records = []
        self.stopped = Event()
        self.endpoint = self.key = None
        if not args.fixture:
            from dotenv import load_dotenv
            load_dotenv(args.env_file, override=False)
            endpoint = os.environ.get('LCD_API_BASE', '').rstrip('/')
            self.key = os.environ.get('LCD_API_KEY', '')
            parts = urlsplit(endpoint)
            if (parts.scheme not in ('https', 'http') or not parts.netloc or
                    parts.username or parts.password or parts.query or parts.fragment or not self.key):
                raise ValueError('Configure LCD_API_BASE and LCD_API_KEY in the existing .env or environment')
            self.endpoint = endpoint if endpoint.endswith('/chat/completions') else endpoint + '/chat/completions'

    @staticmethod
    def prompt(system, user):
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]

    def request(self, number, messages, letters):
        if self.stopped.is_set():
            raise RuntimeError('Request cancelled after a preceding API failure')
        prefix = self.folder / f'{number:06d}'
        payload = {'model': self.args.model, 'messages': messages,
                   'temperature': self.args.temperature, 'max_tokens': self.args.max_tokens}
        write(prefix.with_suffix('.request.json'), {'allowed_letters': letters, 'body': payload})
        if self.args.fixture:
            # Scripted choice to exercise repost/original/bridge/silent, never model evidence.
            letter = letters[(number - 1) % len(letters)]
            record = {'request': number, 'mode': 'offline_scripted_fixture', 'selected_letter': letter}
            write(prefix.with_suffix('.response.json'), record)
            return record
        for attempt in range(1, self.args.attempts + 1):
            if self.stopped.is_set():
                raise RuntimeError('Request cancelled after a preceding API failure')
            write(prefix.with_suffix(f'.attempt-{attempt}.started.json'), {'request': number, 'attempt': attempt})
            write(prefix.with_suffix(f'.attempt-{attempt}.request.json'), {'allowed_letters': letters, 'body': payload})
            try:
                req = Request(self.endpoint, json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                              {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key})
                with build_opener(NoRedirect()).open(req, timeout=self.args.timeout) as response:
                    raw = json.load(response)
                write(prefix.with_suffix(f'.attempt-{attempt}.response.json'), raw)
                if isinstance(raw, dict) and raw.get('error'):
                    raise ProviderError(raw['error'])
                if (not isinstance(raw, dict) or not isinstance(raw.get('choices'), list)
                        or not raw['choices'] or not isinstance(raw['choices'][0].get('message'), dict)):
                    raise ValueError('Malformed completion response: missing choices/message')
                choice = raw['choices'][0]
                content = choice['message'].get('content') or ''
                letter = content.strip()
                if choice.get('finish_reason') == 'length':
                    raise OutputTruncated('Output token limit reached before a valid final answer')
                if choice.get('finish_reason') != 'stop' or not re.fullmatch('[' + letters + ']', letter):
                    raise ValueError('Response must finish normally and contain one allowed letter')
                return {'request': number, 'attempts': attempt, 'selected_letter': letter,
                        'model_returned': raw.get('model'), 'usage': raw.get('usage')}
            except Exception as error:
                status = error.code if isinstance(error, HTTPError) else None
                detail = None
                provider_code = None
                retry_after = None
                used_max_tokens = payload['max_tokens']
                next_max_tokens = used_max_tokens
                if isinstance(error, OutputTruncated):
                    provider_code = 'output_truncated'
                    detail = f'finish_reason=length; max_tokens={used_max_tokens}; final_content_characters={len(content)}'
                    next_max_tokens = min(self.args.max_tokens_ceiling, used_max_tokens * 2)
                elif isinstance(error, ValueError):
                    detail = str(error)
                if isinstance(error, ProviderError):
                    provider_code = error.code
                    detail = error.detail.replace(self.key, '[REDACTED]').replace(self.endpoint, '[ENDPOINT]')
                    detail = re.sub(r'https?://[^\s"<>]+', '[URL]', detail)
                    detail = re.sub(r'(?i)bearer\s+[^\s"<>]+', 'Bearer [REDACTED]', detail)
                if isinstance(error, HTTPError):
                    try:
                        detail = error.read(8192).decode('utf-8', errors='replace')
                        detail = detail.replace(self.key, '[REDACTED]').replace(self.endpoint, '[ENDPOINT]')
                        detail = re.sub(r'https?://[^\s"<>]+', '[URL]', detail)
                        detail = re.sub(r'(?i)bearer\s+[^\s"<>]+', 'Bearer [REDACTED]', detail)
                    except Exception:
                        detail = None
                    try:
                        provider_code = json.loads(detail)['error'].get('code')
                    except (TypeError, ValueError, KeyError, AttributeError):
                        pass
                    try:
                        retry_after = float((error.headers or {}).get('Retry-After', ''))
                    except (TypeError, ValueError):
                        pass
                transient = status in (429, 500, 502, 503, 504) or isinstance(error, (URLError, TimeoutError)) and status is None
                transient = transient or str(provider_code) in ('capacity_saturated', '429')
                # Invalid/truncated output gets one retry. Permanent HTTP failures stop immediately.
                limit = self.args.attempts if transient else (min(2, self.args.attempts) if status is None else 1)
                if isinstance(error, OutputTruncated) and next_max_tokens > used_max_tokens:
                    limit = self.args.attempts
                if provider_code == 'model_not_found':
                    limit = 1
                retrying = attempt < limit
                delay = min(self.args.retry_max, max(0, retry_after if retry_after is not None else
                                                   self.args.retry_base * 2 ** (attempt - 1))) if retrying else 0
                # Raw exception strings may contain credential-bearing URLs; never persist them.
                write(prefix.with_suffix(f'.attempt-{attempt}.error.json'),
                      {'error_type': type(error).__name__, 'http_status': status,
                       'provider_code': provider_code, 'server_detail': detail,
                       'retrying': retrying, 'retry_delay_seconds': delay,
                       'max_tokens_used': used_max_tokens,
                       'next_max_tokens': next_max_tokens if retrying else None})
                if not retrying:
                    self.stopped.set()
                    suffix = f' Server: {detail[:500]}' if detail else ''
                    raise RuntimeError(f'API request {number} failed ({type(error).__name__}, HTTP {status}) '
                                       f'after {attempt} attempt(s); see request logs.{suffix}') from None
                label = f'HTTP {status}' if status is not None else (f'provider {provider_code}' if provider_code else type(error).__name__)
                payload['max_tokens'] = next_max_tokens
                print(f'API request {number}: {label}; '
                      f'retry {attempt+1}/{limit} in {delay:g}s; max_tokens={next_max_tokens}', flush=True)
                time.sleep(delay)

    def complete(self, prompts, *, decision, letters='ABC'):
        if not decision:
            raise ValueError('This runner supports action selection only')
        if self.prompts_scored + len(prompts) > self.args.max_requests:
            raise ValueError('Request budget exhausted; start a new run with a larger --max-requests')
        jobs = []
        for prompt in prompts:
            self.prompts_scored += 1
            jobs.append(self.pool.submit(self.request, self.prompts_scored, prompt, letters))
        try:
            results = [job.result() for job in jobs]
        except Exception:
            self.stopped.set()
            for job in jobs:
                job.cancel()
            raise
        self.records.extend(results)
        return results


def audit(folder, graph, source, teams):
    posts, memory = {}, {}
    reached, authors, public_authors, community_authors = (Counter() for _ in range(4))
    visits, counts = set(), Counter()
    ordinary_schedule = {}
    for line in gzip.open(folder / 'sessions.jsonl.gz', 'rt', encoding='utf-8'):
        row = json.loads(line)
        arm, tick, node, channel = (row[k] for k in ('arm', 'tick', 'node', 'channel'))
        key = arm, tick, node
        assert key not in visits and channel in engine.CHANNELS
        visits.add(key)
        if not teams[node]:
            ordinary_schedule.setdefault((arm, tick), {})[node] = channel
        assert len(row['cards']) <= 4 and len(set(row['cards'])) == len(row['cards'])
        other = 'community' if channel == 'platform' else 'platform'
        for pid in row['cards']:
            p = source if pid == source.id else posts[arm, pid]
            assert p.channel == channel
            if pid != source.id:
                assert p.tick < tick
                assert tick - p.tick <= (engine.PUBLIC_ROUNDS if channel == 'platform' else engine.COMMUNITY_ROUNDS)
                if channel == 'community':
                    assert p.author in graph[node]
            reached[arm, node] = 1
        if 'post' in row:
            p = engine.Message(**row['post'])
            assert p.author == node and p.tick == tick and p.channel == channel
            if row['action'] == 'repost':
                assert p.parent in row['cards']
            elif row['action'] == 'bridge':
                remembered_tick, remembered_id = memory[arm, node, other]
                assert p.parent == remembered_id and remembered_tick == row['bridge_seen_tick']
                assert 1 <= tick - remembered_tick <= engine.MEMORY_ROUNDS
            else:
                assert row['action'] == 'original' and source.id is not None
            posts[arm, p.id] = p
            authors[arm, node] = 1
            (public_authors if channel == 'platform' else community_authors)[arm, node] = 1
            counts[arm, channel] += 1
        if row['cards']:
            memory[arm, node, channel] = tick, row['cards'][0]
    result = {}
    for tick in {t for _, t, _ in visits}:
        assert ordinary_schedule.get(('k4_rhythm', tick), {}) == ordinary_schedule.get(('k4_monitor', tick), {})
    for arm in ('k4_rhythm', 'k4_monitor'):
        result[arm] = {'reached_accounts': sum(a == arm for a, _ in reached),
                       'posting_accounts_either_channel': sum(a == arm for a, _ in authors),
                       'public_posting_accounts': sum(a == arm for a, _ in public_authors),
                       'community_posting_accounts': sum(a == arm for a, _ in community_authors),
                       'public_posts': counts[arm, 'platform'], 'community_messages': counts[arm, 'community']}
    write(folder / 'audit.json', {'status': 'PASS', 'checked_sessions': len(visits), 'metrics': result})
    return result


def run(args):
    if args.nodes <= args.neighbors or args.neighbors < 2 or args.neighbors % 2:
        raise ValueError('Require nodes > neighbors, with even neighbors >= 2')
    if args.neighbors != 4:
        raise ValueError('This registered runner fixes --neighbors at 4')
    start = datetime.fromisoformat(args.start)
    if start.utcoffset() != timedelta(hours=8):
        raise ValueError('--start must use +08:00')
    focal = read(MANIFEST)['focal_from_existing_index']
    if hashlib.sha256(focal['source_text'].encode()).hexdigest() != focal['source_text_sha256']:
        raise ValueError('Source text hash mismatch')
    profiles = read(args.profiles)[:args.nodes]
    if len(profiles) != args.nodes:
        raise ValueError('Not enough saved profiles')
    teams = np.array([p['role'] == '资讯型' for p in profiles])
    case = {'event_id': focal['event_group'], 'text': focal['source_text'],
            'grounded_texts': [focal['source_text']] * 3, 'source_id': focal['source_id']}
    # E19 original text selection is retained, using identical source-only candidates.
    # No unseen paraphrases, external knowledge, future trees, or truth labels enter.
    network.fixed_graph.__globals__['NEIGHBORS'] = args.neighbors
    graph, edges, _ = network.fixed_graph(args.nodes, args.seed)
    assert len(edges) == args.nodes * args.neighbors // 2
    assert all(i not in g and all(i in graph[j] for j in g) for i, g in enumerate(graph))
    engine.step_arm.__globals__['choose_action'] = selected_action
    interests = SimpleNamespace(columns={case['text']: 0}, affinity=np.zeros((args.nodes, 1)))
    rng = np.random.default_rng(args.seed + 11)
    preference = np.random.default_rng(args.seed + 2).uniform(.20, .42, args.nodes)
    hours = np.array([p['visit_factors'] for p in profiles])
    activity = np.array([p['activity_factor'] for p in profiles])
    folder = args.out_root / (('fixture-' if args.fixture else 'live-') +
                              datetime.now().strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'requests').mkdir()
    print('Output: ' + str(folder), flush=True)
    source = engine.Message('focal:source', case['event_id'], case['text'], 0, 'platform')
    arms = {f'k4_{name}': (monitor, engine.State()) for name, monitor in [('rhythm', False), ('monitor', True)]}
    for _, state in arms.values():
        state.archive[case['event_id']] = start, source
    timeline = {arm: [] for arm in arms}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'env_file'}
    config.update(mode='offline_scripted_fixture' if args.fixture else 'live_llm',
                  professional_accounts=int(teams.sum()), source=focal,
                  interest='neutral_no_target_embeddings', background='none_single_event',
                  publication_intent_ordinary=.12, publication_intent_professional=.52,
                  step_minutes=30, source_initialization='external_platform_source_as_in_E19',
                  engine_sha256=sha(Path(engine.__file__)), runner_sha256=sha(__file__),
                  profiles_sha256=sha(args.profiles), manifest_sha256=sha(MANIFEST),
                  decision_interface='sampled_chat_letter_not_vllm_logprobs')
    config['local_code_hashes'] = {
        str(path.relative_to(ROOT)): sha(path)
        for module in list(sys.modules.values())
        if (name := getattr(module, '__file__', None))
        and (path := Path(name).resolve()).is_relative_to(ROOT) and path.is_file()
    }
    config['python_version'] = sys.version
    config['numpy_version'] = np.__version__
    write(folder / 'config.json', config)
    write(folder / 'network.json', {'edges': edges, 'mean_degree': 2 * len(edges) / args.nodes,
                                  'degrees': list(map(len, graph)), 'rewiring': network.REWIRING})
    write(folder / 'profiles.json', profiles)
    with (ThreadPoolExecutor(max_workers=args.concurrency) as pool,
          gzip.open(folder / 'sessions.jsonl.gz', 'xt', encoding='utf-8') as sessions,
          gzip.open(folder / 'post_steps.jsonl.gz', 'xt', encoding='utf-8') as heat,
          (folder / 'event_steps.jsonl').open('x', encoding='utf-8') as events):
        client = ChatClient(pool, folder / 'requests', args)
        for tick in range(args.steps):
            now = start + tick * timedelta(minutes=30)
            draws = rng.random((args.nodes, 29))
            orders = rng.integers(0, 2**32, size=args.nodes)
            for arm, (monitor, state) in arms.items():
                row = engine.step_arm(state, arm, graph, monitor, tick, now, [], case, profiles,
                                      teams, hours, activity, preference, draws, orders, client,
                                      interests, sessions, heat, events)
                timeline[arm].append(row)
                print(f'[{tick+1}/{args.steps}] {arm}: reached={row["focal_unique_users"]}, '
                      f'posting_accounts={row["focal_unique_authors"]}, requests={client.prompts_scored}', flush=True)
            sessions.flush()
            heat.flush()
            events.flush()
            write(folder / 'progress.json', {'completed_steps': tick + 1, 'timelines': timeline})
    metrics = audit(folder, graph, source, teams)
    for arm, values in metrics.items():
        assert values['reached_accounts'] == timeline[arm][-1]['focal_unique_users']
        assert values['posting_accounts_either_channel'] == timeline[arm][-1]['focal_unique_authors']
    write(folder / 'summary.json', {'status': 'COMPLETED', 'config': config, 'timelines': timeline,
                                  'metrics': metrics, 'logical_requests': client.prompts_scored,
                                  'responses': client.records})
    print(json.dumps({'status': 'COMPLETED', 'output': str(folder), 'metrics': metrics}, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='deepseek-v4.1-flash')
    p.add_argument('--nodes', type=int, default=300)
    p.add_argument('--neighbors', type=int, default=4)
    p.add_argument('--steps', type=int, default=48, help='30 minutes each; default 24 hours')
    p.add_argument('--start', default='2026-07-25T12:00:00+08:00', help='Synthetic replay clock, not source publication date')
    p.add_argument('--seed', type=int, default=120261111)
    p.add_argument('--profiles', type=Path, default=PROFILES)
    p.add_argument('--env-file', type=Path, default=ROOT / 'llm-collective-dynamics/.env')
    p.add_argument('--out-root', type=Path, default=ROOT / 'outputs/e19-twitter15-deepseek')
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--temperature', type=float, default=.65)
    p.add_argument('--max-tokens', type=int, default=4096, help='Output budget includes provider reasoning tokens')
    p.add_argument('--max-tokens-ceiling', type=int, default=16384, help='Maximum output budget after bounded truncation retries')
    p.add_argument('--max-requests', type=int, default=10000, help='Logical requests; each bounded by --attempts')
    p.add_argument('--attempts', type=int, default=5, choices=range(1, 11), help='Maximum attempts for transient API errors')
    p.add_argument('--retry-base', type=float, default=2, help='Initial exponential retry delay in seconds')
    p.add_argument('--retry-max', type=float, default=30, help='Maximum retry delay in seconds, at most 60')
    p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--fixture', action='store_true', help='Offline scripted plumbing check, zero API calls')
    args = p.parse_args()
    if min(args.steps, args.concurrency, args.max_tokens, args.max_requests, args.timeout) <= 0:
        p.error('Steps, concurrency, tokens, request budget and timeout must be positive')
    if args.retry_base < 0 or not 0 <= args.retry_max <= 60:
        p.error('Require retry-base >= 0 and 0 <= retry-max <= 60')
    if args.max_tokens_ceiling < args.max_tokens:
        p.error('max-tokens-ceiling must be >= max-tokens')
    try:
        run(args)
    except KeyboardInterrupt:
        print('Interrupted. Partial output retained; next invocation creates a new run.', file=sys.stderr)
        return 130
    except Exception as error:
        print(str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
