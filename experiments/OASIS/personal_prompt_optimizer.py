"""Create individually rendered prompt banks from API-edited role rules and stable preferences."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
import time

from local_vllm import write
from prompt_search import NoRedirect

ROLES = ('curator', 'specialist', 'conversationalist', 'storyteller', 'quiet_reader')
PREFERENCES = {
    'audience': ('close peers', 'professional peers', 'curious general readers', 'a niche community', 'local contacts'),
    'preferred_content': ('practical takeaways', 'interesting context', 'first-hand observations', 'useful concrete details', 'an unusual but relevant angle'),
    'format': ('short takeaway plus source', 'brief explanation', 'context with attribution', 'concise personal observation', 'question with context'),
    'voice': ('matter-of-fact', 'warm and measured', 'curious', 'plain and direct', 'light and conversational'),
    'sharing_standard': ('direct relevance', 'new and actionable information', 'adds a distinct perspective', 'source and context are clear', 'a useful conversation is likely'),
}


def stable_personas(count=600):
    rng = random.Random('personal-prompt-preferences-v1')
    seen = set()
    roles = [role for role in ROLES for _ in range(count // len(ROLES))]
    roles.extend(ROLES[:count % len(ROLES)])
    rng.shuffle(roles)
    for i, role in enumerate(roles):
        while True:
            traits = {k: rng.choice(v) for k, v in PREFERENCES.items()}
            signature = (role, *traits.values())
            if signature not in seen:
                seen.add(signature)
                break
        yield i, role, traits


def render(rules):
    agents = []
    for i, role, traits in stable_personas():
        r = rules['roles'][role]
        personal = (
            f"Your audience: {traits['audience']}. You tend to value {traits['preferred_content']}. "
            f"Your standard for resharing is {traits['sharing_standard']}. {r['share']} "
            f"If you were composing a post, your preferred format is {traits['format']}; "
            f"your voice is {traits['voice']}. {r['creation']}"
        )
        agents.append(dict(agent=i, role=role, preferences=traits, guidance=personal))
    assert len({row['guidance'] for row in agents}) == len(agents)
    return dict(schema=1, shared_guidance=rules['shared_guidance'], agents=agents)


def proposal(path, evidence, previous, env_file, mode=None):
    from dotenv import load_dotenv
    load_dotenv(env_file, override=False)
    base, key = os.environ['LCD_API_BASE'].rstrip('/'), os.environ['LCD_API_KEY']
    parts = urlsplit(base)
    if parts.scheme != 'https' or not parts.netloc or any((parts.username, parts.password, parts.query, parts.fragment)):
        raise ValueError('Optimizer requires an HTTPS API endpoint')
    endpoint = base if base.endswith('/chat/completions') else base + '/chat/completions'
    task = (
        'Write or refine micro-level Twitter user prompts for a fixed simulation. Optimize prompts only. '
        'The fixed shared policy prefers relevant items with genuine new value, and discounts repeated exposure '
        'as independent evidence. Preserve the decision menu. Each agent already sees its own bio, topics, '
        'five personal preferences, first/repeated exposure count, visible source caption, visible author and '
        'likes. It cannot see the linked image, know what the links prove, or tell who contributed the likes. '
        'The simulator decides exposure separately; never ask an agent to control exposure or hit a count. '
        'Early overshoot in some scenarios and undershoot in others require cue-dependent behavior, not '
        'an across-the-board repost boost or suppression. Where visual content is not visible, it is legitimate to '
        'pass on a clearly relevant attributed pointer without claiming to verify the image; otherwise refrain. '
        'Personal rules should distinguish why this user would share, react privately, or do nothing. '
        'Give roles different posting formats and attribution or voice habits; no generated message output. '
        'Never mention event names, outcome labels, target counts, dates, or test data in the prompts. '
        'Base evidence is aggregate and anonymized; role diagnostics, if present, are behavioral observations '
        'and not real role-level targets. Mutate broadly usable criteria, not counts or quotas. '
        'Return only JSON: {"shared_guidance":"one sentence", "roles": {"curator":{"share":"...",'
        '"creation":"..."}, ...}, "rationale":"two concise sentences"}. Include all five roles and limit each '
        'rule to 180 characters. Role names: ' + ', '.join(ROLES) + '.'
    )
    if mode == 'fallback':
        task += (' This refinement will retain the old shared policy and add a short preference tie-breaker. '
                 'Do not add mandatory source, novelty, relevance, or role tests. The prior variants made '
                 'one story more accurate while making another much worse. Keep the baseline criteria as the '
                 'default; let an individual preference resolve a close choice when one visible, articulable '
                 'cue matches it. Creation preferences are descriptive and must not require writing in order to repost.')
    payload = dict(model='deepseek-v4.1-flash', temperature=.4, max_tokens=12288, messages=[
        dict(role='system',content=task), dict(role='user',content=json.dumps(
            dict(aggregate_training_evidence=evidence, previous_role_rules=previous)))])
    write(path / 'optimizer-input.json', payload)
    req = Request(endpoint, json.dumps(payload).encode(),
                  {'Content-Type':'application/json','Authorization':'Bearer '+key})
    for attempt in range(3):
        try:
            with build_opener(NoRedirect()).open(req, timeout=120) as res:
                response = json.load(res)
            break
        except (URLError, TimeoutError) as ex:
            status = ex.code if isinstance(ex, HTTPError) else None
            if attempt == 2 or status is not None and status not in (429,500,502,503,504):
                raise RuntimeError(f'Optimizer failed: {type(ex).__name__}, HTTP {status}') from None
            time.sleep(2 ** attempt)
    options = response.get('choices') or []
    if not options or options[0].get('finish_reason') != 'stop':
        raise RuntimeError('Optimizer did not return a completed proposal')
    text = (options[0]['message'].get('content') or '').strip()
    obj = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', text))
    if set(obj['roles']) != set(ROLES) or len(obj['shared_guidance']) > 380:
        raise ValueError('Incomplete or oversized role proposal')
    for fields in obj['roles'].values():
        if set(fields) != {'share','creation'} or any(not isinstance(v,str) or not v.strip() or len(v)>250 for v in fields.values()):
            raise ValueError('Invalid role rule')
    write(path / 'role-rules.json', obj)
    bank = render(obj)
    if previous is not None and mode != 'fallback':
        bank['policy_mode'] = 'replace'
    write(path / 'prompt-bank.json', bank)
    write(path / 'optimizer-receipt.json', dict(model=response.get('model'),usage=response.get('usage')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('evidence', type=Path)
    p.add_argument('--fallback-refinement', action='store_true')
    p.add_argument('--previous', type=Path)
    p.add_argument('--env-file', type=Path, default=Path('llm-collective-dynamics/.env'))
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    evidence = json.loads(a.evidence.read_text(encoding='utf-8-sig'))
    previous = json.loads(a.previous.read_text(encoding='utf-8')) if a.previous else None
    proposal(a.output, evidence, previous, a.env_file, 'fallback' if a.fallback_refinement else None)
