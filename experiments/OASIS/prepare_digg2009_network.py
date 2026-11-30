"""Build a reproducible 600-agent OASIS follow graph from the released Digg 2009 archive."""
import argparse
from collections import defaultdict, deque
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile


AGENT_COUNT = 600
PUBLISHER = 32
PUBLISHER_FOLLOWERS = 73
ARCHIVE_MEMBER = 'digg_friends.csv'
SOURCE = 'https://doi.org/10.6084/m9.figshare.2062467'
SOURCE_ROWS = 1731658


def read_graph(archive):
    following = defaultdict(set)
    followers = defaultdict(set)
    rows, self_links, duplicate_links = 0, 0, 0
    with ZipFile(archive) as bundle:
        with bundle.open(ARCHIVE_MEMBER, pwd=b'digg2009_user') as content:
            stream = io.TextIOWrapper(content, encoding='utf-8-sig', newline='')
            for row in csv.reader(stream):
                mutual, timestamp, u, v = map(int, row)
                if mutual not in (0, 1) or min(u, v) <= 0:
                    raise ValueError(f'Unexpected Digg row: {row}')
                rows += 1
                if u == v:
                    self_links += 1
                    continue
                if v in following[u]:
                    duplicate_links += 1
                    continue
                following[u].add(v)
                followers[v].add(u)
    if rows != SOURCE_ROWS:
        raise ValueError(f'Expected {SOURCE_ROWS} published rows, got {rows}')
    clean = dict(raw_links=rows, self_links=self_links, duplicate_links=duplicate_links,
                 directed_edges=sum(map(len, following.values())),
                 edge_endpoints=len(following.keys() | followers.keys()))
    return following, followers, clean


def sample_network(following, followers, seed):
    rng = random.Random(seed)
    candidates = sorted(node for node, fan_set in followers.items()
                        if len(fan_set) == PUBLISHER_FOLLOWERS
                        and len(fan_set | following.get(node, set())) < AGENT_COUNT)
    if not candidates:
        raise ValueError('No eligible node with the matched publisher indegree')
    root = rng.choice(candidates)
    chosen = {root}
    queue = deque([root])
    while queue and len(chosen) < AGENT_COUNT:
        u = queue.popleft()
        neighbors = sorted(followers.get(u, set()) | following.get(u, set()))
        rng.shuffle(neighbors)
        for v in neighbors:
            if v not in chosen:
                chosen.add(v)
                queue.append(v)
                if len(chosen) == AGENT_COUNT:
                    break
    if len(chosen) != AGENT_COUNT:
        raise ValueError('The selected component did not reach 600 nodes')

    agent_to_node = sorted(chosen - {root})
    rng.shuffle(agent_to_node)
    agent_to_node.insert(PUBLISHER, root)
    node_to_agent = {node: agent for agent, node in enumerate(agent_to_node)}
    edges = sorted([node_to_agent[u], node_to_agent[v]] for u in chosen
                   for v in following.get(u, set()) if v in chosen)
    if sum(v == PUBLISHER for u,v in edges) != PUBLISHER_FOLLOWERS:
        raise ValueError('The subgraph changed the publisher indegree')
    edge_set = set(map(tuple, edges))
    reciprocity = sum((v,u) in edge_set for u,v in edges) / len(edges)
    return dict(
        agent_count=AGENT_COUNT, edges=edges, digg_node_by_agent=agent_to_node,
        provenance=dict(
            dataset='Digg 2009 directed followers', source=SOURCE, seed=seed,
            selection='breadth-first traversal of weak adjacency, induced directed subgraph',
            publisher_agent=PUBLISHER, publisher_digg_node=root,
            network_time='static snapshot', edge_direction='follower to followee',
            matched_publisher_followers=PUBLISHER_FOLLOWERS,
        ),
        stats=dict(directed_edges=len(edges), publisher_in_degree=PUBLISHER_FOLLOWERS,
                   publisher_out_degree=sum(u == PUBLISHER for u,v in edges),
                   average_out_degree=len(edges)/AGENT_COUNT,
                   reciprocated_edge_fraction=reciprocity),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    following, followers, clean = read_graph(args.archive)
    network = sample_network(following, followers, args.seed)
    network['provenance']['source_graph'] = clean
    network['provenance']['archive_sha256'] = sha256(args.archive.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(network, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(network['stats'], indent=2))


if __name__ == '__main__':
    main()