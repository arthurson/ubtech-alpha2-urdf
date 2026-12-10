"""Delete one published policy from a `policies` branch checkout and prune index.json.

Used by .github/workflows/delete-policy.yml (standard library only):
  python rl/delete_policy.py --dest /tmp/pol --path walk/walk-20261202-0928

Only <task>/<name> (the layout publish.py writes) is accepted. `loop/...` state and
champion checkpoints are never touched. The directory is removed and every index.json
entry with that path (or id) is dropped.
"""
import argparse, json, os, re, shutil, sys

TASKS = ('stand', 'walk', 'walk_ref', 'walk_lib', 'getup_back', 'getup_front')
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$')


def load_json(path, default):
    try:
        with open(path, encoding='utf-8') as f: return json.load(f)
    except (OSError, ValueError): return default


def check_path(path):
    parts = (path or '').strip('/').split('/')
    if len(parts) != 2 or parts[0] not in TASKS or not NAME_RE.match(parts[1]):
        raise SystemExit('path must be <task>/<name> with task one of %s and name %s' % (', '.join(TASKS), NAME_RE.pattern))
    return '/'.join(parts)


def delete_policy(dest, path):
    """Remove <dest>/<task>/<name> and its index entries. Returns the removed entry or None."""
    path = check_path(path)
    d = os.path.join(dest, *path.split('/'))
    if os.path.commonpath([os.path.abspath(d), os.path.abspath(dest)]) != os.path.abspath(dest):
        raise SystemExit('path escapes dest: %s' % path)

    idx_path = os.path.join(dest, 'index.json')
    idx = load_json(idx_path, None)
    if not isinstance(idx, dict) or not isinstance(idx.get('policies'), list):
        raise SystemExit('no index.json / policies list in %s' % dest)
    pols = [p for p in idx['policies'] if isinstance(p, dict)]
    removed = next((p for p in pols if p.get('path') == path or p.get('id') == path), None)

    if os.path.isdir(d):
        if not os.path.isfile(os.path.join(d, 'policy.onnx')):
            raise SystemExit('refusing to delete %s: no policy.onnx' % path)
        shutil.rmtree(d)
    elif removed is None:
        raise SystemExit('no such policy: %s' % path)

    kept = [p for p in pols if p.get('path') != path and p.get('id') != path]
    idx['policies'] = kept
    with open(idx_path, 'w', encoding='utf-8') as f:
        json.dump(idx, f, indent=1)
        f.write('\n')
    return removed


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', required=True)
    ap.add_argument('--path', required=True)
    a = ap.parse_args()
    e = delete_policy(a.dest, a.path)
    print('deleted %s%s' % (a.path, '' if e is None else ' (index entry was present)'), file=sys.stderr)
