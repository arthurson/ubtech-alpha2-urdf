"""Unit test for the policy deleter (no GitHub / network):  python rl/test_delete_policy.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delete_policy import delete_policy

d = tempfile.mkdtemp()
def mk(path, body=b'x'):
    p = os.path.join(d, *path.split('/')); os.makedirs(p)
    open(os.path.join(p, 'policy.onnx'), 'wb').write(body)
    open(os.path.join(p, 'meta.json'), 'w').write('{}')

def write_idx(pols):
    json.dump({'version': 1, 'policies': pols}, open(os.path.join(d, 'index.json'), 'w'), indent=1)

mk('walk/walk-a'); mk('walk/walk-b'); mk('stand/stand-a')
write_idx([{'id': 'walk/walk-a', 'path': 'walk/walk-a', 'task': 'walk'},
           {'id': 'walk/walk-b', 'path': 'walk/walk-b', 'task': 'walk'},
           {'id': 'stand/stand-a', 'path': 'stand/stand-a', 'task': 'stand'}])

e = delete_policy(d, 'walk/walk-a')
assert e and e['id'] == 'walk/walk-a'
assert not os.path.exists(os.path.join(d, 'walk', 'walk-a'))
assert os.path.exists(os.path.join(d, 'walk', 'walk-b')) and os.path.exists(os.path.join(d, 'stand', 'stand-a'))
idx = json.load(open(os.path.join(d, 'index.json')))
assert [p['id'] for p in idx['policies']] == ['walk/walk-b', 'stand/stand-a']

# a repeated delete is idempotent while the index entry still exists, otherwise it errors
write_idx([{'id': 'walk/walk-a', 'path': 'walk/walk-a', 'task': 'walk'}])
assert delete_policy(d, 'walk/walk-a') and json.load(open(os.path.join(d, 'index.json')))['policies'] == []
try:
    delete_policy(d, 'walk/walk-a'); raise AssertionError('missing policy should fail')
except SystemExit:
    pass

# only the normal publish layout is accepted; loop state / traversal is never touched
mk('walk/walk-safe')
write_idx([{'id': 'walk/walk-safe', 'path': 'walk/walk-safe', 'task': 'walk'}])
for bad in ('walk', 'loop/x', 'walk/../x', '../walk/x', 'walk/walk-safe/extra', 'walk/walk safe', 'walk//x'):
    try:
        delete_policy(d, bad); raise AssertionError('accepted bad path: ' + bad)
    except SystemExit:
        pass
assert os.path.exists(os.path.join(d, 'walk', 'walk-safe'))

# a directory without policy.onnx is refused even when listed
os.makedirs(os.path.join(d, 'walk', 'empty'))
write_idx([{'id': 'walk/empty', 'path': 'walk/empty', 'task': 'walk'}])
try:
    delete_policy(d, 'walk/empty'); raise AssertionError('empty dir should fail')
except SystemExit:
    pass
assert os.path.isdir(os.path.join(d, 'walk', 'empty'))

print('ALL DELETE POLICY TESTS PASSED')
