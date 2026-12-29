"""Compare generated animation data with a saved reference without running JavaScript."""
import json
from pathlib import Path
import sys


def frames(path):
    payload = Path(path).read_text().split('const figure1 = ', 1)[1]
    return json.JSONDecoder().raw_decode(payload)[0]['frames']


reference = frames(sys.argv[1])
candidate = frames('animation.html')
if len(reference) != 361 or reference != candidate:
    raise SystemExit('Animation differs from the recorded run')
print('All 361 frames match the saved reference exactly.')
