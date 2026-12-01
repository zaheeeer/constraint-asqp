"""Check the ASQP Rest15/Rest16 files in data/ against the SHA-256 digests of the files used in
the paper; any missing file is first downloaded from the mirror the notebook uses."""
import hashlib, os, urllib.request
BASE = 'https://raw.githubusercontent.com/NilsHellwig/llm-prompting-asqp/main/datasets/asqp'
SHA256 = {
    'rest15/train.txt': 'faab177b3940347a86ea18a1357c9f81041f353ea59906a4b83f5160e93c461e',
    'rest15/dev.txt':   '338b4587c50828fa38aa8f7e644837f8c195a9224bdc6063e6b2ce988ec729cd',
    'rest15/test.txt':  '6f94a7c19bc5b90c501635fc70a1a29d4e1ded6caeec99005e3b78a5f45193df',
    'rest16/train.txt': '0c09232b83572bc38c7f91a1a0b0e40c2b2d3eb0f276ca77747d559885551e21',
    'rest16/dev.txt':   '0f0df7b80269d670be6c075d43560da5621703ab38dda6bae3fd16b989e2d6f4',
    'rest16/test.txt':  '2eddc25558551fe6583a82b27526fb7983713f14e5a24cbd29c307076479538f',
}
here = os.path.dirname(os.path.abspath(__file__))
for rel, digest in SHA256.items():
    dst = os.path.join(here, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f'{BASE}/{rel}', dst)
    got = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
    print(('ok  ' if got == digest else 'MISMATCH ') + rel)
