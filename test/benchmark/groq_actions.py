"""Run from the checkout root on an isolated GitHub-hosted runner."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests
import yaml
from sqlalchemy import create_engine, inspect

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from groq_client import GroqClient, Pause
from groq_eval import evaluate, export_results

SCHEMAS = SRC / 'test/benchmark/schemas'
ROOT = Path(os.environ.get('RUNNER_TEMP', '/tmp'))
MODEL = os.environ.get('GROQ_MODEL', 'openai/gpt-oss-120b')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):
            h.update(block)
    return h.hexdigest()
def fetch(name,url,expected,drive=False):
    dest=ROOT/name
    for candidate in (dest,):
        if candidate.exists() and sha(candidate)==expected:
            return candidate
    tmp=ROOT/(name+'.part')
    for attempt in range(3):
        try:
            if drive and attempt==1:
                import gdown
                gdown.download(id='13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG',output=str(tmp),quiet=False)
            else:
                with requests.get(url,stream=True,timeout=(20,150)) as response:
                    response.raise_for_status()
                    with tmp.open('wb') as f:
                        for block in response.iter_content(2**20):f.write(block)
            if sha(tmp)==expected:
                tmp.replace(dest)
                return dest
        except Exception as exc:
            print('Download retry',name,type(exc).__name__)
        time.sleep(2)
    raise RuntimeError(f'Could not verify {name}. Source {url}')
REV='5b256b5a9c17478f06ed6912612e9a14d17065c8'
def download():
    DATA=fetch('mini_dev_postgresql.jsonl',f'https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/{REV}/data/mini_dev_postgresql.jsonl',
               'ff8b561724d8e643bc906434e9e612cc43a782a385764f1c288ffe82c73cbc2c')
    cases=[json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    assert len(cases)==len({x['question_id'] for x in cases})==500
    assert len({x['db_id'] for x in cases})==11 and all((SCHEMAS/x['db_id']/'schema.yaml').exists() for x in cases)
    print('Verified 500 questions. Getting database archive…')
    DUMP=fetch('bird-data.zip','https://drive.usercontent.google.com/download?id=13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG&export=download&confirm=t',
               'aeb211c0e39010bbdae3838bb5e8bd27dc446ed77495b1709f85ccc9bf67f2be',True)
    print('BIRD archive verified.')


def run(command):
    if command == 'download':
        return download()
    secret = os.environ.pop('GROQ_API_KEY', '').strip()
    if not secret:
        raise Pause('GROQ_API_KEY is unavailable to this branch.')
    client = GroqClient(MODEL, lambda: secret)
    if command == 'check':
        client.check()
        reply = client.generate_json(
            json_schema={'type': 'object', 'properties': {'ok': {'type': 'boolean'}}, 'required': ['ok']},
            messages=[{'role': 'user', 'content': 'Return the JSON object {"ok":true}.'}])
        if reply.get('ok') is not True:
            raise Pause('JSON connectivity check failed.')
        print('Groq JSON check passed.')
        return
    if command != 'run':
        raise ValueError('Use check, download or run')
    data = ROOT / 'mini_dev_postgresql.jsonl'
    if sha(data) != 'ff8b561724d8e643bc906434e9e612cc43a782a385764f1c288ffe82c73cbc2c':
        raise Pause('Unexpected dataset version.')
    cases = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    engine = create_engine('postgresql+psycopg2:///gqlbird', pool_pre_ping=True)
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SHOW transaction_read_only').scalar() == 'on'
        tables = set(inspect(conn).get_table_names(schema='public'))
        required = {t['db_table'].strip('"') for p in SCHEMAS.glob('*/schema.yaml')
                    for t in yaml.safe_load(p.read_text())['tables']}
        assert len(required) == 75 and required <= tables, sorted(required - tables)
    folder = SRC / 'bird-results'
    folder.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256((os.environ['GITHUB_SHA'] + MODEL + sha(data)).encode()).hexdigest()
    evaluate(cases, client, engine, SCHEMAS, folder, fingerprint)
    summary = export_results(folder)
    if summary['remaining']:
        raise Pause('Incomplete run. Rerun this job after quota recovery to reuse its checkpoint.')


if __name__ == '__main__':
    try:
        run(sys.argv[1])
    except Pause as exc:
        sys.exit(str(exc))
