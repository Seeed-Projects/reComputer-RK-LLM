#!/usr/bin/env python3
"""Upload the board-validated Gemma package from an Actions runner to the Hub."""
# Dependencies (httpx, huggingface_hub) are installed in the workflow venv,
# not in the repository environment.
# pyright: reportMissingImports=false, reportOptionalMemberAccess=false
import hashlib
import os
import re
import time
from pathlib import Path

import httpx
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[1]
DEFINITION = ROOT / 'models/llm/gemma-4-e2b-it/rk3572/w4a16.env'
REPO_ID = 'HanzoHuang/Gemma-4-E2B-it-RKNN3'
UPSTREAM = 'google/gemma-4-E2B-it'
UPSTREAM_REVISION = '4adf15748de9e1a0097b6274cee9c15836c41c37'
PREFIX = 'RK3572/w4a16'


def retry(label, operation):
    for attempt in range(1, 11):
        try:
            return operation()
        except (httpx.TransportError, HfHubHTTPError) as error:
            if isinstance(error, HfHubHTTPError) and error.response.status_code not in (408, 429) and error.response.status_code < 500:
                raise
            if attempt == 10:
                raise
            print(f'{label}: transient network failure, retry {attempt}/10', flush=True)
            time.sleep(min(5 * attempt, 30))


def main():
    token = os.environ['HF_TOKEN']
    assert token, 'Configure the repository HF_TOKEN Actions secret.'
    values = dict(line.split('=', 1) for line in DEFINITION.read_text().splitlines()
                  if line and not line.startswith('#'))
    assert values['VALIDATION_STATUS'] == 'passed'
    assert values['RKNN3_TOOLKIT_VERSION'].startswith('1.1.')
    source = Path(os.environ['SOURCE_DIR']).resolve(strict=True)
    files = []
    checksums = []
    for name in ('MODEL', 'WEIGHT', 'VOCAB', 'EMBED', 'ROPE', 'EMBED_PLE'):
        filename = values.get(name + '_FILE')
        if not filename and name in ('ROPE', 'EMBED_PLE'):
            continue
        assert filename and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', filename)
        path = source / filename
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert actual == values[name + '_SHA256'], filename
        checksums.append(f'{actual}  {filename}\n')
        files.append(CommitOperationAdd(path_in_repo=f'{PREFIX}/{filename}', path_or_fileobj=path))
        print(f'Verified {filename}', flush=True)

    api = HfApi(token=token)
    # The pinned Gemma 4 source model card declares Apache-2.0. It has no
    # separate LICENSE file; include the canonical license and conversion notice.
    files.extend([
        CommitOperationAdd(path_in_repo='LICENSE', path_or_fileobj=ROOT / 'docs/huggingface/LICENSE-2.0.txt'),
        CommitOperationAdd(path_in_repo='NOTICE', path_or_fileobj=ROOT / 'docs/huggingface/gemma-4-NOTICE.txt'),
        CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=ROOT / 'docs/huggingface/gemma-4-e2b-it-rknn3.md'),
        CommitOperationAdd(path_in_repo=f'{PREFIX}/SHA256SUMS', path_or_fileobj=''.join(checksums).encode()),
    ])
    retry('Create model repository', lambda: api.create_repo(REPO_ID, repo_type='model', private=False, exist_ok=True))
    commit = retry('Upload artifacts', lambda: api.create_commit(
        repo_id=REPO_ID, repo_type='model', operations=files,
        commit_message='Publish board-validated RK3572 W4A16 text artifacts'))
    revision = commit.oid
    assert re.fullmatch(r'[0-9a-f]{40}', revision)
    print(f'Published https://huggingface.co/{REPO_ID}/tree/{revision}/{PREFIX}', flush=True)
    if output := os.environ.get('GITHUB_OUTPUT'):
        try:
            with open(output, 'a') as target:
                target.write(f'hf_revision={revision}\n')
        except OSError as error:
            print(f'Warning: could not write GITHUB_OUTPUT: {error}', flush=True)
    if summary := os.environ.get('GITHUB_STEP_SUMMARY'):
        try:
            with open(summary, 'a') as target:
                target.write(f'Published https://huggingface.co/{REPO_ID}/tree/{revision}/{PREFIX}\n\n')
                target.write(f'Pin model download URLs to revision `{revision}`.\n')
        except OSError as error:
            print(f'Warning: could not write GITHUB_STEP_SUMMARY: {error}', flush=True)


if __name__ == '__main__':
    main()
