# Workflow tests

`environments/workflow`의 LangGraph `1.2.9`에서 실행하는 synthetic orchestration suite다.

- Direct, tool-success, tool-failure-abstain의 exact node trace를 검증한다.
- Retry 0회, no hindsight route flip과 strict input type을 검증한다.
- Durable marker가 graph factory보다 먼저 존재하는지 확인한다.
- Warning/crash/orphan 뒤 자동 retry 차단, final-without-evidence recovery, no-clobber와 symlink 거부를 확인한다.
- Structural verify와 graph strict replay를 분리하고 tracked evidence에 row ID·label·trace·raw text가 없음을 확인한다.
- 모든 transaction은 repository와 겹치지 않는 temporary directory의 4행 fixture만 사용한다.

```bash
PYTHONPATH=src uv run --project environments/workflow --locked --offline --no-build \
  --python 3.11.15 python -m unittest discover -s tests/workflow -p 'test_*.py' -v
```
