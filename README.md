# ap-three-way-match

AP three-way invoice match and exception triage. Week 1: synthetic ERP world, invoice renderer, gold sets and frozen targets. See eval/ and docs.

```
docker compose -f infra/docker-compose.yml up -d --wait
uv run apmatch generate
uv run apmatch load
uv run apmatch render --per-template 5
```
