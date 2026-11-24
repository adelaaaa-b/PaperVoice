"""Current pages and product service never re-enable retired HTTP routes."""
from fastapi.testclient import TestClient
import speaker_anon.api as api
from speaker_anon.config import cache_key, load_config


def test_current_pages_and_removed_routes(tmp_path, monkeypatch):
    config = load_config()
    config['output_dir'] = str(tmp_path)
    monkeypatch.setattr(api, 'load_config', lambda: config)
    monkeypatch.setattr(api.Workspaces, 'start', lambda self: None)
    monkeypatch.setenv('PAPERVOICE_LEGACY_API', '1')
    with TestClient(api.app) as client:
        for path in ('/', '/studio', '/how-it-works'):
            assert client.get(path).status_code == 200
        assert client.get('/healthz').json() == {'alive': True}
        assert client.get('/readyz').status_code == 503
        boot = client.get('/api/v2/bootstrap').json()
        assert len(boot['voices']) == 3
        for path in ('/api/jobs/old', '/api/studio', '/api/research', '/api/benchmarks'):
            assert client.get(path).status_code == 404
        assert client.post('/api/jobs').status_code == 404


def test_cache_key_changes_with_its_inputs():
    original = dict(input='abc', model='1', target='6081', reference='hello')
    for field in original:
        assert cache_key(**{**original, field: 'changed'}) != cache_key(**original)
