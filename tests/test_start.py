from scripts.start import missing_models


def test_launcher_requires_exact_model_tags():
    tags = {'models': [{'name': 'qwen2.5:7b'}, {'name': 'qwen3-embedding:0.6b'}]}
    assert missing_models(tags, ['qwen2.5:7b-instruct', 'qwen3-embedding:0.6b']) == ['qwen2.5:7b-instruct']


def test_launcher_accepts_installed_models():
    assert missing_models({'models': [{'name': 'exact:tag'}]}, ['exact:tag']) == []
