import pytest

def test_providers_config_structure():
    """All providers have required keys."""
    from tutor.provider import PROVIDERS
    for name, config in PROVIDERS.items():
        assert "type" in config
        assert "model" in config
        assert config["type"] in ("ollama", "claude", "openai")

def test_gateway_providers_have_url():
    """Gateway providers must have url and key_env."""
    from tutor.provider import PROVIDERS
    for name, config in PROVIDERS.items():
        if config["type"] in ("claude", "openai"):
            assert "url" in config, f"{name} missing url"
            assert "key_env" in config, f"{name} missing key_env"

def test_ollama_provider_no_url():
    """Ollama provider should not have url."""
    from tutor.provider import PROVIDERS
    ollama_providers = [c for c in PROVIDERS.values() if c["type"] == "ollama"]
    for config in ollama_providers:
        assert "url" not in config
