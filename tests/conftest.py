import socket

import pytest


@pytest.fixture(autouse=True)
def no_network_no_keys(monkeypatch):
    """Testes nunca usam rede nem variáveis de provedor do ambiente."""
    for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)

    def blocked(*args, **kwargs):
        raise RuntimeError("acesso à rede bloqueado nos testes")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
