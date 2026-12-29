import sys

import pytest


@pytest.fixture(autouse=True)
def _block_external_access(monkeypatch):
    """Fail on accidental network access or discovery of developer credentials.

    Tests use the installed Google and Requests packages. Mock only the external
    boundary in each test; never return a successful response by default.
    """
    import socket

    import google.auth

    def blocked(*args, **kwargs):
        pytest.fail("Unexpected network/ADC access: mock the external boundary")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(google.auth, "default", blocked)


@pytest.fixture(autouse=True)
def _stub_dataiku_basellm(monkeypatch):
    """Stub only DSS-owned base classes; this does not prove DSS discovery."""

    dataiku = type(sys)("dataiku")
    dataiku_llm = type(sys)("dataiku.llm")
    dataiku_llm_python = type(sys)("dataiku.llm.python")

    class BaseLLM:  # minimal stub for import
        pass

    class BaseEmbeddingModel:  # minimal stub for import
        pass

    dataiku_llm_python.BaseLLM = BaseLLM
    dataiku_llm_python.BaseEmbeddingModel = BaseEmbeddingModel

    monkeypatch.setitem(sys.modules, "dataiku", dataiku)
    monkeypatch.setitem(sys.modules, "dataiku.llm", dataiku_llm)
    monkeypatch.setitem(sys.modules, "dataiku.llm.python", dataiku_llm_python)
