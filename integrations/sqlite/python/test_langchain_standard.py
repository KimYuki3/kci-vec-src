# LangChain's standard tests for vector stores (langchain-tests), run on sqlite_kcivec.langchain.SQLiteKcivec.
# pip install langchain-tests pytest pytest-asyncio
# Run:  python -m pytest test_langchain_standard.py -o asyncio_mode=auto
# In the source tree the built library (kcivec.dll / .so / .dylib) has to be in sqlite_kcivec/ first, as for the other tests here.
import pytest

pytest.importorskip("langchain_tests")
from langchain_tests.integration_tests import VectorStoreIntegrationTests  # noqa: E402
from sqlite_kcivec.langchain import SQLiteKcivec  # noqa: E402


class TestSQLiteKcivec(VectorStoreIntegrationTests):
    @pytest.fixture()
    def vectorstore(self, tmp_path):
        yield SQLiteKcivec("docs", None, self.get_embeddings(), db_file=str(tmp_path / "t.db"))
