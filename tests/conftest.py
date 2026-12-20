"""Shared fixtures: a small synthetic dataset ingested into a temp SQLite."""

import pytest

from rsp.ingest import ingest
from rsp.synth import generate


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("raw"), n_samples=3000, seed=1)


@pytest.fixture(scope="session")
def db(raw_dir, tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.sqlite"
    ingest(raw_dir, path)
    return path
