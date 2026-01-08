#!/usr/bin/env python3
"""
Pytest configuration and fixtures for E2E tests
"""

import pytest
import requests
import time
from typing import Generator

BASE_URL = "http://127.0.0.1:8080"
API_BASE = f"{BASE_URL}/api"


@pytest.fixture(scope="session")
def base_url() -> str:
    return BASE_URL


@pytest.fixture(scope="session")
def api_base() -> str:
    return API_BASE


@pytest.fixture(scope="session")
def server_ready(base_url: str) -> bool:
    max_retries = 30
    retry_interval = 1

    for i in range(max_retries):
        try:
            response = requests.get(base_url, timeout=5)
            if response.status_code == 200:
                print(f"Server ready at {base_url}")
                return True
        except requests.exceptions.ConnectionError:
            pass
        except requests.exceptions.Timeout:
            pass

        if i < max_retries - 1:
            time.sleep(retry_interval)

    pytest.fail(f"Server not available at {base_url} after {max_retries} retries")
    return False


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    return {
        **browser_context_args,
        "viewport": {"width": 1280, "height": 720},
        "ignore_https_errors": True,
    }


@pytest.fixture(scope="function")
def api_client(server_ready, api_base: str):
    class APIClient:
        def __init__(self, base: str):
            self.base = base

        def get(self, endpoint: str, **kwargs):
            url = f"{self.base}{endpoint}"
            return requests.get(url, timeout=30, **kwargs)

        def post(self, endpoint: str, json=None, **kwargs):
            url = f"{self.base}{endpoint}"
            return requests.post(url, json=json, timeout=30, **kwargs)

    return APIClient(api_base)
