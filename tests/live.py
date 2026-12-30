"""Opt-in model tests; ordinary pytest never probes or downloads models."""
import os


def enabled():
    return os.environ.get('REPOMIND_INTEGRATION') == '1'
