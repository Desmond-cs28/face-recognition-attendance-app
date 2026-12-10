"""Admin tokens for browsers that drop the session cookie."""

import secrets

from constants import ADMIN_USERNAME, AUTH_SCHEME, EMPTY_TEXT


_TOKENS = {}


def issue_token():
    token = secrets.token_urlsafe(32)
    _TOKENS[token] = ADMIN_USERNAME
    return token


def revoke_token(token):
    if not token:
        return
    _TOKENS.pop(token, None)


def token_from_header(header_value):
    if not header_value:
        return None
    prefix = f"{AUTH_SCHEME} "
    if not header_value.startswith(prefix):
        return None
    token = header_value[len(prefix):].strip()
    if token == EMPTY_TEXT:
        return None
    return token


def token_is_valid(token):
    if token is None:
        return False
    return _TOKENS.get(token) == ADMIN_USERNAME
