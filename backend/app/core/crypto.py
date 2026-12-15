"""Field-level encryption (AES-256-GCM) with key rotation, and blind indexes for lookups.

Ciphertext format: ``enc:v1:<kid>:<base64(nonce12 || ciphertext || tag16)>``.
Keys come from ``MEDPREDICT_ENCRYPTION_KEYS`` ("kid:base64key,kid2:base64key"); the first
key encrypts, all keys decrypt (rotation without downtime). In production, keys are
injected from Azure Key Vault / AWS KMS via the CSI secrets driver — never committed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from functools import lru_cache

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import String, Text
from sqlalchemy.types import TypeDecorator

from medpredict.config import get_settings

PREFIX = "enc:v1:"


@lru_cache
def _keys() -> tuple[str, dict[str, bytes]]:
    pairs = [p.split(":", 1) for p in get_settings().encryption_keys.split(",") if p.strip()]
    keys = {kid.strip(): base64.b64decode(k.strip()) for kid, k in pairs}
    for kid, key in keys.items():
        if len(key) != 32:
            raise ValueError(f"Encryption key '{kid}' must be 32 bytes (AES-256)")
    return pairs[0][0].strip(), keys


def encrypt(plaintext: str | None, aad: bytes = b"medpredict") -> str | None:
    if plaintext is None:
        return None
    kid, keys = _keys()
    nonce = os.urandom(12)
    ct = AESGCM(keys[kid]).encrypt(nonce, plaintext.encode(), aad)
    return f"{PREFIX}{kid}:{base64.b64encode(nonce + ct).decode()}"


def decrypt(token: str | None, aad: bytes = b"medpredict") -> str | None:
    if token is None or not token.startswith(PREFIX):
        return token
    kid, payload = token[len(PREFIX):].split(":", 1)
    raw = base64.b64decode(payload)
    return AESGCM(_keys()[1][kid]).decrypt(raw[:12], raw[12:], aad).decode()


def blind_index(value: str, purpose: str = "mrn") -> str:
    """Deterministic HMAC-SHA256 so encrypted identifiers can still be searched for equality."""
    kid, keys = _keys()
    k = hashlib.sha256(b"blind-index:" + purpose.encode() + keys[kid]).digest()
    return hmac.new(k, value.strip().upper().encode(), hashlib.sha256).hexdigest()


class EncryptedString(TypeDecorator):
    """SQLAlchemy column type transparently encrypting on write and decrypting on read."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return encrypt(None if value is None else str(value))

    def process_result_value(self, value, dialect):
        return decrypt(value)


__all__ = ["EncryptedString", "String", "blind_index", "decrypt", "encrypt"]
