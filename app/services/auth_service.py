"""
AUTH SERVICE
------------
Two responsibilities:

1. PASSWORD HASHING
   We NEVER store plain passwords. bcrypt turns "mypassword123" into
   "$2b$12$rJ8...randomhash..." — a one-way transformation.
   On login we hash the attempt and compare hashes, never the original.

2. JWT TOKENS
   After login, we create a signed token containing:
     { "sub": "clinician_id", "role": "admin", "exp": <timestamp> }
   
   The SECRET_KEY signs it. Anyone can READ the token (base64 decoded),
   but they can't FAKE one without the secret key.
   
   Token expires after ACCESS_TOKEN_EXPIRE_MINUTES — clinician must re-login.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional
from jose import JWTError, jwt
from passlib.context import CryptContext
import os

# ── Config ────────────────────────────────────────────────────────────────────
# In production, set SECRET_KEY as an environment variable — never hardcode it
SECRET_KEY = os.getenv("SECRET_KEY", "super-secret-key-change-in-production-please")
ALGORITHM = "HS256"                          # HMAC with SHA-256
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 8        # 8-hour sessions for clinicians

# ── Password hashing ─────────────────────────────────────────────────────────
# bcrypt automatically salts + hashes. "deprecated=auto" upgrades old hashes.
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(plain_password: str) -> str:
    """Turn a plain password into a bcrypt hash for storage."""
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Check if a plain password matches a stored hash."""
    return pwd_context.verify(plain_password, hashed_password)


# ── JWT tokens ────────────────────────────────────────────────────────────────

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create a signed JWT token.
    `data` usually contains: { "sub": str(clinician_id), "role": "clinician" }
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """
    Decode and verify a JWT token.
    Raises JWTError if the token is invalid, expired, or tampered with.
    """
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
