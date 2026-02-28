"""
AUTH DEPENDENCIES
-----------------
FastAPI uses "dependency injection" — you declare what a route NEEDS
and FastAPI provides it automatically.

Here we define reusable guards:

  get_current_clinician  → any logged-in user (admin or clinician)
  require_admin          → only admins

Usage in a router:
  @router.get("/secret")
  def secret_route(current_user = Depends(get_current_clinician)):
      ...  # only reachable with a valid JWT

  @router.post("/admin-only")
  def admin_route(current_user = Depends(require_admin)):
      ...  # only reachable by admins
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from jose import JWTError

from app.database import get_db
from app.models.clinician import Clinician, RoleEnum
from app.services.auth_service import decode_token

# Tells FastAPI: "look for a Bearer token at /auth/login"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_current_clinician(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> Clinician:
    """
    Extracts the JWT from the Authorization header, decodes it,
    and loads the clinician from the database.
    Raises 401 if anything is wrong.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token. Please log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_token(token)
        clinician_id: str = payload.get("sub")
        if clinician_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    clinician = db.query(Clinician).filter(Clinician.id == int(clinician_id)).first()
    if clinician is None or not clinician.is_active:
        raise credentials_exception
    return clinician


def require_admin(
    current_user: Clinician = Depends(get_current_clinician),
) -> Clinician:
    """
    Extends get_current_clinician — also checks the role is 'admin'.
    Raises 403 Forbidden if the user is a regular clinician.
    """
    if current_user.role != RoleEnum.admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required.",
        )
    return current_user
