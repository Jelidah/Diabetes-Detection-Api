"""
AUTH ROUTER
-----------
POST /auth/register  → Admin creates a new clinician account
POST /auth/login     → Clinician logs in, gets JWT token
GET  /auth/me        → Get your own profile
GET  /auth/clinicians        → Admin: list all clinicians
PATCH /auth/clinicians/{id} → Admin: update/deactivate a clinician
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.database import get_db
from app.models.clinician import Clinician, RoleEnum
from app.schemas.auth import (
    ClinicianRegister, ClinicianLogin,
    TokenResponse, ClinicianResponse, ClinicianUpdate
)
from app.services.auth_service import (
    hash_password, verify_password,
    create_access_token, ACCESS_TOKEN_EXPIRE_MINUTES
)
from app.dependencies import get_current_clinician, require_admin

router = APIRouter()


@router.post("/register", response_model=ClinicianResponse, status_code=201,
             summary="Admin: Register a new clinician account")
def register(
    payload: ClinicianRegister,
    db: Session = Depends(get_db),
    _admin: Clinician = Depends(require_admin),   # only admins can create accounts
):
    """
    Creates a new clinician account.
    Password is hashed with bcrypt before storage — never stored in plain text.
    """
    existing = db.query(Clinician).filter(Clinician.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered.")

    new_clinician = Clinician(
        full_name=payload.full_name,
        email=payload.email,
        hashed_password=hash_password(payload.password),
        role=payload.role,
    )
    db.add(new_clinician)
    db.commit()
    db.refresh(new_clinician)
    return new_clinician


@router.post("/login", response_model=TokenResponse, summary="Clinician login → returns JWT token")
def login(payload: ClinicianLogin, db: Session = Depends(get_db)):
    """
    Validates credentials and returns a JWT token.
    
    Flow:
    1. Find clinician by email
    2. Verify password against stored hash
    3. Generate JWT token with clinician ID + role embedded
    4. Return token — frontend stores this and sends it with every request
    """
    clinician = db.query(Clinician).filter(Clinician.email == payload.email).first()

    # Deliberate vague error message — don't reveal whether email exists
    if not clinician or not verify_password(payload.password, clinician.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    if not clinician.is_active:
        raise HTTPException(status_code=403, detail="Account has been deactivated.")

    token = create_access_token(data={
        "sub": str(clinician.id),
        "role": clinician.role.value,
        "name": clinician.full_name,
    })

    return TokenResponse(
        access_token=token,
        clinician_id=clinician.id,
        full_name=clinician.full_name,
        role=clinician.role.value,
        expires_in_minutes=ACCESS_TOKEN_EXPIRE_MINUTES,
    )


@router.get("/me", response_model=ClinicianResponse, summary="Get your own profile")
def get_me(current_user: Clinician = Depends(get_current_clinician)):
    return current_user


@router.get("/clinicians", response_model=List[ClinicianResponse],
            summary="Admin: List all clinician accounts")
def list_clinicians(
    db: Session = Depends(get_db),
    _admin: Clinician = Depends(require_admin),
):
    return db.query(Clinician).all()


@router.patch("/clinicians/{clinician_id}", response_model=ClinicianResponse,
              summary="Admin: Update or deactivate a clinician")
def update_clinician(
    clinician_id: int,
    payload: ClinicianUpdate,
    db: Session = Depends(get_db),
    _admin: Clinician = Depends(require_admin),
):
    clinician = db.query(Clinician).filter(Clinician.id == clinician_id).first()
    if not clinician:
        raise HTTPException(status_code=404, detail="Clinician not found.")

    if payload.full_name is not None:
        clinician.full_name = payload.full_name
    if payload.is_active is not None:
        clinician.is_active = payload.is_active
    if payload.role is not None:
        clinician.role = payload.role

    db.commit()
    db.refresh(clinician)
    return clinician
