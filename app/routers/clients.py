"""
CLIENTS ROUTER
--------------
POST /clients/         → Register a new client (patient)
GET  /clients/         → Search clients by name or ref
GET  /clients/{id}     → Get a client's full profile + prediction history
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Optional
import random, string

from app.database import get_db
from app.models.client import Client
from app.models.clinician import Clinician
from app.schemas.client import ClientCreate, ClientResponse, ClientSearchResponse
from app.dependencies import get_current_clinician

router = APIRouter()


def generate_client_ref(db: Session) -> str:
    """Generate a unique client reference like CLT-00042."""
    while True:
        ref = "CLT-" + "".join(random.choices(string.digits, k=5))
        if not db.query(Client).filter(Client.client_ref == ref).first():
            return ref


@router.post("/", response_model=ClientResponse, status_code=201,
             summary="Register a new client/patient")
def create_client(
    payload: ClientCreate,
    db: Session = Depends(get_db),
    current_user: Clinician = Depends(get_current_clinician),
):
    """
    Registers a new client in the system.
    A unique reference number (e.g. CLT-00042) is auto-generated.
    The clinician who registers the client is recorded.
    """
    client = Client(
        **payload.model_dump(),
        client_ref=generate_client_ref(db),
        clinician_id=current_user.id,
    )
    db.add(client)
    db.commit()
    db.refresh(client)
    return client


@router.get("/", response_model=ClientSearchResponse,
            summary="Search for clients by name or reference")
def search_clients(
    q: Optional[str] = Query(None, description="Search by name or client ref"),
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    _user: Clinician = Depends(get_current_clinician),
):
    """
    The search bar on the frontend calls this endpoint.
    Returns clients whose name or ref contains the search string.
    """
    query = db.query(Client)
    if q:
        query = query.filter(
            Client.full_name.ilike(f"%{q}%") |
            Client.client_ref.ilike(f"%{q}%")
        )
    total = query.count()
    clients = query.order_by(Client.full_name).offset(skip).limit(limit).all()
    return ClientSearchResponse(total=total, clients=clients)


@router.get("/{client_id}", response_model=ClientResponse,
            summary="Get client profile and consultation history")
def get_client(
    client_id: int,
    db: Session = Depends(get_db),
    _user: Clinician = Depends(get_current_clinician),
):
    client = db.query(Client).filter(Client.id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found.")
    return client
