from pydantic import BaseModel, EmailStr
from typing import Optional, List
from datetime import date, datetime


class ClientCreate(BaseModel):
    full_name: str
    date_of_birth: Optional[date] = None
    gender: str
    phone: Optional[str] = None
    email: Optional[EmailStr] = None
    address: Optional[str] = None


class ClientResponse(BaseModel):
    id: int
    full_name: str
    date_of_birth: Optional[date]
    gender: str
    phone: Optional[str]
    email: Optional[str]
    address: Optional[str]
    client_ref: str
    clinician_id: int
    created_at: datetime

    model_config = {"from_attributes": True}


class ClientSearchResponse(BaseModel):
    total: int
    clients: List[ClientResponse]
