"""
CLINICIAN MODEL
---------------
This defines the `clinicians` table in PostgreSQL.
SQLAlchemy reads this class and creates the actual table columns.

Roles:
  - "admin"     → can create/deactivate clinician accounts, see all data
  - "clinician" → can add clients and run predictions
"""

from sqlalchemy import Column, Integer, String, Boolean, DateTime, Enum as SAEnum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum
from app.database import Base


class RoleEnum(str, enum.Enum):
    admin = "admin"
    clinician = "clinician"


class Clinician(Base):
    __tablename__ = "clinicians"

    id            = Column(Integer, primary_key=True, index=True)
    full_name     = Column(String, nullable=False)
    email         = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)          # bcrypt hash, never plain text
    role          = Column(SAEnum(RoleEnum), default=RoleEnum.clinician, nullable=False)
    is_active     = Column(Boolean, default=True)             # admin can deactivate accounts
    created_at    = Column(DateTime(timezone=True), server_default=func.now())
    updated_at    = Column(DateTime(timezone=True), onupdate=func.now())

    # One clinician can have many clients
    clients       = relationship("Client", back_populates="created_by")
