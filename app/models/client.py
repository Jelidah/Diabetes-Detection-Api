"""
CLIENT MODEL
------------
This defines the `clients` table — the patients registered in the mini EHR.
Each client is registered by a clinician and can have many predictions over time.

Think of this as the patient registration desk:
  Clinician searches → finds client → clicks "Attend" → enters vitals → prediction fires
"""

from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Date
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base


class Client(Base):
    __tablename__ = "clients"

    id              = Column(Integer, primary_key=True, index=True)

    # Registration info
    full_name       = Column(String, nullable=False, index=True)
    date_of_birth   = Column(Date, nullable=True)
    gender          = Column(String, nullable=False)
    phone           = Column(String, nullable=True)
    email           = Column(String, nullable=True)
    address         = Column(String, nullable=True)
    client_ref      = Column(String, unique=True, index=True)  # e.g. "CLT-00042"

    # Who registered this client
    clinician_id    = Column(Integer, ForeignKey("clinicians.id"), nullable=False)
    created_by      = relationship("Clinician", back_populates="clients")

    # One client can have many predictions (consultation history)
    predictions     = relationship("PatientPrediction", back_populates="client")

    created_at      = Column(DateTime(timezone=True), server_default=func.now())
    updated_at      = Column(DateTime(timezone=True), onupdate=func.now())
