"""
SEED SCRIPT
-----------
Run this ONCE after starting the database to create the first admin account.
Without this you can't log in to create other clinicians.

Usage:
    python seed.py

You can change the email/password below before running.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.database import SessionLocal, engine, Base
import app.models.clinician
import app.models.client
import app.models.patient
from app.models.clinician import Clinician, RoleEnum
from app.services.auth_service import hash_password

# ── Create tables ─────────────────────────────────────────────────────────────
Base.metadata.create_all(bind=engine)

# ── Seed data ─────────────────────────────────────────────────────────────────
ADMIN_EMAIL    = "admin@clinic.com"
ADMIN_PASSWORD = "Admin1234"
ADMIN_NAME     = "System Administrator"

db = SessionLocal()

existing = db.query(Clinician).filter(Clinician.email == ADMIN_EMAIL).first()
if existing:
    print(f"✅ Admin already exists: {ADMIN_EMAIL}")
else:
    admin = Clinician(
        full_name=ADMIN_NAME,
        email=ADMIN_EMAIL,
        hashed_password=hash_password(ADMIN_PASSWORD),
        role=RoleEnum.admin,
        is_active=True,
    )
    db.add(admin)
    db.commit()
    print(f"✅ Admin account created!")
    print(f"   Email:    {ADMIN_EMAIL}")
    print(f"   Password: {ADMIN_PASSWORD}")
    print(f"\n⚠️  Change this password after first login!")

db.close()
