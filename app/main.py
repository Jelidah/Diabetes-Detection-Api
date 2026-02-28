"""
MAIN APPLICATION
----------------
This is the entry point. It:
1. Creates all database tables on startup
2. Registers all routers (groups of endpoints)
3. Configures CORS (allows the React frontend to talk to this API)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import engine, Base

# Import models so SQLAlchemy knows about them before create_all
import app.models.clinician
import app.models.client
import app.models.patient

from app.routers import auth, clients, predict, compare_models, explain

# Create all tables if they don't exist yet
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Diabetes EHR API",
    description="""
    A mini Electronic Health Record system with AI-powered Type 2 Diabetes risk prediction.
    
    ## Authentication
    All endpoints (except /auth/login) require a Bearer JWT token.
    Log in at `/auth/login` to get your token, then click **Authorize** above.
    
    ## Roles
    - **Admin** → manages clinician accounts, sees everything
    - **Clinician** → registers clients, runs consultations
    """,
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Vite + CRA ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router,           prefix="/auth",           tags=["Authentication"])
app.include_router(clients.router,        prefix="/clients",        tags=["Clients"])
app.include_router(predict.router,        prefix="/predict",        tags=["Consultations"])
app.include_router(compare_models.router, prefix="/compare-models", tags=["Model Comparison"])
app.include_router(explain.router,        prefix="/explain",        tags=["Explainability"])


@app.get("/", tags=["Health"])
def root():
    return {"message": "Diabetes EHR API v2.0 — visit /docs for interactive API documentation"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}
