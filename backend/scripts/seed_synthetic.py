"""Load synthetic data. Run from backend/:  python -m scripts.seed_synthetic"""
from app.database.session import SessionLocal
from app.services.seed import seed

if __name__ == "__main__":
    with SessionLocal() as db:
        print("Seeded:", seed(db))
