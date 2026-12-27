from sqlalchemy import Column, Integer, String, JSON
from backend.app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(String, unique=True, index=True)

    name = Column(String, nullable=True)

    email = Column(String, unique=True, index=True, nullable=True)

    password_hash = Column(String, nullable=True)

    token = Column(String, unique=True, index=True, nullable=True)

    address = Column(String, nullable=True)

    city = Column(String, nullable=False)

    diet = Column(String, nullable=False)

    allergens = Column(JSON, default=list)

    budget = Column(Integer, default=500)