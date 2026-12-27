from sqlalchemy import Column, Integer, String, JSON

from backend.app.database import Base


class CartRestriction(Base):
    __tablename__ = "cart_restrictions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, nullable=False, unique=True, index=True)
    allergens = Column(JSON, nullable=False, default=list)
