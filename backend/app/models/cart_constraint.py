
from sqlalchemy import Column, Integer, String, DateTime
from sqlalchemy.sql import func
from backend.app.database import Base


class CartConstraint(Base):
    __tablename__ = "cart_constraints"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, nullable=False, unique=True, index=True)
    request_max_total = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now()
    )
