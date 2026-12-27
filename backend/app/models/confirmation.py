
from sqlalchemy import Column, Integer, String, JSON, DateTime, Boolean
from sqlalchemy.sql import func
from backend.app.database import Base


class Confirmation(Base):
    __tablename__ = "confirmations"

    id = Column(Integer, primary_key=True, index=True)
    confirmation_id = Column(String, unique=True, index=True)
    user_id = Column(String, index=True)
    cart = Column(JSON, nullable=False)
    total_price = Column(Integer, nullable=False)
    approval_required = Column(Boolean, default=False, nullable=False)
    normal_approved = Column(Boolean, default=False, nullable=False)
    additional_approved = Column(Boolean, default=False, nullable=False)
    approval_stage = Column(String, default="pending", nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
