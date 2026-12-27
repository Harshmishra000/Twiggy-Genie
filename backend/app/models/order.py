from sqlalchemy import Column, Integer, String, JSON, DateTime
from sqlalchemy.sql import func
from backend.app.database import Base


class Order(Base):

    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, index=True)

    order_id = Column(String, unique=True, index=True)

    user_id = Column(String, index=True)

    items = Column(JSON, nullable=False)

    total_price = Column(Integer, nullable=False)

    status = Column(String, default="PLACED")

    created_at = Column(DateTime(timezone=True), server_default=func.now())