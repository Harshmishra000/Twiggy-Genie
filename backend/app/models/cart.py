from sqlalchemy import Column, Integer, String, ForeignKey
from backend.app.database import Base


class Cart(Base):

    __tablename__ = "carts"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(String, index=True)

    dish_id = Column(String, nullable=False)

    quantity = Column(Integer, default=1)