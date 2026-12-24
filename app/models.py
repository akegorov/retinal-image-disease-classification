"""SQLAlchemy ORM models."""

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    hashed_password: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Prediction(Base):
    """One call of POST /forward: a patient (both eyes) or a single eye."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    model_name: Mapped[str] = mapped_column(String(64))
    left_image: Mapped[str | None] = mapped_column(String(255))
    right_image: Mapped[str | None] = mapped_column(String(255))
    latency_ms: Mapped[float]

    scores: Mapped[list["PredictionScore"]] = relationship(
        back_populates="prediction", cascade="all, delete-orphan", lazy="selectin"
    )


class PredictionScore(Base):
    """Probability of one class (N, D, ..., O) in a prediction."""

    __tablename__ = "prediction_scores"
    __table_args__ = (UniqueConstraint("prediction_id", "label"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), index=True
    )
    label: Mapped[str] = mapped_column(String(1))
    probability: Mapped[float]
    positive: Mapped[bool] = mapped_column(
        comment="probability >= the class threshold chosen on val"
    )

    prediction: Mapped[Prediction] = relationship(back_populates="scores")
