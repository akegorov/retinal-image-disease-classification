"""Password hashing, JWT access tokens and the current user dependency."""

from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import SessionDep
from app.models import User

ALGORITHM = "HS256"

password_hash = PasswordHash.recommended()
DUMMY_HASH = password_hash.hash("dummy password")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")


def unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )


async def hash_password(password: str) -> str:
    return await run_in_threadpool(password_hash.hash, password)


async def authenticate(db: AsyncSession, username: str, password: str) -> User | None:
    """The user with this username and password, None if either is wrong."""
    user = await db.scalar(select(User).where(User.username == username))
    hashed = user.hashed_password if user else DUMMY_HASH
    valid = await run_in_threadpool(password_hash.verify, password, hashed)
    return user if valid else None


def create_access_token(user_id: int) -> str:
    expires = datetime.now(UTC) + timedelta(minutes=settings.access_token_minutes)
    return jwt.encode(
        {"sub": str(user_id), "exp": expires},
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)], db: SessionDep
) -> User:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        subject = payload["sub"]
        if (
            not isinstance(subject, str)
            or not subject.isascii()
            or not subject.isdigit()
            or len(subject) > 10
            or not 1 <= int(subject) <= 2**31 - 1
        ):
            raise unauthorized("invalid token subject")
    except jwt.InvalidTokenError as error:
        raise unauthorized("invalid or expired token") from error
    user = await db.get(User, int(subject))
    if user is None:
        raise unauthorized("user not found")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
