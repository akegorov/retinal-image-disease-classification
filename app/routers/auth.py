"""Registration, login and the current user."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.exc import IntegrityError

from app.auth import (
    CurrentUser,
    authenticate,
    create_access_token,
    hash_password,
    unauthorized,
)
from app.db import SessionDep
from app.models import User
from app.schemas import Token, UserCreate, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    summary="Create a user",
    status_code=status.HTTP_201_CREATED,
    response_model=UserOut,
    responses={409: {"description": "The username is taken"}},
)
async def register(data: UserCreate, db: SessionDep) -> User:
    password = data.password.get_secret_value()
    user = User(username=data.username, hashed_password=await hash_password(password))
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as error:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "username already taken"
        ) from error
    return user


@router.post(
    "/token",
    summary="Get an access token",
    responses={401: {"description": "Wrong username or password"}},
)
async def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], db: SessionDep
) -> Token:
    user = await authenticate(db, form.username, form.password)
    if user is None:
        raise unauthorized("wrong username or password")
    return Token(access_token=create_access_token(user.id))


@router.get(
    "/me",
    summary="Current user",
    response_model=UserOut,
    responses={401: {"description": "No valid access token"}},
)
async def get_me(user: CurrentUser) -> User:
    return user
