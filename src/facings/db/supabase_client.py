"""Supabase client helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from supabase import Client, create_client


@dataclass(frozen=True)
class SupabaseSettings:
    url: str
    key: str
    project_ref: str | None = None


def get_supabase_settings(use_service_role: bool = True) -> SupabaseSettings:
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key_name = "SUPABASE_SERVICE_ROLE_KEY" if use_service_role else "SUPABASE_ANON_KEY"
    key = os.getenv(key_name)

    if not url:
        raise RuntimeError("Missing SUPABASE_URL. Add it to .env or the environment.")
    if not key:
        raise RuntimeError(f"Missing {key_name}. Add it to .env or the environment.")

    return SupabaseSettings(
        url=url,
        key=key,
        project_ref=os.getenv("SUPABASE_PROJECT_REF"),
    )


def get_supabase_client(use_service_role: bool = True) -> Client:
    settings = get_supabase_settings(use_service_role=use_service_role)
    return create_client(settings.url, settings.key)
