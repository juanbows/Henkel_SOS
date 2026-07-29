from __future__ import annotations

from facings.db.supabase_client import get_supabase_client, get_supabase_settings


def main() -> None:
    settings = get_supabase_settings(use_service_role=True)
    client = get_supabase_client(use_service_role=True)
    response = client.table("exhibition_types").select("code,name").limit(5).execute()

    print(f"Project ref: {settings.project_ref or 'not set'}")
    print(f"URL: {settings.url}")
    print(f"exhibition_types rows returned: {len(response.data)}")
    for row in response.data:
        print(f"- {row['code']}: {row['name']}")


if __name__ == "__main__":
    main()
