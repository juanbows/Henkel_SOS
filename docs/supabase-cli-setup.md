# Supabase CLI setup

Project ref:

```text
wpcahcgqecyftesomqwt
```

Project URL:

```text
https://wpcahcgqecyftesomqwt.supabase.co
```

## Installation used

The CLI is installed as a project dev dependency:

```bash
npm install supabase --save-dev
```

Run it with:

```bash
npx supabase --version
```

## Login

This environment cannot use the interactive browser prompt, so login must use a token:

```bash
npx supabase login --token "$SUPABASE_ACCESS_TOKEN"
```

Create the token in Supabase Dashboard:

```text
Account menu -> Access Tokens -> Generate new token
```

Do not commit the token.

## Link remote project

After login:

```bash
npx supabase link --project-ref wpcahcgqecyftesomqwt
```

If the CLI asks for the remote database password, use the database password configured for the Supabase project. Do not commit it.

## Apply migrations

After the project is linked:

```bash
npx supabase db push
```

## Local .env

Create `.env` from `.env.example` and fill:

```text
SUPABASE_ACCESS_TOKEN=
SUPABASE_ANON_KEY=
SUPABASE_SERVICE_ROLE_KEY=
```

Use `SUPABASE_SERVICE_ROLE_KEY` only in trusted backend scripts. Never expose it in a browser app.

## Connection check

After `db push` and `.env` setup:

```bash
PYTHONPATH=src python3 scripts/check_supabase.py
```
