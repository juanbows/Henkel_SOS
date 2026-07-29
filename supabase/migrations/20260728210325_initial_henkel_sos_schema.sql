create extension if not exists "pgcrypto";

create table public.stores (
  id uuid primary key default gen_random_uuid(),
  store_code text unique not null,
  store_name text not null,
  retailer text,
  city text,
  address text,
  latitude double precision,
  longitude double precision,
  status text not null default 'active',
  created_at timestamptz not null default now()
);

create table public.exhibition_types (
  code text primary key,
  name text not null,
  description text
);

insert into public.exhibition_types (code, name, description) values
  ('gondola_regular', 'Gondola regular', 'Gondola lineal principal'),
  ('endcap', 'Punta de gondola', 'Exhibicion al final del pasillo'),
  ('island', 'Isla', 'Exhibicion central o isla'),
  ('checkout', 'Zona de caja', 'Exhibicion cerca de caja'),
  ('counter_display', 'Exhibidor de mostrador', 'Exhibidor pequeno sobre mostrador'),
  ('floor_display', 'Exhibicion de piso', 'Exhibicion independiente de piso'),
  ('promo_block', 'Bloque promocional', 'Bloque temporal de promocion'),
  ('warehouse_shelf', 'Estanteria tipo bodega', 'Estanteria de formato bodega'),
  ('other', 'Otro', 'Otro tipo de exhibicion')
on conflict (code) do nothing;

create table public.skus (
  id uuid primary key default gen_random_uuid(),
  sku_code text unique not null,
  brand text not null,
  line text,
  product_name text not null,
  presentation text,
  barcode text,
  status text not null default 'active',
  notes text,
  created_at timestamptz not null default now()
);

create table public.capture_sessions (
  id uuid primary key default gen_random_uuid(),
  session_code text unique not null,
  store_id uuid not null references public.stores(id),
  exhibition_type_code text not null references public.exhibition_types(code),
  category text not null,
  captured_by text,
  device text,
  capture_started_at timestamptz,
  capture_finished_at timestamptz,
  notes text,
  created_at timestamptz not null default now()
);

create table public.photos (
  id uuid primary key default gen_random_uuid(),
  photo_code text unique not null,
  session_id uuid not null references public.capture_sessions(id) on delete cascade,
  storage_bucket text,
  storage_path text,
  original_file_name text,
  width integer,
  height integer,
  sha256 text unique,
  captured_at timestamptz,
  photo_order integer,
  quality_status text not null default 'pending',
  notes text,
  created_at timestamptz not null default now()
);

create table public.photo_usage (
  id uuid primary key default gen_random_uuid(),
  photo_id uuid not null references public.photos(id) on delete cascade,
  usage_type text not null,
  split_name text,
  assigned_at timestamptz not null default now(),
  notes text,
  unique(photo_id, usage_type, split_name)
);

create table public.annotation_jobs (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  source text,
  status text not null default 'pending',
  created_at timestamptz not null default now()
);

create table public.annotations (
  id uuid primary key default gen_random_uuid(),
  photo_id uuid not null references public.photos(id) on delete cascade,
  annotation_job_id uuid references public.annotation_jobs(id),
  class_name text not null,
  sku_id uuid references public.skus(id),
  x1 double precision not null,
  y1 double precision not null,
  x2 double precision not null,
  y2 double precision not null,
  occluded boolean not null default false,
  truncated boolean not null default false,
  quality_status text not null default 'accepted',
  created_at timestamptz not null default now()
);

create table public.model_versions (
  id uuid primary key default gen_random_uuid(),
  model_name text not null,
  model_type text not null,
  version text not null,
  git_commit text,
  artifact_uri text,
  metrics jsonb,
  created_at timestamptz not null default now(),
  unique(model_name, version)
);

create table public.inference_runs (
  id uuid primary key default gen_random_uuid(),
  run_code text unique not null,
  session_id uuid references public.capture_sessions(id) on delete set null,
  detector_model_id uuid references public.model_versions(id),
  recognizer_model_id uuid references public.model_versions(id),
  status text not null default 'running',
  started_at timestamptz not null default now(),
  finished_at timestamptz,
  params jsonb,
  notes text
);

create table public.detections (
  id uuid primary key default gen_random_uuid(),
  inference_run_id uuid not null references public.inference_runs(id) on delete cascade,
  photo_id uuid not null references public.photos(id) on delete cascade,
  class_name text not null,
  confidence double precision not null,
  x1 double precision not null,
  y1 double precision not null,
  x2 double precision not null,
  y2 double precision not null,
  row_id integer,
  created_at timestamptz not null default now()
);

create table public.sku_predictions (
  id uuid primary key default gen_random_uuid(),
  detection_id uuid not null references public.detections(id) on delete cascade,
  sku_top1 uuid references public.skus(id),
  score_top1 double precision,
  sku_top2 uuid references public.skus(id),
  score_top2 double precision,
  sku_top3 uuid references public.skus(id),
  score_top3 double precision,
  status text not null default 'predicted',
  created_at timestamptz not null default now()
);

create table public.facing_counts (
  id uuid primary key default gen_random_uuid(),
  inference_run_id uuid not null references public.inference_runs(id) on delete cascade,
  photo_id uuid references public.photos(id) on delete cascade,
  store_id uuid not null references public.stores(id),
  exhibition_type_code text not null references public.exhibition_types(code),
  row_id integer,
  sku_id uuid references public.skus(id),
  brand text,
  count integer not null,
  uncertain_count integer not null default 0,
  created_at timestamptz not null default now()
);

create table public.share_of_shelf (
  id uuid primary key default gen_random_uuid(),
  inference_run_id uuid not null references public.inference_runs(id) on delete cascade,
  store_id uuid not null references public.stores(id),
  exhibition_type_code text not null references public.exhibition_types(code),
  photo_id uuid references public.photos(id) on delete cascade,
  aggregation_level text not null,
  entity_code text not null,
  total_facings integer not null,
  share_by_count double precision not null,
  total_area double precision,
  share_by_area double precision,
  created_at timestamptz not null default now()
);

create index stores_store_code_idx on public.stores(store_code);
create index capture_sessions_store_id_idx on public.capture_sessions(store_id);
create index capture_sessions_exhibition_type_idx on public.capture_sessions(exhibition_type_code);
create index photos_session_id_idx on public.photos(session_id);
create index annotations_photo_id_idx on public.annotations(photo_id);
create index detections_run_photo_idx on public.detections(inference_run_id, photo_id);
create index sku_predictions_detection_id_idx on public.sku_predictions(detection_id);
create index facing_counts_store_exhibition_idx on public.facing_counts(store_id, exhibition_type_code);
create index share_of_shelf_store_exhibition_idx on public.share_of_shelf(store_id, exhibition_type_code);

alter table public.stores enable row level security;
alter table public.exhibition_types enable row level security;
alter table public.skus enable row level security;
alter table public.capture_sessions enable row level security;
alter table public.photos enable row level security;
alter table public.photo_usage enable row level security;
alter table public.annotation_jobs enable row level security;
alter table public.annotations enable row level security;
alter table public.model_versions enable row level security;
alter table public.inference_runs enable row level security;
alter table public.detections enable row level security;
alter table public.sku_predictions enable row level security;
alter table public.facing_counts enable row level security;
alter table public.share_of_shelf enable row level security;

create policy "service role full access stores" on public.stores
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access exhibition_types" on public.exhibition_types
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access skus" on public.skus
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access capture_sessions" on public.capture_sessions
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access photos" on public.photos
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access photo_usage" on public.photo_usage
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access annotation_jobs" on public.annotation_jobs
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access annotations" on public.annotations
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access model_versions" on public.model_versions
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access inference_runs" on public.inference_runs
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access detections" on public.detections
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access sku_predictions" on public.sku_predictions
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access facing_counts" on public.facing_counts
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');

create policy "service role full access share_of_shelf" on public.share_of_shelf
  for all using (auth.role() = 'service_role') with check (auth.role() = 'service_role');
