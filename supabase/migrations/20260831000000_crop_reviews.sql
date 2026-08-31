-- Human review decisions for bootstrap crop/brand classification, collected via
-- the standalone review-app (deployed separately, no login required -- see
-- review-app/README.md). Not tied to inference_runs/photos since these crops
-- come from the local training-data pool, not a live capture.
create table public.crop_reviews (
  id uuid primary key default gen_random_uuid(),
  crop_id text not null unique,
  suggested_sku_id text,
  suggested_score double precision,
  decision text not null check (decision in ('confirmed', 'wrong_match', 'not_product')),
  reviewer_note text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index crop_reviews_decision_idx on public.crop_reviews(decision);

alter table public.crop_reviews enable row level security;

-- Anonymous reviewers only ever go through the review-app's server-side API
-- route (service-role key, never exposed to the browser) -- no anon/public
-- policy is needed or granted here.
create policy "service role full access" on public.crop_reviews
  for all
  using (auth.role() = 'service_role')
  with check (auth.role() = 'service_role');
