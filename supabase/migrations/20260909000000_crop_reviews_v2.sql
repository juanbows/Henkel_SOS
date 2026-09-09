-- Second-generation crop review, for the Henkel/Afix/Sika/Otros scheme and a
-- team of ~5 anonymous reviewers.
--
-- What changed and why:
--
-- * The old table answered "is this FAISS SKU suggestion right?" (decisions
--   confirmed/wrong_match/not_product). Exact SKU is out of scope now -- the
--   report only needs the manufacturer -- so the question is split in two:
--   is_product, and if so which of four buckets.
--
-- * `brand` allows 'no_se_lee' as a first-class answer, separate from 'Otros'.
--   34% of the products reviewed so far had no legible brand at crop resolution.
--   Folding those into 'Otros' would teach the classifier that unreadable means
--   competitor, which is a different claim and a wrong one. Illegible is an
--   abstention: it trains nothing and must not be counted as a brand.
--
-- * The old unique(crop_id) allowed exactly one verdict per crop and recorded
--   nobody. With five people that makes disagreement invisible, so the key is
--   now (crop_id, reviewer_id) and every reviewer keeps their own row. A slice
--   of the queue is deliberately handed to everyone; comparing their rows on it
--   is the only way to catch a reviewer who is systematically off before their
--   work reaches training.
--
-- The old table is left in place, unused and empty (0 rows -- the SKU review
-- never actually ran), rather than dropped: nothing depends on it and dropping
-- it would be an irreversible change for no gain.

create table public.crop_reviews_v2 (
  id uuid primary key default gen_random_uuid(),
  crop_id text not null,
  reviewer_id text not null,
  is_product boolean not null,
  -- Null exactly when is_product is false: a non-product has no manufacturer.
  brand text check (brand in ('Henkel', 'Afix', 'Sika', 'Otros', 'no_se_lee')),
  -- True for the shared control slice every reviewer labels, so agreement can be
  -- measured without re-deriving which crops overlapped.
  is_control boolean not null default false,
  -- Milliseconds the reviewer spent on this crop. A run of sub-second decisions
  -- is the cheapest signal that someone is clicking through without looking.
  decision_ms integer,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  constraint brand_iff_product check (
    (is_product and brand is not null) or (not is_product and brand is null)
  ),
  constraint one_verdict_per_reviewer unique (crop_id, reviewer_id)
);

create index crop_reviews_v2_crop_idx on public.crop_reviews_v2(crop_id);
create index crop_reviews_v2_reviewer_idx on public.crop_reviews_v2(reviewer_id);
create index crop_reviews_v2_control_idx on public.crop_reviews_v2(is_control) where is_control;

alter table public.crop_reviews_v2 enable row level security;

-- Reviewers reach this only through the review-app's server-side route, which
-- holds the service-role key; the browser never gets a key, so no anon policy
-- is granted here.
create policy "service role full access" on public.crop_reviews_v2
  for all
  using (auth.role() = 'service_role')
  with check (auth.role() = 'service_role');
