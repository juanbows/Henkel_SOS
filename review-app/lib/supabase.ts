import { createClient } from "@supabase/supabase-js";

// Service-role client -- server-side only (API routes), never imported from
// a client component. The key never reaches the browser.
export function getSupabaseServiceClient() {
  const url = process.env.SUPABASE_URL;
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !key) {
    throw new Error("Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY env vars.");
  }
  return createClient(url, key);
}
