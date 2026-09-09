import { NextResponse } from "next/server";
import { getSupabaseServiceClient } from "@/lib/supabase";

const BRANDS = ["Henkel", "Afix", "Sika", "Otros", "no_se_lee"];

/**
 * GET  -> what has already been decided, so nobody re-labels the same crop.
 *
 * Two separate lists, because they mean different things. `mine` is everything
 * this reviewer has answered: they must never see it again. `others` is what
 * the rest of the team has answered: skipped too, EXCEPT for control crops,
 * which are deliberately handed to everyone so their answers can be compared.
 * The client decides; the server just reports.
 */
export async function GET(request: Request) {
  const reviewer = new URL(request.url).searchParams.get("reviewer");
  if (!reviewer) {
    return NextResponse.json({ error: "reviewer is required." }, { status: 400 });
  }

  try {
    const client = getSupabaseServiceClient();
    const { data, error } = await client
      .from("crop_reviews_v2")
      .select("crop_id, reviewer_id, is_control");
    if (error) throw error;

    const mine: string[] = [];
    const others: string[] = [];
    for (const row of data ?? []) {
      if (row.reviewer_id === reviewer) mine.push(row.crop_id);
      else if (!row.is_control) others.push(row.crop_id);
    }
    return NextResponse.json({ mine, others, total: data?.length ?? 0 });
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "unknown error" },
      { status: 500 },
    );
  }
}

export async function POST(request: Request) {
  let body: {
    crop_id?: string;
    reviewer_id?: string;
    is_product?: boolean;
    brand?: string | null;
    is_control?: boolean;
    decision_ms?: number;
  };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const { crop_id, reviewer_id, is_product, brand, is_control, decision_ms } = body;
  if (!crop_id || typeof crop_id !== "string") {
    return NextResponse.json({ error: "crop_id is required." }, { status: 400 });
  }
  if (!reviewer_id || typeof reviewer_id !== "string") {
    return NextResponse.json({ error: "reviewer_id is required." }, { status: 400 });
  }
  if (typeof is_product !== "boolean") {
    return NextResponse.json({ error: "is_product must be a boolean." }, { status: 400 });
  }
  // Mirrors the table's brand_iff_product constraint so a bad payload gets a
  // clear 400 here instead of a Postgres constraint error surfaced as a 500.
  if (is_product && (!brand || !BRANDS.includes(brand))) {
    return NextResponse.json({ error: `brand must be one of ${BRANDS.join(", ")}.` }, { status: 400 });
  }
  if (!is_product && brand) {
    return NextResponse.json({ error: "a non-product has no brand." }, { status: 400 });
  }

  try {
    const client = getSupabaseServiceClient();
    const { error } = await client.from("crop_reviews_v2").upsert(
      {
        crop_id,
        reviewer_id,
        is_product,
        brand: is_product ? brand : null,
        is_control: Boolean(is_control),
        decision_ms: typeof decision_ms === "number" ? Math.round(decision_ms) : null,
        updated_at: new Date().toISOString(),
      },
      { onConflict: "crop_id,reviewer_id" },
    );
    if (error) throw error;
    return NextResponse.json({ ok: true });
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "unknown error" },
      { status: 500 },
    );
  }
}
