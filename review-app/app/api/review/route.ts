import { NextResponse } from "next/server";
import { getSupabaseServiceClient } from "@/lib/supabase";

const VALID_DECISIONS = ["confirmed", "wrong_match", "not_product"];

export async function GET() {
  try {
    const client = getSupabaseServiceClient();
    const { data, error } = await client.from("crop_reviews").select("crop_id");
    if (error) throw error;
    return NextResponse.json({ decided: data.map((row) => row.crop_id) });
  } catch (err) {
    return NextResponse.json({ error: err instanceof Error ? err.message : "unknown error" }, { status: 500 });
  }
}

export async function POST(request: Request) {
  let body: { crop_id?: string; sku?: string; score?: number; decision?: string };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const { crop_id, sku, score, decision } = body;
  if (!crop_id || typeof crop_id !== "string") {
    return NextResponse.json({ error: "crop_id is required." }, { status: 400 });
  }
  if (!decision || !VALID_DECISIONS.includes(decision)) {
    return NextResponse.json({ error: `decision must be one of ${VALID_DECISIONS.join(", ")}.` }, { status: 400 });
  }

  try {
    const client = getSupabaseServiceClient();
    const { error } = await client
      .from("crop_reviews")
      .upsert(
        {
          crop_id,
          suggested_sku_id: sku ?? null,
          suggested_score: score ?? null,
          decision,
          updated_at: new Date().toISOString(),
        },
        { onConflict: "crop_id" },
      );
    if (error) throw error;
    return NextResponse.json({ ok: true });
  } catch (err) {
    return NextResponse.json({ error: err instanceof Error ? err.message : "unknown error" }, { status: 500 });
  }
}
