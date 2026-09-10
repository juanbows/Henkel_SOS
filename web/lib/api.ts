import type { ApiErrorBody, CaptureListResponse, CaptureResponse } from "./types";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {}

// Analysis runs 5-7 s on a normal photo, but a very large one or a busy GPU can
// stretch that, so the ceiling is generous. What it must not be is absent: with
// no timeout an unreachable API leaves the request pending forever and the app
// sits on the processing screen with nothing to tell the user -- which is exactly
// what a service bound to WSL's loopback instead of 0.0.0.0 produces.
const ANALYSIS_TIMEOUT_MS = 120_000;
const LIST_TIMEOUT_MS = 20_000;

function connectionError(timedOut: boolean, ms: number): ApiError {
  return new ApiError(
    timedOut
      ? `El análisis superó ${Math.round(ms / 1000)} segundos sin respuesta. `
        + `Revisá que la API siga corriendo y volvé a intentar.`
      : `No se pudo conectar con la API en ${API_BASE_URL}. ¿Está corriendo `
        + `"uvicorn facings.app.api:app --host 0.0.0.0 --port 8000"?`,
  );
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as ApiErrorBody;
    return body.detail ?? response.statusText;
  } catch {
    return response.statusText;
  }
}

export async function createCapture(params: {
  photo: Blob;
  photoFilename: string;
  storeName: string;
}): Promise<CaptureResponse> {
  const form = new FormData();
  form.append("photo", params.photo, params.photoFilename);
  form.append("store_name", params.storeName);

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/captures`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(ANALYSIS_TIMEOUT_MS),
    });
  } catch (err) {
    throw connectionError((err as Error)?.name === "TimeoutError", ANALYSIS_TIMEOUT_MS);
  }
  if (!response.ok) {
    throw new ApiError(await parseErrorDetail(response));
  }
  return (await response.json()) as CaptureResponse;
}

export async function listCaptures(limit = 20): Promise<CaptureListResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/captures?limit=${limit}`, {
      cache: "no-store",
      signal: AbortSignal.timeout(LIST_TIMEOUT_MS),
    });
  } catch (err) {
    throw connectionError((err as Error)?.name === "TimeoutError", LIST_TIMEOUT_MS);
  }
  if (!response.ok) {
    throw new ApiError(await parseErrorDetail(response));
  }
  return (await response.json()) as CaptureListResponse;
}
