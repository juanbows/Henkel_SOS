import type { ApiErrorBody, CaptureListResponse, CaptureResponse } from "./types";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {}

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
    response = await fetch(`${API_BASE_URL}/api/captures`, { method: "POST", body: form });
  } catch {
    throw new ApiError(
      `No se pudo conectar con la API en ${API_BASE_URL}. ¿Está corriendo "uvicorn facings.app.api:app"?`
    );
  }
  if (!response.ok) {
    throw new ApiError(await parseErrorDetail(response));
  }
  return (await response.json()) as CaptureResponse;
}

export async function listCaptures(limit = 20): Promise<CaptureListResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/api/captures?limit=${limit}`, { cache: "no-store" });
  } catch {
    throw new ApiError(
      `No se pudo conectar con la API en ${API_BASE_URL}. ¿Está corriendo "uvicorn facings.app.api:app"?`
    );
  }
  if (!response.ok) {
    throw new ApiError(await parseErrorDetail(response));
  }
  return (await response.json()) as CaptureListResponse;
}
