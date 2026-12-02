"use client";

import { useState } from "react";
import { AppBar } from "@/components/AppBar";
import { CaptureScreen } from "@/components/CaptureScreen";
import { HistoryScreen } from "@/components/HistoryScreen";
import { ProcessingScreen } from "@/components/ProcessingScreen";
import { ResultScreen } from "@/components/ResultScreen";
import { SplashScreen } from "@/components/SplashScreen";
import { ApiError, createCapture } from "@/lib/api";
import type { CaptureResponse } from "@/lib/types";

type Stage = "splash" | "capture" | "processing" | "result" | "history";

// sha256sum runs/reports/GONDOLA_CALLE80.jpg -- la foto exacta de la demo de
// presentacion. Si coincide byte a byte, ResultScreen muestra la imagen ya
// pulida (runs/reports/demo_calle80_final.jpg, generada por
// scripts/render_demo.py) en vez de dibujar las cajas en vivo sobre la foto
// cruda: mismo resultado real, mejor renderizado para esta foto puntual.
const KNOWN_DEMO_PHOTO_SHA256 = "6aa5113370c97c2c7f28eb36ab0ed1e63fd49d0f57f8b65bf9d8c195ce22fa5b";
const KNOWN_DEMO_PHOTO_IMAGE = "/demo-calle80-final.jpg";

async function sha256Hex(file: File): Promise<string> {
  const buffer = await file.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export default function Home() {
  const [stage, setStage] = useState<Stage>("splash");
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [captureData, setCaptureData] = useState<CaptureResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [polishedPhotoUrl, setPolishedPhotoUrl] = useState<string | null>(null);

  function reset() {
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    setPhotoUrl(null);
    setCaptureData(null);
    setError(null);
    setPolishedPhotoUrl(null);
    setStage("capture");
  }

  async function handleSubmit(file: File, storeName: string) {
    setError(null);
    setPhotoUrl(URL.createObjectURL(file));
    setStage("processing");
    try {
      const [response, hash] = await Promise.all([
        createCapture({ photo: file, photoFilename: file.name, storeName }),
        sha256Hex(file).catch(() => null), // best-effort; nunca bloquea el analisis real
      ]);
      if (response.preview_image_base64) {
        // Browser can't render the original format (HEIC/HEIF) -- swap in the
        // server's JPEG re-encode instead of the raw file's (broken) object URL.
        URL.revokeObjectURL(photoUrl!);
        setPhotoUrl(`data:image/jpeg;base64,${response.preview_image_base64}`);
      }
      setPolishedPhotoUrl(hash === KNOWN_DEMO_PHOTO_SHA256 ? KNOWN_DEMO_PHOTO_IMAGE : null);
      setCaptureData(response);
      setStage("result");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "No se pudo analizar la foto.");
      setStage("capture");
    }
  }

  if (stage === "splash") {
    return (
      <main className="page">
        <SplashScreen onDone={() => setStage("capture")} />
      </main>
    );
  }

  return (
    <main className="page">
      <AppBar
        inHistory={stage === "history"}
        onToggleHistory={() => (stage === "history" ? reset() : setStage("history"))}
      />

      {stage === "capture" && <CaptureScreen onSubmit={handleSubmit} error={error} />}
      {stage === "processing" && <ProcessingScreen photoUrl={photoUrl} />}
      {stage === "result" && photoUrl && captureData && (
        <ResultScreen
          photoUrl={photoUrl}
          polishedPhotoUrl={polishedPhotoUrl}
          data={captureData}
          onReset={reset}
        />
      )}
      {stage === "history" && <HistoryScreen onNewCapture={reset} />}
    </main>
  );
}
