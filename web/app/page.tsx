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

export default function Home() {
  const [stage, setStage] = useState<Stage>("splash");
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [captureData, setCaptureData] = useState<CaptureResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  function reset() {
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    setPhotoUrl(null);
    setCaptureData(null);
    setError(null);
    setStage("capture");
  }

  async function handleSubmit(file: File, storeName: string) {
    setError(null);
    setPhotoUrl(URL.createObjectURL(file));
    setStage("processing");
    try {
      const response = await createCapture({ photo: file, photoFilename: file.name, storeName });
      if (response.preview_image_base64) {
        // Browser can't render the original format (HEIC/HEIF) -- swap in the
        // server's JPEG re-encode instead of the raw file's (broken) object URL.
        URL.revokeObjectURL(photoUrl!);
        setPhotoUrl(`data:image/jpeg;base64,${response.preview_image_base64}`);
      }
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
        <ResultScreen photoUrl={photoUrl} data={captureData} onReset={reset} />
      )}
      {stage === "history" && <HistoryScreen onNewCapture={reset} />}
    </main>
  );
}
