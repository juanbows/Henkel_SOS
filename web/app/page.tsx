"use client";

import { useState } from "react";
import { AppBar } from "@/components/AppBar";
import { CaptureScreen } from "@/components/CaptureScreen";
import { HistoryScreen } from "@/components/HistoryScreen";
import { ProcessingScreen } from "@/components/ProcessingScreen";
import { ResultScreen } from "@/components/ResultScreen";
import { ApiError, createCapture } from "@/lib/api";
import type { CaptureResponse } from "@/lib/types";

type Stage = "capture" | "processing" | "result" | "history";

export default function Home() {
  const [stage, setStage] = useState<Stage>("capture");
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
      setCaptureData(response);
      setStage("result");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "No se pudo analizar la foto.");
      setStage("capture");
    }
  }

  return (
    <main className="page">
      <AppBar onHistoryClick={() => setStage("history")} />

      {stage === "capture" && <CaptureScreen onSubmit={handleSubmit} error={error} />}
      {stage === "processing" && <ProcessingScreen />}
      {stage === "result" && photoUrl && captureData && (
        <ResultScreen photoUrl={photoUrl} data={captureData} onReset={reset} />
      )}
      {stage === "history" && <HistoryScreen onNewCapture={reset} />}
    </main>
  );
}
