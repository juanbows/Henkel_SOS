"use client";

import { useState } from "react";
import { AlertTriangle, Camera, Upload } from "lucide-react";

export function CaptureScreen({
  onSubmit,
  error,
}: {
  onSubmit: (file: File, storeName: string) => void;
  error: string | null;
}) {
  const [storeName, setStoreName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  function handleFile(selected: File | null) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setPreviewUrl(selected ? URL.createObjectURL(selected) : null);
  }

  const canSubmit = storeName.trim().length > 0 && file !== null;

  return (
    <>
      <h1 className="screen-title">Auditoría de góndola</h1>
      <p className="screen-sub">Captura de adhesivos y selladores para conteo automático.</p>

      <div className="capture-card">
        <div className="cam-icon">
          <Camera size={22} strokeWidth={2} />
        </div>
        <p className="ct">Conteo en un solo paso</p>
        <p className="cs">
          Fotografía la estantería de frente. El detector identifica cada frente visible.
        </p>
        <div className="count-bars" aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
          <span />
        </div>
      </div>

      {error && (
        <div className="error-box" style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
          <AlertTriangle size={16} style={{ flex: "none", marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}

      <label className="field-label" htmlFor="store-name">
        Establecimiento
      </label>
      <input
        id="store-name"
        className="text-input"
        type="text"
        placeholder="Ej. Homecenter Calle 80"
        value={storeName}
        onChange={(event) => setStoreName(event.target.value)}
      />

      {previewUrl && <img className="photo-preview" src={previewUrl} alt="Foto seleccionada" />}

      <label className="photo-picker" style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}>
        <Camera size={16} />
        {file ? "Cambiar foto" : "Tomar foto de la góndola"}
        <input
          type="file"
          accept="image/*"
          capture="environment"
          onChange={(event) => handleFile(event.target.files?.[0] ?? null)}
        />
      </label>
      <label
        className="photo-picker"
        style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 8, fontWeight: 600, fontSize: 13 }}
      >
        <Upload size={14} />
        o subir desde galería
        <input
          type="file"
          accept="image/*"
          onChange={(event) => handleFile(event.target.files?.[0] ?? null)}
        />
      </label>

      <button
        type="button"
        className="btn btn-primary"
        disabled={!canSubmit}
        onClick={() => file && onSubmit(file, storeName.trim())}
        style={{ marginTop: 8 }}
      >
        Analizar góndola
      </button>

      <p className="footer-caption">Uso interno exclusivo</p>
    </>
  );
}
