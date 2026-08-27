"use client";

import { History } from "lucide-react";

export function AppBar({ onHistoryClick }: { onHistoryClick: () => void }) {
  return (
    <div className="appbar">
      <div className="brand">
        <span className="brand-mark" />
        <span className="brand-word">Henkel</span>
        <span className="badge">SOS v1</span>
      </div>
      <div className="appbar-right">
        <button type="button" className="link-btn" onClick={onHistoryClick}>
          <History size={13} strokeWidth={2.5} />
          Historial
        </button>
      </div>
    </div>
  );
}
