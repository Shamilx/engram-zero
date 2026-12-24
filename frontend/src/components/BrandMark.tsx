import React from "react";

interface BrandMarkProps {
  size?: number;
  inverted?: boolean;
  className?: string;
}

/**
 * Engram Zero mark:
 * Frozen model chassis with a docked, hot-swappable memory cartridge and active emerald slice.
 */
export function BrandMark({ size = 28, inverted = false, className = "" }: BrandMarkProps) {
  const bg = inverted ? "#FFFFFF" : "#0B0C0F";
  const fg = inverted ? "#0B0C0F" : "#FFFFFF";
  const slot = inverted ? "rgba(11,12,15,0.16)" : "rgba(255,255,255,0.16)";

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="32" height="32" rx="8.5" fill={bg} />
      {/* Base model frame */}
      <rect x="6.5" y="7" width="19" height="18" rx="4" stroke={slot} strokeWidth="1.5" />
      {/* Top & bottom frozen strata */}
      <rect x="9.5" y="10" width="13" height="2.6" rx="1.3" fill={fg} />
      <rect x="9.5" y="19.4" width="13" height="2.6" rx="1.3" fill={fg} />
      {/* Swappable middle memory cartridge + active emerald pin */}
      <rect x="9.5" y="14.5" width="4.5" height="3" rx="1.5" fill="#10B981" />
      <rect x="15.5" y="14.5" width="9" height="3" rx="1.5" fill={fg} />
    </svg>
  );
}
