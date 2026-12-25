export function BrandMark({
  className = "h-7 w-7",
  size,
}: {
  className?: string;
  size?: number;
}) {
  return (
    <svg
      viewBox="0 0 100 100"
      width={size}
      height={size}
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={size ? undefined : className}
      aria-hidden="true"
    >
      {/* Main architectural Zero ring with precision 45-degree chamfered dock */}
      <path
        d="M 74 24.52 A 35 35 0 1 0 74 75.48 L 74 70.7 L 64.8 61.5 L 61.83 61.5 A 16.5 16.5 0 1 1 61.83 38.5 L 64.8 38.5 L 74 29.3 Z"
        fill="currentColor"
      />
      {/* Interlocking detachable modular memory wedge */}
      <path
        d="M 74.2 33.8 L 81.02 33.8 A 35 35 0 0 1 81.02 66.2 L 74.2 66.2 L 64.9 56.9 A 16.5 16.5 0 0 0 64.9 43.1 Z"
        fill="currentColor"
      />
    </svg>
  );
}
