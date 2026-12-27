export function EarthOrbitVisual() {
  return (
    <svg
      width="320"
      height="250"
      viewBox="0 0 320 250"
      fill="none"
      aria-hidden="true"
      style={{ maxWidth: '100%', height: 'auto', opacity: 0.95 }}
    >
      <defs>
        <radialGradient id="orbitra-globe" cx="35%" cy="32%" r="72%">
          <stop offset="0%" stopColor="#1e4976" />
          <stop offset="52%" stopColor="#0e2644" />
          <stop offset="100%" stopColor="#06101f" />
        </radialGradient>
        <radialGradient id="orbitra-limb" cx="50%" cy="50%" r="50%">
          <stop offset="72%" stopColor="rgba(66,217,245,0)" />
          <stop offset="93%" stopColor="rgba(66,217,245,0.22)" />
          <stop offset="100%" stopColor="rgba(66,217,245,0.52)" />
        </radialGradient>
        <linearGradient id="orbitra-ring" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="rgba(66,217,245,0.05)" />
          <stop offset="50%" stopColor="rgba(66,217,245,0.75)" />
          <stop offset="100%" stopColor="rgba(138,156,255,0.2)" />
        </linearGradient>
      </defs>

      {/* Subtle stars */}
      <circle cx="34" cy="40" r="1.2" fill="#e8f0fa" opacity="0.5" />
      <circle cx="282" cy="52" r="1.1" fill="#42d9f5" opacity="0.6" />
      <circle cx="52" cy="198" r="1" fill="#8a9cff" opacity="0.45" />
      <circle cx="268" cy="196" r="1.3" fill="#e8f0fa" opacity="0.4" />
      <circle cx="210" cy="22" r="0.9" fill="#e8f0fa" opacity="0.45" />

      {/* Outer orbital path */}
      <ellipse
        cx="160"
        cy="128"
        rx="142"
        ry="52"
        transform="rotate(-14 160 128)"
        stroke="url(#orbitra-ring)"
        strokeWidth="1.25"
        strokeDasharray="4 5"
      />

      {/* Secondary orbital ring */}
      <ellipse
        cx="160"
        cy="128"
        rx="124"
        ry="38"
        transform="rotate(18 160 128)"
        stroke="rgba(138,156,255,0.3)"
        strokeWidth="1"
      />

      {/* Earth sphere */}
      <circle cx="160" cy="128" r="76" fill="url(#orbitra-globe)" stroke="rgba(66,217,245,0.25)" strokeWidth="1" />
      <circle cx="160" cy="128" r="76" fill="url(#orbitra-limb)" />

      {/* Stylized latitude / longitude arcs */}
      <ellipse cx="160" cy="128" rx="76" ry="24" stroke="rgba(154,173,194,0.16)" strokeWidth="1" />
      <ellipse cx="160" cy="128" rx="44" ry="76" stroke="rgba(154,173,194,0.14)" strokeWidth="1" />
      <ellipse cx="160" cy="128" rx="18" ry="76" stroke="rgba(154,173,194,0.1)" strokeWidth="1" />

      {/* Swath grid patch indicator */}
      <path
        d="M126 98 L152 94 L158 118 L132 122 Z"
        fill="rgba(66,217,245,0.18)"
        stroke="#42d9f5"
        strokeWidth="1.1"
      />
      <path
        d="M168 124 L190 120 L194 140 L172 144 Z"
        fill="rgba(165,230,208,0.18)"
        stroke="#a5e6d0"
        strokeWidth="1"
      />

      {/* Minimal satellite node on orbit */}
      <g transform="translate(274 88) rotate(-14)">
        <rect x="-11" y="-2.5" width="7" height="5" rx="1" fill="#8a9cff" opacity="0.85" />
        <rect x="4" y="-2.5" width="7" height="5" rx="1" fill="#8a9cff" opacity="0.85" />
        <rect x="-3.5" y="-3.5" width="7" height="7" rx="1.5" fill="#e8f0fa" />
        <circle cx="0" cy="0" r="10" stroke="rgba(66,217,245,0.35)" strokeWidth="1" />
      </g>
    </svg>
  )
}
