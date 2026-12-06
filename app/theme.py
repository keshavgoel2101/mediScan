"""Look and feel: palette, CSS and original SVG artwork (hospital, capsules, pills).

All artwork is drawn here as inline SVG, so the app loads no external images or fonts
(nothing is requested from third parties, and there are no image licences to track).
"""

from urllib.parse import quote

TEAL, TEAL_DARK, MINT, INK, MUTED = "#0f766e", "#0b4f4a", "#ccfbf1", "#0f172a", "#64748b"


def _uri(svg: str) -> str:
    return 'url("data:image/svg+xml;utf8,' + quote(svg.strip()) + '")'


def capsule(x, y, rot, c1, c2, w=64, h=26):
    return (
        f'<g transform="translate({x} {y}) rotate({rot})">'
        f'<rect x="{-w / 2}" y="{-h / 2}" width="{w}" height="{h}" rx="{h / 2}" fill="{c2}"/>'
        f'<path d="M0 {-h / 2} H{w / 2 - h / 2} A{h / 2} {h / 2} 0 0 1 {w / 2 - h / 2} {h / 2} H0 Z" '
        f'fill="{c1}"/><rect x="{-w / 2 + 6}" y="{-h / 2 + 4}" width="{w * 0.55}" height="4" rx="2" '
        f'fill="#fff" opacity=".35"/></g>'
    )


def pill(x, y, r, fill):
    return (
        f'<g transform="translate({x} {y})"><circle r="{r}" fill="{fill}"/>'
        f'<path d="M{-r} 0 H{r}" stroke="#fff" stroke-width="2" opacity=".6"/>'
        f'<circle cx="{-r * 0.35}" cy="{-r * 0.4}" r="{r * 0.18}" fill="#fff" opacity=".35"/></g>'
    )


def cross(x, y, s, fill, op=1):
    return (
        f'<path transform="translate({x} {y})" opacity="{op}" fill="{fill}" '
        f'd="M{-s / 3} {-s} h{2 * s / 3} v{2 * s / 3} h{2 * s / 3} v{2 * s / 3} h{-2 * s / 3} '
        f'v{2 * s / 3} h{-2 * s / 3} v{-2 * s / 3} h{-2 * s / 3} v{-2 * s / 3} h{2 * s / 3} Z"/>'
    )


def hospital_scene() -> str:
    """Hero artwork: hospital building with a cross, a second wing, trees, capsules."""
    windows = "".join(
        f'<rect x="{x}" y="{y}" width="16" height="20" rx="3" fill="#99f6e4" opacity=".85"/>'
        for x in (470, 505, 540, 600, 635, 670)
        for y in (150, 190, 230)
    )
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 360" preserveAspectRatio="xMaxYMax meet">
  <defs>
    <linearGradient id="b" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#d9f3ee"/>
    </linearGradient>
  </defs>
  <circle cx="780" cy="70" r="46" fill="#fef9c3" opacity=".9"/>
  <ellipse cx="640" cy="330" rx="330" ry="22" fill="#0b4f4a" opacity=".18"/>
  <rect x="440" y="130" width="280" height="200" rx="6" fill="url(#b)"/>
  <rect x="400" y="190" width="80" height="140" rx="5" fill="#e6f7f3"/>
  <rect x="690" y="170" width="110" height="160" rx="5" fill="#e6f7f3"/>
  <rect x="560" y="268" width="60" height="62" rx="4" fill="#0f766e"/>
  <rect x="566" y="274" width="22" height="56" fill="#99f6e4" opacity=".8"/>
  <rect x="592" y="274" width="22" height="56" fill="#99f6e4" opacity=".8"/>
  <rect x="440" y="120" width="280" height="14" fill="#0f766e"/>
  <circle cx="580" cy="95" r="34" fill="#fff"/>
  {cross(580, 95, 24, "#dc2626")}
  {windows}
  <g fill="#fff" opacity=".9">
    <rect x="412" y="210" width="12" height="16" rx="2"/><rect x="436" y="210" width="12" height="16" rx="2"/>
    <rect x="708" y="190" width="12" height="16" rx="2"/><rect x="734" y="190" width="12" height="16" rx="2"/>
    <rect x="760" y="190" width="12" height="16" rx="2"/>
  </g>
  <g><rect x="352" y="272" width="8" height="58" fill="#7c5a3b"/><circle cx="356" cy="262" r="30" fill="#34d399"/>
     <rect x="826" y="282" width="8" height="48" fill="#7c5a3b"/><circle cx="830" cy="272" r="24" fill="#6ee7b7"/></g>
  {capsule(400, 70, -25, "#f97316", "#fdba74")}
  {capsule(860, 230, 70, "#38bdf8", "#bae6fd", 58, 24)}
  {capsule(395, 120, 12, "#fb7185", "#fecdd3", 54, 22)}
  {pill(480, 60, 14, "#a78bfa")}
  {pill(850, 150, 11, "#fbbf24")}
  {cross(700, 60, 10, "#ffffff", 0.45)}
</svg>"""


def page_pattern() -> str:
    """Faint crosses, capsules and pills for the page background."""
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
  <g opacity=".07">
  {cross(40, 50, 9, TEAL)}
  {cross(190, 190, 9, TEAL)}
  {capsule(200, 70, -30, "#0f766e", "#5eead4", 46, 18)}
  {pill(80, 210, 11, "#0f766e")}
  </g>
</svg>"""


def corner_capsules() -> str:
    """Large soft capsules for the lower-left page corner."""
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" width="420" height="320" viewBox="0 0 420 320">
  <g opacity=".16">
  {capsule(110, 230, -35, "#0f766e", "#5eead4", 150, 56)}
  {capsule(260, 270, 20, "#0284c7", "#7dd3fc", 120, 46)}
  {pill(60, 120, 34, "#14b8a6")}
  {pill(330, 160, 24, "#38bdf8")}
  </g>
</svg>"""


def css() -> str:
    return f"""
<style>
.stApp {{
  background-color: #f4faf9;
  background-image: {_uri(corner_capsules())}, {_uri(page_pattern())};
  background-repeat: no-repeat, repeat;
  background-position: left bottom, 0 0;
  background-attachment: fixed, scroll;
}}
.block-container {{ padding-top: 1.2rem; max-width: 1180px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

.hero {{
  position: relative; overflow: hidden; border-radius: 20px; margin-bottom: 1rem;
  background: linear-gradient(120deg, {TEAL_DARK} 0%, {TEAL} 55%, #14b8a6 100%);
  box-shadow: 0 10px 30px rgba(15,118,110,.25);
}}
.hero .art {{ position:absolute; inset:0; background-image: {_uri(hospital_scene())};
  background-repeat:no-repeat; background-position: right bottom; background-size: auto 112%; }}
.hero .copy {{ position: relative; padding: 2.4rem 2.4rem 2.6rem; max-width: 52%; min-height: 190px; color: #fff; }}
.hero h1 {{ font-size: 2.5rem; font-weight: 750; letter-spacing: -.02em; margin: 0; color:#fff; padding:0; }}
.hero p {{ margin: .5rem 0 0; font-size: 1.05rem; color: #d1faf5; line-height: 1.45; }}
.hero .chips {{ margin-top: 1rem; display:flex; gap:.5rem; flex-wrap:wrap; }}
.hero .chips span {{ background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.3);
  padding:.25rem .7rem; border-radius:999px; font-size:.8rem; color:#fff; }}
@media (max-width: 800px) {{ .hero .copy {{ max-width: 100%; }} .hero .art {{ opacity:.25; }} }}

.disclaimer {{ background:#fffbeb; border:1px solid #fcd34d; border-left:5px solid #f59e0b;
  border-radius:12px; padding:.7rem 1rem; color:#78350f; font-size:.88rem; margin-bottom:1.2rem; }}

h2, h3 {{ color: {INK}; }}
.section-title {{ display:flex; align-items:center; gap:.55rem; font-size:1.15rem; font-weight:650;
  color:{INK}; margin: .2rem 0 .6rem; }}
.section-title .num {{ background:{TEAL}; color:#fff; width:1.6rem; height:1.6rem; border-radius:50%;
  display:inline-flex; align-items:center; justify-content:center; font-size:.85rem; }}

div[data-testid="stVerticalBlockBorderWrapper"] {{ background: rgba(255,255,255,.88);
  border-radius: 16px !important; }}
.top-card {{ border-radius:16px; padding:1.1rem 1.3rem; margin-bottom:.7rem; color:#fff;
  background: linear-gradient(135deg, {TEAL} 0%, #0d9488 100%); position:relative; overflow:hidden;
  box-shadow: 0 8px 20px rgba(15,118,110,.25); }}
.top-card .label {{ font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; opacity:.85; }}
.top-card .name {{ font-size:1.55rem; font-weight:700; line-height:1.2; }}
.top-card .score {{ font-size:2.4rem; font-weight:750; }}
.row-name {{ font-size:.93rem; margin-bottom:-.35rem; color:{INK}; }}
.stProgress > div > div > div > div {{ background-color: {TEAL}; }}
.footer {{ text-align:center; color:{MUTED}; font-size:.78rem; margin-top:2rem; padding-bottom:1rem; }}
section[data-testid="stSidebar"] {{ background: #ecfdf5; }}
.stButton > button {{ border-radius: 10px; border: 1px solid #99f6e4; }}
.stButton > button:hover {{ border-color: {TEAL}; color: {TEAL}; }}
</style>
"""


def hero_html() -> str:
    return (
        '<div class="hero"><div class="art"></div><div class="copy">'
        "<h1>mediScan</h1>"
        "<p>Describe how you feel and see which conditions are consistent with your symptoms, "
        "with follow-up questions and urgent-care warnings.</p>"
        '<div class="chips"><span>41 conditions</span><span>131 symptoms</span>'
        "<span>No data stored</span></div></div></div>"
    )


def section(n: int, title: str) -> str:
    return f'<div class="section-title"><span class="num">{n}</span>{title}</div>'
