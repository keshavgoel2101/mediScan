"""Look and feel: a restrained clinical palette with monochrome line-art.

All artwork is inline SVG drawn here, so the app loads no external images or fonts.
"""

from urllib.parse import quote

NAVY, NAVY_2, ACCENT, INK, MUTED, LINE, BG = (
    "#0b2545", "#13315c", "#1d6fa5", "#0f172a", "#5b6b7f", "#dbe3ec", "#f6f8fb",
)  # fmt: skip


def _uri(svg: str) -> str:
    return 'url("data:image/svg+xml;utf8,' + quote(svg.strip()) + '")'


def hero_art() -> str:
    """Thin-line hospital facade, medical cross and an ECG trace, in white at low opacity."""
    wins = "".join(
        f'<rect x="{x}" y="{y}" width="14" height="18" rx="2"/>'
        for x in (470, 502, 534, 598, 630, 662)
        for y in (150, 186, 222)
    )
    return f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 300" preserveAspectRatio="xMaxYMax slice">
  <g fill="none" stroke="#fff" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round">
    <g opacity=".34">
      <rect x="440" y="120" width="280" height="170"/>
      <rect x="396" y="186" width="44" height="104"/>
      <rect x="720" y="170" width="84" height="120"/>
      <path d="M440 120 L580 84 L720 120"/>
      <rect x="560" y="236" width="40" height="54"/><path d="M580 236 V290"/>
      <path d="M570 38 h20 v20 h20 v20 h-20 v20 h-20 v-20 h-20 v-20 h20 Z"/>
      <path d="M360 290 H860"/>
    </g>
    <g opacity=".22">{wins}</g>
    <path opacity=".42" d="M0 252 H300 l14 -26 l16 54 l16 -80 l14 70 l10 -18 H560"/>
  </g>
</svg>"""


def page_grid() -> str:
    """A barely visible plus-mark grid, the only decoration on the page background."""
    return """
<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
  <path d="M32 28v8M28 32h8" stroke="#0b2545" stroke-width="1" opacity=".07"/>
</svg>"""


def css() -> str:
    return f"""
<style>
html, body, .stApp {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto,
  "Helvetica Neue", Arial, sans-serif; }}
.stApp {{ background-color: {BG}; background-image: {_uri(page_grid())}; }}
.block-container {{ padding-top: 1.4rem; max-width: 1160px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

.topbar {{ display:flex; align-items:center; justify-content:space-between; margin-bottom:.9rem; }}
.brand {{ display:flex; align-items:center; gap:.6rem; font-weight:650; font-size:1.05rem;
  color:{NAVY}; letter-spacing:.01em; }}
.brand .mark {{ width:26px; height:26px; border-radius:6px; background:{NAVY}; display:inline-flex;
  align-items:center; justify-content:center; }}
.topbar .meta {{ color:{MUTED}; font-size:.8rem; }}

.hero {{ position:relative; overflow:hidden; border-radius:10px; margin-bottom:.9rem;
  background: linear-gradient(115deg, {NAVY} 0%, {NAVY_2} 60%, #1b4577 100%); }}
.hero .art {{ position:absolute; inset:0; background-image:{_uri(hero_art())};
  background-repeat:no-repeat; background-position:right bottom; background-size:auto 100%; }}
.hero .copy {{ position:relative; padding:2.1rem 2.4rem 2.2rem; max-width:55%; color:#fff; }}
.hero .eyebrow {{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#9fb6d3; }}
.hero h1 {{ font-size:2rem; font-weight:650; letter-spacing:-.015em; margin:.35rem 0 0; padding:0;
  color:#fff; line-height:1.2; }}
.hero p {{ margin:.7rem 0 0; font-size:.98rem; color:#c5d3e6; line-height:1.55; }}
@media (max-width: 800px) {{ .hero .copy {{ max-width:100%; }} .hero .art {{ opacity:.35; }} }}

.disclaimer {{ background:#fff; border:1px solid {LINE}; border-left:3px solid #b45309; border-radius:6px;
  padding:.65rem 1rem; color:#475569; font-size:.84rem; line-height:1.5; margin-bottom:1.3rem; }}
.disclaimer b {{ color:#92400e; }}

.section-title {{ font-size:.74rem; font-weight:650; letter-spacing:.12em; text-transform:uppercase;
  color:{MUTED}; margin:.1rem 0 .7rem; padding-bottom:.45rem; border-bottom:1px solid {LINE}; }}

div[data-testid="stVerticalBlockBorderWrapper"] {{ background:#fff; border-radius:10px !important;
  border-color:{LINE} !important; box-shadow:0 1px 2px rgba(15,23,42,.04); }}

.top-card {{ border:1px solid {LINE}; border-left:4px solid {ACCENT}; border-radius:8px; padding:.9rem 1.1rem;
  margin-bottom:.8rem; display:flex; justify-content:space-between; align-items:center; background:#fff; }}
.top-card .label {{ font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:{MUTED}; }}
.top-card .name {{ font-size:1.3rem; font-weight:650; color:{NAVY}; line-height:1.25; }}
.top-card .score {{ font-size:1.9rem; font-weight:650; color:{ACCENT}; font-variant-numeric: tabular-nums; }}
.row-name {{ font-size:.9rem; margin-bottom:-.3rem; color:{INK}; }}
.stProgress > div > div > div > div {{ background-color:{ACCENT}; }}
.fine {{ color:{MUTED}; font-size:.78rem; line-height:1.45; }}

.stButton > button {{ border-radius:6px; border:1px solid {LINE}; background:#fff; color:{NAVY};
  font-weight:500; }}
.stButton > button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
section[data-testid="stSidebar"] {{ background:#fff; border-right:1px solid {LINE}; }}
.footer {{ text-align:center; color:{MUTED}; font-size:.76rem; margin-top:2rem; padding:1rem 0 1.2rem;
  border-top:1px solid {LINE}; }}
</style>
"""


def hero_html() -> str:
    return (
        '<div class="topbar"><div class="brand"><span class="mark">'
        '<svg width="14" height="14" viewBox="0 0 14 14"><path fill="#fff" d="M5 0h4v5h5v4H9v5H5V9H0V5h5z"/>'
        "</svg></span>mediScan</div>"
        '<div class="meta">Educational decision-support demo</div></div>'
        '<div class="hero"><div class="art"></div><div class="copy">'
        '<div class="eyebrow">Symptom checker</div>'
        "<h1>Which conditions fit your symptoms?</h1>"
        "<p>Enter what you are experiencing to see a ranked list of consistent conditions, "
        "suggested follow-up questions and urgent-care warnings. It does not provide a diagnosis.</p>"
        "</div></div>"
    )


def section(_n: int, title: str) -> str:
    return f'<div class="section-title">{title}</div>'
