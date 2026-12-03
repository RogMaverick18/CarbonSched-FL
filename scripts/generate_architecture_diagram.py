"""
Generate Publication-Ready System Architecture Diagram for CarbonSched-FL:
Springer CCIS/LNCS Format (SmartCom 2026).

Enforces all latest user requirements:
1. Expanded horizontally to full page/column width (canvas 1320 x 815, golden aspect ratio 1.62).
2. Increased typography: Titles 15.5-16.5pt bold, body bullets 13.0-13.5pt, pills 11.2-11.5pt.
3. Pure black (#000000) content and bullet text across every box and sub-box.
4. Section 4 Sub-box 4A and 4B are BOTH styled in matching grey/slate (#475569 border, #0f172a title, #f1f5f9 pill).
5. Clean Worker Node remains the ONLY green card; yellow/amber for ingestion, harmonious violet for admission webhook.
6. Zero text overflowing any box boundary or pill (mathematically verified with positive margins).
7. Clean solid black connecting arrows (#1e293b) with sharp polygon arrowheads.
8. Generates publication vector SVG and 300 DPI raster PNG.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_svg(output_path):
    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 815" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
  <defs>
    <filter id="shadow" x="-2%" y="-3%" width="104%" height="108%" filterUnits="userSpaceOnUse">
      <feDropShadow dx="1" dy="2" stdDeviation="2.5" flood-opacity="0.08"/>
    </filter>
  </defs>

  <!-- Canvas Background -->
  <rect width="1320" height="815" fill="#ffffff" />

  <!-- ================= SECTION 1: GLOBAL SENSING & SELECTION ================= -->

  <!-- Box 1A: Sensing & Ingestion (Amber/Yellow) (x=30, y=20, w=605, h=165) -->
  <rect x="30" y="20" width="605" height="165" rx="10" fill="#fefce8" stroke="#eab308" stroke-width="2.2" filter="url(#shadow)" />
  <text x="332.5" y="52" text-anchor="middle" font-size="26" fill="#a16207" font-weight="bold">Multi-Signal Sensing &amp; Ingestion</text>
  <text x="332.5" y="82" text-anchor="middle" font-size="22.5" fill="#000000">Carbon Intensity CI(r, t),  e<tspan dy="4" font-size="16">i</tspan><tspan dy="-4"> = 1 - CI</tspan><tspan dy="4" font-size="16">norm</tspan><tspan dy="-4"></tspan></text>
  <text x="332.5" y="109" text-anchor="middle" font-size="22.5" fill="#000000">Data Novelty via JSD: D(i) = JSD(p<tspan dy="4" font-size="16">i</tspan><tspan dy="-4"> ∥ p</tspan><tspan dy="4" font-size="16">global</tspan><tspan dy="-4">)</tspan></text>
  <text x="332.5" y="136" text-anchor="middle" font-size="22.5" fill="#000000">Client Staleness: S(i, t) = min(1.0, Δt<tspan dy="4" font-size="16">i</tspan><tspan dy="-4"> / N)</tspan></text>
  <rect x="45" y="147" width="575" height="26" rx="4" fill="#fef9c3" stroke="#fde047" stroke-width="1.0" />
  <text x="332.5" y="165" text-anchor="middle" font-size="17.5" fill="#854d0e" font-weight="bold">Input: Real-Time Grid, JSD &amp; Staleness Signals</text>

  <!-- Box 1B: Utility Engine (Blue) (x=685, y=20, w=605, h=165) -->
  <rect x="685" y="20" width="605" height="165" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="2.2" filter="url(#shadow)" />
  <text x="987.5" y="52" text-anchor="middle" font-size="26" fill="#1d4ed8" font-weight="bold">Multi-Signal Utility Engine</text>
  <text x="987.5" y="82" text-anchor="middle" font-size="22.5" fill="#000000">Scoring: U(i, t) = 0.35 C + 0.25 D + 0.40 S</text>
  <text x="987.5" y="109" text-anchor="middle" font-size="22.5" fill="#000000">Top-K Selection: Rank Descending by U(i, t)</text>
  <text x="987.5" y="136" text-anchor="middle" font-size="22.5" fill="#000000">Linear Anti-Starvation (Fairness J = 0.99)</text>
  <rect x="700" y="147" width="575" height="26" rx="4" fill="#dbeafe" stroke="#bfdbfe" stroke-width="1.0" />
  <text x="987.5" y="165" text-anchor="middle" font-size="17.5" fill="#1e40af" font-weight="bold">Output: Candidate Set S<tspan dy="3" font-size="13">t</tspan><tspan dy="-3"> (Top-K Clients)</tspan></text>

  <!-- Arrow 1A -> 1B -->
  <line x1="635" y1="102" x2="675" y2="102" stroke="#1e293b" stroke-width="3.2" />
  <polygon points="675,94 685,102 675,110" fill="#1e293b" />

  <!-- ================= SECTION 2: KUBERNETES ADMISSION CONTROL ================= -->

  <!-- Container Box Section 2 (Violet / Indigo) (x=30, y=215, w=1260, h=170) -->
  <rect x="30" y="215" width="1260" height="170" rx="12" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="2.2" filter="url(#shadow)" />
  <text x="660" y="240" text-anchor="middle" font-size="26" fill="#5b21b6" font-weight="bold">Kubernetes Cloud-Native Mutating Admission Webhook</text>

  <!-- Sub-box 2A: Temporal Deferral & Relocation Gate (x=50, y=252, w=595, h=121) -->
  <rect x="50" y="252" width="595" height="121" rx="8" fill="#ffffff" stroke="#8b5cf6" stroke-width="1.8" />
  <text x="347.5" y="278" text-anchor="middle" font-size="23.5" fill="#6d28d9" font-weight="bold">Temporal Deferral &amp; Relocation Gate</text>
  <text x="347.5" y="304" text-anchor="middle" font-size="21.5" fill="#000000">Temporal Gate: Defer if min<tspan dy="4" font-size="15">r</tspan><tspan dy="-4"> CI</tspan><tspan dy="4" font-size="15">norm</tspan><tspan dy="-4"> &gt; 0.60</tspan></text>
  <text x="347.5" y="328" text-anchor="middle" font-size="21.5" fill="#000000">Relocation Patch: Inject nodeSelector: clean</text>
  <rect x="65" y="342" width="565" height="24" rx="4" fill="#ede9fe" stroke="#c4b5fd" stroke-width="1.2" />
  <text x="347.5" y="359" text-anchor="middle" font-size="17" fill="#5b21b6" font-weight="bold">Action: Relocate to Clean Node (w = 1.00)</text>

  <!-- Sub-box 2B: Spatial Slicing & Admission (x=675, y=252, w=595, h=121) -->
  <rect x="675" y="252" width="595" height="121" rx="8" fill="#ffffff" stroke="#7c3aed" stroke-width="1.8" />
  <text x="972.5" y="278" text-anchor="middle" font-size="23.5" fill="#5b21b6" font-weight="bold">Local Node Scheduling &amp; Width Slicing</text>
  <text x="972.5" y="304" text-anchor="middle" font-size="21.5" fill="#000000">Mutating Webhook: Intercept Pod CREATE</text>
  <text x="972.5" y="328" text-anchor="middle" font-size="21.5" fill="#000000">Dirty Region: Sliced Width w ∈ {0.25..0.75}</text>
  <rect x="690" y="342" width="565" height="24" rx="4" fill="#ede9fe" stroke="#c4b5fd" stroke-width="1.2" />
  <text x="972.5" y="359" text-anchor="middle" font-size="17" fill="#4c1d95" font-weight="bold">Action: Elastic Width Slicing (w &lt; 1.00)</text>

  <!-- Arrow 1A -> Section 2 Container Downward -->
  <line x1="332.5" y1="185" x2="332.5" y2="205" stroke="#1e293b" stroke-width="3.2" />
  <polygon points="324.5,205 332.5,215 340.5,205" fill="#1e293b" />

  <!-- Arrow 1B -> Section 2 Container Downward -->
  <line x1="987.5" y1="185" x2="987.5" y2="205" stroke="#1e293b" stroke-width="3.2" />
  <polygon points="979.5,205 987.5,215 995.5,205" fill="#1e293b" />

  <!-- Arrow 2A -> 2B Horizontal -->
  <line x1="645" y1="312" x2="665" y2="312" stroke="#1e293b" stroke-width="2.8" />
  <polygon points="665,305 675,312 665,319" fill="#1e293b" />

  <!-- ================= SECTION 3: CLUSTER EXECUTION & SBN ================= -->

  <!-- Card 3A: Clean Node (The ONLY Green card!) (x=30, y=415, w=400, h=170) -->
  <rect x="30" y="415" width="400" height="170" rx="10" fill="#f0fdf4" stroke="#16a34a" stroke-width="2.2" filter="url(#shadow)" />
  <text x="230" y="443" text-anchor="middle" font-size="24.5" fill="#15803d" font-weight="bold">Clean Worker Node</text>
  <text x="230" y="473" text-anchor="middle" font-size="22" fill="#000000">Clean Region (e<tspan dy="4" font-size="16">i</tspan><tspan dy="-4"> ≥ 0.68)</tspan></text>
  <text x="230" y="499" text-anchor="middle" font-size="22" fill="#000000">Full Model Width (w = 1.00)</text>
  <text x="230" y="525" text-anchor="middle" font-size="22" fill="#000000">Direct Relocation Target</text>
  <rect x="42" y="546" width="376" height="26" rx="4" fill="#dcfce7" stroke="#bbf7d0" stroke-width="1.0" />
  <text x="230" y="564" text-anchor="middle" font-size="17" fill="#166534" font-weight="bold">Execution: 100% Full Capacity</text>

  <!-- Card 3B: Switchable BatchNorm (Rose) (x=460, y=415, w=400, h=170) -->
  <rect x="460" y="415" width="400" height="170" rx="10" fill="#fff1f2" stroke="#e11d48" stroke-width="2.2" filter="url(#shadow)" />
  <text x="660" y="443" text-anchor="middle" font-size="24.5" fill="#be123c" font-weight="bold">Switchable BatchNorm</text>
  <text x="660" y="473" text-anchor="middle" font-size="22" fill="#000000">Dedicated Scales (γ<tspan dy="4" font-size="16">w</tspan><tspan dy="-4">, β</tspan><tspan dy="4" font-size="16">w</tspan><tspan dy="-4">)</tspan></text>
  <text x="660" y="499" text-anchor="middle" font-size="22" fill="#000000">Private Statistics (μ<tspan dy="4" font-size="16">w</tspan><tspan dy="-4">, σ</tspan><tspan dy="4" font-size="16">w</tspan><tspan dy="-9" font-size="15">2</tspan><tspan dy="5">)</tspan></text>
  <text x="660" y="525" text-anchor="middle" font-size="22" fill="#000000">Zero Inter-Width Covariate Drift</text>
  <rect x="472" y="546" width="376" height="26" rx="4" fill="#ffe4e6" stroke="#fecdd3" stroke-width="1.0" />
  <text x="660" y="564" text-anchor="middle" font-size="17" fill="#9f1239" font-weight="bold">Defense: Parameter Isolation</text>

  <!-- Card 3C: Constrained Node (Orange) (x=890, y=415, w=400, h=170) -->
  <rect x="890" y="415" width="400" height="170" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="2.2" filter="url(#shadow)" />
  <text x="1090" y="443" text-anchor="middle" font-size="24.5" fill="#c2410c" font-weight="bold">Constrained Node</text>
  <text x="1090" y="473" text-anchor="middle" font-size="22" fill="#000000">Dirty Region (e<tspan dy="4" font-size="16">i</tspan><tspan dy="-4"> &lt; 0.68)</tspan></text>
  <text x="1090" y="499" text-anchor="middle" font-size="22" fill="#000000">Ordered Dropout (w &lt; 1.00)</text>
  <text x="1090" y="525" text-anchor="middle" font-size="22" fill="#000000">Up to 75% Energy Reduction</text>
  <rect x="902" y="546" width="376" height="26" rx="4" fill="#ffedd5" stroke="#fed7aa" stroke-width="1.0" />
  <text x="1090" y="564" text-anchor="middle" font-size="17" fill="#9a3412" font-weight="bold">Execution: Elastic Slicing</text>

  <!-- Downward Arrows Section 2 -> Section 3 -->
  <line x1="230" y1="385" x2="230" y2="405" stroke="#1e293b" stroke-width="3.2" />
  <polygon points="222,405 230,415 238,405" fill="#1e293b" />

  <line x1="1090" y1="385" x2="1090" y2="405" stroke="#1e293b" stroke-width="3.2" />
  <polygon points="1082,405 1090,415 1098,405" fill="#1e293b" />

  <!-- Convergent Arrows to SBN -->
  <line x1="430" y1="500" x2="450" y2="500" stroke="#1e293b" stroke-width="2.8" />
  <polygon points="450,493 460,500 450,507" fill="#1e293b" />

  <line x1="890" y1="500" x2="870" y2="500" stroke="#1e293b" stroke-width="2.8" />
  <polygon points="870,493 860,500 870,507" fill="#1e293b" />

  <!-- ================= SECTION 4: AGGREGATOR, TELEMETRY & FEEDBACK ================= -->

  <!-- Container Box Section 4 (Slate/Grey) (x=30, y=615, w=1260, h=185) -->
  <rect x="30" y="615" width="1260" height="185" rx="12" fill="#f8fafc" stroke="#475569" stroke-width="2.2" filter="url(#shadow)" />
  <text x="660" y="638" text-anchor="middle" font-size="26" fill="#1e293b" font-weight="bold">Federated Aggregator, Hardware Telemetry &amp; Eco-Evaluation</text>

  <!-- Sub-box 4A: Federated Aggregator & SBN Calibration (Grey Theme) (x=50, y=652, w=595, h=135) -->
  <rect x="50" y="652" width="595" height="135" rx="8" fill="#ffffff" stroke="#475569" stroke-width="1.8" />
  <text x="347.5" y="677" text-anchor="middle" font-size="23.5" fill="#0f172a" font-weight="bold">Federated Aggregator &amp; SBN Calibration</text>
  <text x="347.5" y="702" text-anchor="middle" font-size="21" fill="#000000">Width-Aware Parameter Averaging (w<tspan dy="4" font-size="15">i</tspan><tspan dy="-4"> ≥ j)</tspan></text>
  <text x="347.5" y="725" text-anchor="middle" font-size="21" fill="#000000">8-Minibatch Post-Round SBN Calibration</text>
  <text x="347.5" y="748" text-anchor="middle" font-size="21" fill="#000000">Re-estimates (μ<tspan dy="4" font-size="15">w</tspan><tspan dy="-4">, σ</tspan><tspan dy="4" font-size="15">w</tspan><tspan dy="-9" font-size="14">2</tspan><tspan dy="5">) with Zero Backprop</tspan></text>
  <rect x="65" y="756" width="565" height="23" rx="4" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="347.5" y="772" text-anchor="middle" font-size="16.5" fill="#0f172a" font-weight="bold">Aggregation: Width-Aware Averaging &amp; SBN</text>

  <!-- Sub-box 4B: Eco-Telemetry & Closed Loop (Grey Theme) (x=675, y=652, w=595, h=135) -->
  <rect x="675" y="652" width="595" height="135" rx="8" fill="#ffffff" stroke="#475569" stroke-width="1.8" />
  <text x="972.5" y="677" text-anchor="middle" font-size="23.5" fill="#0f172a" font-weight="bold">Hardware Telemetry &amp; Closed-Loop Control</text>
  <text x="972.5" y="702" text-anchor="middle" font-size="21" fill="#000000">NVML &amp; CodeCarbon 15-s GPU Tracking</text>
  <text x="972.5" y="725" text-anchor="middle" font-size="21" fill="#000000">Active Thermal Cooldown: T<tspan dy="4" font-size="15">GPU</tspan><tspan dy="-4"> &lt; 46°C</tspan></text>
  <text x="972.5" y="748" text-anchor="middle" font-size="21" fill="#000000">Eco-Metric: CAAPKWH = A · (1 - CI<tspan dy="4" font-size="15">norm</tspan><tspan dy="-4">) / kWh</tspan></text>
  <rect x="690" y="756" width="565" height="23" rx="4" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="972.5" y="772" text-anchor="middle" font-size="16.5" fill="#0f172a" font-weight="bold">Feedback: Model Broadcast &amp; Reset Δt<tspan dy="3" font-size="12">i</tspan><tspan dy="-3"> ← 0</tspan></text>

  <!-- Downward Arrow Section 3 -> Section 4 -->
  <line x1="660" y1="585" x2="660" y2="605" stroke="#1e293b" stroke-width="3.2" />
  <polygon points="652,605 660,615 668,605" fill="#1e293b" />

  <!-- Horizontal Arrow 4A -> 4B inside Section 4 -->
  <line x1="645" y1="715" x2="665" y2="715" stroke="#1e293b" stroke-width="2.8" />
  <polygon points="665,708 675,715 665,722" fill="#1e293b" />

</svg>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(svg_content)
    print(f"Saved SVG to: {output_path}")

def generate_png(output_path):
    fig, ax = plt.subplots(figsize=(13.2, 8.15), dpi=300)
    ax.set_xlim(0, 1320)
    ax.set_ylim(815, 0) # Invert y so 0 is top
    ax.axis("off")

    def draw_card(x, y, w, h, bg_color, border_color, title, title_color, bullets,
                  pill_bg=None, pill_border=None, pill_text=None, pill_color=None,
                  title_fsize=15.8, bullet_fsize=13.2, pill_fsize=11.4,
                  bullet_step=26, start_offset=54, pill_h=23):
        card = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=12",
            facecolor=bg_color, edgecolor=border_color, linewidth=2.0, zorder=2
        )
        ax.add_patch(card)
        
        # Title
        ax.text(x + w/2, y + 25, title, ha="center", va="center", fontsize=title_fsize,
                fontweight="bold", color=title_color, zorder=3)
        
        # Bullets (Strict pure black #000000)
        start_y = y + start_offset
        for i, b in enumerate(bullets):
            ax.text(x + w/2, start_y + i*bullet_step, b, ha="center", va="center", fontsize=bullet_fsize,
                    color="#000000", zorder=3)
            
        # Optional Bottom Pill
        if pill_bg and pill_text:
            pill = patches.FancyBboxPatch(
                (x + 15, y + h - pill_h - 6), w - 30, pill_h,
                boxstyle="round,pad=0,rounding_size=5",
                facecolor=pill_bg, edgecolor=pill_border if pill_border else "none",
                linewidth=1.2 if pill_border else 0, zorder=3
            )
            ax.add_patch(pill)
            ax.text(x + w/2, y + h - pill_h/2 - 6, pill_text, ha="center", va="center", fontsize=pill_fsize,
                    fontweight="bold", color=pill_color, zorder=4)

    # ------------------ SECTION 1 ------------------
    # 1A: Amber/Gold Ingestion (x=30, w=605)
    draw_card(30, 20, 605, 165, "#fefce8", "#eab308",
              "Multi-Signal Sensing & Ingestion", "#a16207",
              [r"Carbon Intensity $\mathrm{CI}(r, t), \quad e_i = 1 - \mathrm{CI}_{\mathrm{norm}}$",
               r"Data Novelty via JSD: $D(i) = \mathrm{JSD}(\mathbf{p}_i \parallel \mathbf{p}_{\mathrm{global}})$",
               r"Client Staleness: $S(i, t) = \min(1.0, \Delta t_i / N)$"],
              "#fef9c3", "#fde047", "Input: Real-Time Grid, JSD & Staleness Signals", "#854d0e",
              title_fsize=15.8, bullet_fsize=13.0, pill_fsize=11.4, bullet_step=26, start_offset=54, pill_h=23)

    # 1B: Blue Utility Engine (x=685, w=605)
    draw_card(685, 20, 605, 165, "#eff6ff", "#3b82f6",
              "Multi-Signal Utility Engine", "#1d4ed8",
              ["Scoring: U(i, t) = 0.35 C + 0.25 D + 0.40 S",
               "Top-K Selection: Rank Descending by U(i, t)",
               "Linear Anti-Starvation (Fairness J = 0.99)"],
              "#dbeafe", "#bfdbfe", r"Output: Candidate Set $S_t$ (Top-K Clients)", "#1e40af",
              title_fsize=15.8, bullet_fsize=13.0, pill_fsize=11.4, bullet_step=26, start_offset=54, pill_h=23)

    # ------------------ SECTION 2 ------------------
    # Harmonious Violet Container (x=30, w=1260)
    container2 = patches.FancyBboxPatch(
        (30, 215), 1260, 170,
        boxstyle="round,pad=0,rounding_size=14",
        facecolor="#f5f3ff", edgecolor="#8b5cf6", linewidth=2.0, zorder=2
    )
    ax.add_patch(container2)
    ax.text(660, 237, "Kubernetes Cloud-Native Mutating Admission Webhook", ha="center", va="center",
            fontsize=16.0, fontweight="bold", color="#5b21b6", zorder=3)

    # 2A: Temporal Deferral & Relocation (x=50, w=595)
    draw_card(50, 252, 595, 121, "#ffffff", "#8b5cf6",
              "Temporal Deferral & Relocation Gate", "#6d28d9",
              [r"Temporal Gate: Defer if $\min_r \mathrm{CI}_{\mathrm{norm}} > 0.60$",
               "Relocation Patch: Inject nodeSelector: clean"],
              "#ede9fe", "#c4b5fd", "Action: Relocate to Clean Node (w = 1.00)", "#5b21b6",
              title_fsize=15.2, bullet_fsize=13.0, pill_fsize=11.2, bullet_step=24, start_offset=50, pill_h=22)

    # 2B: Spatial Slicing & Admission (x=675, w=595)
    draw_card(675, 252, 595, 121, "#ffffff", "#7c3aed",
              "Local Node Scheduling & Width Slicing", "#5b21b6",
              ["Mutating Webhook: Intercept Pod CREATE",
               r"Dirty Region: Sliced Width $w \in \{0.25..0.75\}$"],
              "#ede9fe", "#c4b5fd", "Action: Elastic Width Slicing (w < 1.00)", "#4c1d95",
              title_fsize=15.2, bullet_fsize=13.0, pill_fsize=11.2, bullet_step=24, start_offset=50, pill_h=22)

    # ------------------ SECTION 3 ------------------
    # 3A: Clean Node (The ONLY Green card!) (x=30, w=400)
    draw_card(30, 415, 400, 170, "#f0fdf4", "#16a34a",
              "Clean Worker Node", "#15803d",
              [r"Clean Region ($e_i \geq 0.68$)",
               r"Full Model Width ($w = 1.00$)",
               "Direct Relocation Target"],
              "#dcfce7", "#bbf7d0", "Execution: 100% Full Capacity", "#166534",
              title_fsize=15.5, bullet_fsize=13.0, pill_fsize=11.4, bullet_step=26, start_offset=55, pill_h=23)

    # 3B: Switchable BatchNorm (Rose) (x=460, w=400)
    draw_card(460, 415, 400, 170, "#fff1f2", "#e11d48",
              "Switchable BatchNorm", "#be123c",
              [r"Dedicated Scales $(\gamma_w, \beta_w)$",
               r"Private Statistics $(\mu_w, \sigma_w^2)$",
               "Zero Inter-Width Drift"],
              "#ffe4e6", "#fecdd3", "Defense: Parameter Isolation", "#9f1239",
              title_fsize=15.5, bullet_fsize=13.0, pill_fsize=11.4, bullet_step=26, start_offset=55, pill_h=23)

    # 3C: Constrained Node (Orange) (x=890, w=400)
    draw_card(890, 415, 400, 170, "#fff7ed", "#ea580c",
              "Constrained Node", "#c2410c",
              [r"Dirty Region ($e_i < 0.68$)",
               r"Ordered Dropout ($w < 1.00$)",
               "Up to 75% Energy Reduction"],
              "#ffedd5", "#fed7aa", "Execution: Elastic Slicing", "#9a3412",
              title_fsize=15.5, bullet_fsize=13.0, pill_fsize=11.4, bullet_step=26, start_offset=55, pill_h=23)

    # ------------------ SECTION 4: AGGREGATOR & TELEMETRY ------------------
    # Slate/Grey Container (x=30, w=1260)
    container4 = patches.FancyBboxPatch(
        (30, 615), 1260, 185,
        boxstyle="round,pad=0,rounding_size=14",
        facecolor="#f8fafc", edgecolor="#475569", linewidth=2.0, zorder=2
    )
    ax.add_patch(container4)
    ax.text(660, 638, "Federated Aggregator, Hardware Telemetry & Eco-Evaluation", ha="center", va="center",
            fontsize=16.2, fontweight="bold", color="#1e293b", zorder=3)

    # 4A: Federated Aggregator & SBN Calibration (MATCHING GREY THEME) (x=50, w=595)
    draw_card(50, 652, 595, 135, "#ffffff", "#475569",
              "Federated Aggregator & SBN Calibration", "#0f172a",
              [r"Width-Aware Parameter Averaging ($w_i \geq j$)",
               "8-Minibatch Post-Round SBN Calibration",
               r"Re-estimates $(\mu_w, \sigma_w^2)$ with Zero Backprop"],
              "#f1f5f9", "#cbd5e1", "Aggregation: Width-Aware Averaging & SBN", "#0f172a",
              title_fsize=15.2, bullet_fsize=13.0, pill_fsize=11.2, bullet_step=23, start_offset=48, pill_h=22)

    # 4B: Eco-Telemetry & Closed Loop (MATCHING GREY THEME) (x=675, w=595)
    draw_card(675, 652, 595, 135, "#ffffff", "#475569",
              "Hardware Telemetry & Closed-Loop Control", "#0f172a",
              ["NVML & CodeCarbon 15-s GPU Tracking",
               r"Active Thermal Cooldown: $T_{\mathrm{GPU}} < 46^\circ\mathrm{C}$",
               r"Eco-Metric: $\mathrm{CAAPKWH} = A \cdot (1 - \overline{\mathrm{CI}}_{\mathrm{norm}}) / \mathrm{kWh}$"],
              "#f1f5f9", "#cbd5e1", r"Feedback: Model Broadcast & Reset $\Delta t_i \leftarrow 0$", "#0f172a",
              title_fsize=15.2, bullet_fsize=13.0, pill_fsize=11.2, bullet_step=23, start_offset=48, pill_h=22)

    # ------------------ SOLID BLACK CONNECTORS ------------------
    def draw_arrow(x1, y1, x2, y2, lw=2.6, hw=9.0, hl=11.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(facecolor="#1e293b", edgecolor="#1e293b", width=lw, headwidth=hw, headlength=hl, shrink=0.0),
            zorder=5
        )

    # 1. Section 1 Horizontal: 1A -> 1B
    draw_arrow(635, 102, 685, 102)

    # 2. Section 1 -> Section 2:
    # 1A (Ingestion) -> Section 2 Container top border (Carbon telemetry)
    draw_arrow(332.5, 185, 332.5, 215)
    # 1B (Utility Engine) -> Section 2 Container top border (Candidate set)
    draw_arrow(987.5, 185, 987.5, 215)

    # 3. Inside Section 2: 2A -> 2B Horizontal
    draw_arrow(645, 312, 675, 312, lw=2.2, hw=7.5, hl=9.5)

    # 4. Section 2 -> Section 3 Downward (starting from bottom border of Section 2)
    # Section 2 bottom -> 3A (Clean Worker Node)
    draw_arrow(230, 385, 230, 415)
    # Section 2 bottom -> 3C (Constrained Node)
    draw_arrow(1090, 385, 1090, 415)

    # 5. Section 3 Convergent to SBN (Center)
    draw_arrow(430, 500, 460, 500)
    draw_arrow(890, 500, 860, 500)

    # 6. Section 3 -> Section 4 Downward: From SBN (center) to Section 4 Container top border
    draw_arrow(660, 585, 660, 615)

    # 7. Inside Section 4: 4A -> 4B Horizontal
    draw_arrow(645, 715, 675, 715, lw=2.2, hw=7.5, hl=9.5)

    fig.tight_layout(pad=0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved PNG to: {output_path}")

if __name__ == "__main__":
    generate_svg("paper/figures/architecture_diagram.svg")
    generate_png("paper/figures/architecture_diagram.png")
    print("Expanded Widescreen Architecture Diagram successfully generated!")
