import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import itertools

# ========= LOAD DATA =========
df = pd.read_csv("nct_full_ecosystem_memberships.csv")

# ========= BUILD GRAPH =========
G = nx.Graph()
for group, members in df.groupby('Group'):
    idols = members['Stage Name'].dropna().unique().tolist()
    for i in range(len(idols)):
        for j in range(i + 1, len(idols)):
            G.add_edge(idols[i], idols[j], group=group)

print(f"✅ Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")


degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G)  
eigenvector_centrality = nx.eigenvector_centrality(G)

centrality_df = pd.DataFrame({
    'Degree Centrality': degree_centrality,
    'Betweenness Centrality': betweenness_centrality,
    'Eigenvector Centrality': eigenvector_centrality
}).sort_values(by='Eigenvector Centrality', ascending=False)

centrality_df_all = centrality_df.copy()

def render_table_image(df_table: pd.DataFrame, filename: str, title: str):
    display_df = df_table.copy()
    for col in ['Degree Centrality', 'Betweenness Centrality', 'Eigenvector Centrality']:
        if col in display_df.columns:
            display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

    n_rows, n_cols = display_df.shape


    fig_height = 1.6 + 0.45 * n_rows
    fig_width  = 10
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')


    header_color = "#111111"       # near-black
    header_text  = "#FFFFFF"       # white
    row_alt_1    = "#F8F9FA"       # light gray
    row_alt_2    = "#FFFFFF"       # white
    grid_color   = "#DDDDDD"
    title_color  = "#111111"

    ax.set_title(title, fontsize=14, fontweight='bold', color=title_color, pad=12)

    cell_text = display_df.values
    col_labels = list(display_df.columns)


    tbl = ax.table(cellText=cell_text,
                   colLabels=col_labels,
                   cellLoc='center',
                   loc='center')

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.3)

 
    col_widths = [0.06, 0.25, 0.23, 0.23, 0.23] if 'Member' in col_labels else [1.0/n_cols]*n_cols
    for i, key in enumerate(tbl._cells):
        cell = tbl._cells[key]
        r, c = key
      
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color=header_text, weight='bold')
        else:
         
            cell.set_facecolor(row_alt_1 if r % 2 else row_alt_2)
        cell.set_edgecolor(grid_color)

        if c < len(col_widths):
            cell.set_width(col_widths[c])

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"🖼️ Saved table image to '{filename}'")


TOP_N = 5  
topN_table = (
    centrality_df
    .head(TOP_N)
    .copy()
    .reset_index()
    .rename(columns={'index': 'Member'})
)
topN_table.insert(0, 'Rank', range(1, len(topN_table) + 1))


topN_csv = "table_top_centrality.csv"
topN_img = "fig_table_top_centrality.png"
topN_table_round = topN_table[['Rank', 'Member', 'Degree Centrality', 'Betweenness Centrality', 'Eigenvector Centrality']]
topN_table_round.to_csv(topN_csv, index=False)
print(f"💾 Saved centrality table CSV to '{topN_csv}'")
render_table_image(topN_table_round, topN_img, f"Centrality Table — Top {TOP_N} NCT Members (Ranked by Eigenvector)")

top10 = centrality_df.head(10)
print("\n🏆 Top 10 Most Central Members (console):")
print(top10.round(4))


plt.figure(figsize=(13, 10))
pos = nx.spring_layout(G, k=0.35, seed=42)


eig = centrality_df_all['Eigenvector Centrality']
deg = pd.Series({n: d for n, d in G.degree()})

def scaled_sizes_from_series(s, power=1.6, base=300, scale=10000):
    r = s.rank(pct=True)
    return (r**power) * scale + base

if not np.isclose(eig.max(), eig.min()):
    sizes_series = scaled_sizes_from_series(eig)
elif not np.isclose(deg.max(), deg.min()):
    sizes_series = scaled_sizes_from_series(deg)
else:
    blend = 0.7 * eig.rank(pct=True) + 0.3 * deg.rank(pct=True)
    sizes_series = scaled_sizes_from_series(blend)

sizes = [sizes_series.loc[n] if n in sizes_series.index else 600 for n in G.nodes()]

# --- COLOR LOGIC ---
SUBUNIT_COLORS = {
    'NCT 127':  '#e31a1c',  # red
    'NCT Dream':'#1f78b4',  # blue
    'WayV':     '#33a02c',  # green
    'NCT Wish': '#ff7f00',  # orange
    'SuperM':   '#6a3d9a',  # purple
    'RIIZE':    '#b15928',  # brown
}
NCT_UNITS = {'NCT 127', 'NCT Dream', 'WayV', 'NCT Wish'}
NON_NCT   = {'SuperM', 'RIIZE'}
COLOR_MULTI_NCT   = '#39FF14'  # neon green (2+ NCT subunits)
COLOR_CROSS_BRIDGE= '#00FFFF'  # cyan (bridges NCT ↔ SuperM/RIIZE)
COLOR_NON_NCT_ONLY= '#9E9E9E'  # gray (SuperM/RIIZE only)

idol_groups = df.groupby('Stage Name')['Group'].apply(lambda s: set(g for g in s.dropna())).to_dict()

def color_for(node):
    groups = idol_groups.get(node, set())
    nct_count = len(groups & NCT_UNITS)
    non_nct_count = len(groups & NON_NCT)
    if nct_count == 0 and non_nct_count > 0:
        return COLOR_NON_NCT_ONLY
    if nct_count >= 1 and non_nct_count >= 1:
        return COLOR_CROSS_BRIDGE
    if nct_count >= 2:
        return COLOR_MULTI_NCT
    if len(groups) == 1:
        g = list(groups)[0]
        return SUBUNIT_COLORS.get(g, '#CCCCCC')
    if nct_count == 1:
        g = list(groups & NCT_UNITS)[0]
        return SUBUNIT_COLORS.get(g, '#CCCCCC')
    return '#CCCCCC'

colors = [color_for(node) for node in G.nodes()]

nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, alpha=0.9, linewidths=0.8, edgecolors="black")
nx.draw_networkx_edges(G, pos, alpha=0.2)
nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
plt.title("NCT Universe Network: Nodes Sized by Importance, Color-Coded by Subunit & Bridges", fontsize=14)
plt.axis('off')

legend_handles = [
    Patch(facecolor=SUBUNIT_COLORS['NCT 127'],  edgecolor='black', label='NCT 127'),
    Patch(facecolor=SUBUNIT_COLORS['NCT Dream'], edgecolor='black', label='NCT Dream'),
    Patch(facecolor=SUBUNIT_COLORS['WayV'],     edgecolor='black', label='WayV'),
    Patch(facecolor=SUBUNIT_COLORS['NCT Wish'], edgecolor='black', label='NCT Wish'),
    Patch(facecolor=SUBUNIT_COLORS['SuperM'],   edgecolor='black', label='SuperM'),
    Patch(facecolor=SUBUNIT_COLORS['RIIZE'],    edgecolor='black', label='RIIZE'),
    Patch(facecolor=COLOR_MULTI_NCT,            edgecolor='black', label='Multi-NCT (2+)'),
    Patch(facecolor=COLOR_CROSS_BRIDGE,         edgecolor='black', label='Bridge: NCT ↔ SuperM/RIIZE'),
    Patch(facecolor=COLOR_NON_NCT_ONLY,         edgecolor='black', label='SuperM/RIIZE only'),
]
plt.legend(handles=legend_handles, loc='lower left', fontsize=8, frameon=True)
plt.tight_layout()
plt.savefig("fig_nct_network.png", dpi=300)
plt.show()


# 1) Top-5 Most Central Members (Eigenvector) — bar chart
top5_eig = centrality_df.head(5).sort_values("Eigenvector Centrality")
plt.figure(figsize=(7, 4))
scaled_vals = top5_eig["Eigenvector Centrality"] ** 1.5  # amplify contrast
plt.barh(top5_eig.index, scaled_vals, color="#1f78b4")
plt.xlabel("Scaled Eigenvector Centrality")
plt.title("Top 5 Most Central Idols (Eigenvector)")
for i, (v, name) in enumerate(zip(scaled_vals, top5_eig.index)):
    plt.text(v + 0.0002, i, f"{v:.4f}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig("fig_top5_eigenvector.png", dpi=300)
plt.show()

