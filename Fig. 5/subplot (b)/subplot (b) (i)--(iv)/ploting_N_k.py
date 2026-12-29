import numpy as np
import matplotlib.pyplot as plt
import os
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'


N_values = list(range(10, 201, 10))
max_N = max(N_values)
max_k = max_N-1
row_index=max_k-1



# Initialize matrices
f_up = np.full((row_index, len(N_values)), np.nan)
f_down = np.full((row_index, len(N_values)), np.nan)
f_def = np.full((row_index, len(N_values)), np.nan)
C = np.full((row_index, len(N_values)), np.nan)

#extract data from the respective folders
for j, N in enumerate(N_values):
    file_path = f"N={N}/k_vs_frequencies_N={N}.txt"
    data = np.loadtxt(file_path)

    k_vals = data[:, 0].astype(int)
    index_vals=k_vals-2

    f_up[index_vals, j] = data[:, 1]
    f_down[index_vals, j] = data[:, 2]
    f_def[index_vals, j] = data[:, 3]
    C[index_vals, j] = data[:, 4]


#white color for low values
def hex_cmap(hex_color, name):
    cmap = LinearSegmentedColormap.from_list(
        name, ["#FFFFFF", hex_color]
    )
    cmap.set_bad("white")
    return cmap

# Create subplots
fig, axs = plt.subplots(2, 2, figsize=(8, 5))

#asign color and labels
plots = [
    (f_up, "Upstream", hex_cmap("#FF0000", "coral")),
    (f_down, "Downstream", hex_cmap("#4F7942", "green")),
    (f_def, "Defectors", hex_cmap("#6082B6", "blue")),
    (C, "Cooperation", hex_cmap("#555555", "grey"))
]


for ax, (matrix, title, cmap) in zip(axs.flat, plots):
    im = ax.imshow(matrix,
                   origin='lower',
                   aspect='auto',
                   cmap=cmap,
                   interpolation='none',vmin=0.0, vmax=1.0)

    # ax.set_title(title,fontsize=20)
    ax.set_xlabel(r"$N$",fontsize=15)
    ax.set_ylabel(r"$k$", fontsize=15,
              rotation=0, labelpad=10)

    #y ticks setting
    ytick_vals = list(range(2, max_N+1, 30))
    ytick_pos = [k - 2 for k in ytick_vals]
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels(ytick_vals,fontsize=10)

    #x ticks setting
    ax.set_xlim(-0.5, len(N_values)-0.5)
    xtick_positions = list(range(0, len(N_values), 3))
    xtick_labels = [N_values[i] for i in xtick_positions]
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(xtick_labels,fontsize=10)

    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")

    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Create colorbar axis
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("left", size="6%", pad=0.15)

    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=10)
    cbar.ax.yaxis.set_ticks_position("left")
    x_edges = np.arange(len(N_values) + 1) - 0.5
    y_boundary = np.asarray(N_values) - 2.5

    ax.stairs(y_boundary, x_edges,baseline=None,
        color='black', linewidth=0.8)
    
    ax.plot([x_edges[0], x_edges[0]],
        [-0.5, y_boundary[0]],
        color='black', linewidth=0.8,
        clip_on=False)

plt.tight_layout()
plt.savefig('number_vs_degree.png',dpi=300)

#===============================================================================
#------ploting the zoomed version the insets of the figure------
#===============================================================================

# --- ZOOMED UPSTREAM PLOT ---

k_min, k_max = 2, 8
row_start = k_min - 2
row_end   = k_max - 2

col_start = N_values.index(150)
col_end   = N_values.index(170)

zoom_up = f_up[row_start:row_end+1, col_start:col_end+1]

fig, ax = plt.subplots(figsize=(4,3))

im = ax.imshow(zoom_up,
               origin='lower',
               aspect='auto',
               cmap=hex_cmap("#FF0000", "coral"),
               interpolation='none',vmin=0.0, vmax=1.0)

# ax.set_title("Upstream (Zoomed)")
ax.set_xlabel(r"$N$",fontsize=30)
ax.set_ylabel(r"$k$",fontsize=30,rotation=0, labelpad=10)

# ticks
k_vals = list(range(k_min, k_max+1, 2))
ytick_positions = [k - k_min for k in k_vals]

ax.set_yticks(ytick_positions)
ax.set_yticklabels(k_vals)

N_zoom = N_values[col_start:col_end+1]
ax.set_xticks(range(len(N_zoom)))
ax.set_xticklabels(N_zoom)

# control tick fontsize
ax.tick_params(axis='both', labelsize=30)

plt.tight_layout()
plt.savefig('zoomed_up.png',dpi=300)



# --- ZOOMED DOWNSTREAM PLOT ---

k_min, k_max = 2, 8
row_start = k_min - 2
row_end   = k_max - 2

col_start = N_values.index(150)
col_end   = N_values.index(170)

zoom_down = f_down[row_start:row_end+1, col_start:col_end+1]

fig, ax = plt.subplots(figsize=(4,3))

im = ax.imshow(zoom_down,
               origin='lower',
               aspect='auto',
               cmap=hex_cmap("#4F7942", "green"),
               interpolation='none',vmin=0.0, vmax=1.0)

# ax.set_title("Upstream (Zoomed)")
ax.set_xlabel(r"$N$",fontsize=25)
ax.set_ylabel(r"$k$",fontsize=30,rotation=0, labelpad=10)

# ticks
k_vals = list(range(k_min, k_max+1, 2))
ytick_positions = [k - k_min for k in k_vals]

ax.set_yticks(ytick_positions)
ax.set_yticklabels(k_vals)


N_zoom = N_values[col_start:col_end+1]
ax.set_xticks(range(len(N_zoom)))
ax.set_xticklabels(N_zoom)

# control tick fontsize
ax.tick_params(axis='both', labelsize=30)

plt.tight_layout()
plt.savefig('zoomed_down.png',dpi=300)



# --- ZOOMED Defector PLOT ---

k_min, k_max = 2, 8
row_start = k_min - 2
row_end   = k_max - 2

col_start = N_values.index(150)
col_end   = N_values.index(170)

zoom_def = f_def[row_start:row_end+1, col_start:col_end+1]

fig, ax = plt.subplots(figsize=(4,3))

im = ax.imshow(zoom_def,
               origin='lower',
               aspect='auto',
               cmap=hex_cmap("#6082B6", "blue"),
               interpolation='none',vmin=0.0, vmax=1.0)

# ax.set_title("Upstream (Zoomed)")
ax.set_xlabel(r"$N$",fontsize=30)
ax.set_ylabel(r"$k$",fontsize=30,rotation=0, labelpad=10)

# ticks
k_vals = list(range(k_min, k_max+1, 2))
ytick_positions = [k - k_min for k in k_vals]

ax.set_yticks(ytick_positions)
ax.set_yticklabels(k_vals)


N_zoom = N_values[col_start:col_end+1]
ax.set_xticks(range(len(N_zoom)))
ax.set_xticklabels(N_zoom)

# control tick fontsize
ax.tick_params(axis='both', labelsize=30)


plt.tight_layout()
plt.savefig('zoomed_def.png',dpi=300)


#-----ZOOMED cooperation PLOT---------

k_min, k_max = 2, 8
row_start = k_min - 2
row_end   = k_max - 2

col_start = N_values.index(150)
col_end   = N_values.index(170)

zoom_coop = C[row_start:row_end+1, col_start:col_end+1]

fig, ax = plt.subplots(figsize=(4,3))

im = ax.imshow(zoom_coop,
               origin='lower',
               aspect='auto',
               cmap=hex_cmap("#555555", "grey"),
               interpolation='none',vmin=0.0, vmax=1.0)

# ax.set_title("Upstream (Zoomed)")
ax.set_xlabel(r"$N$",fontsize=30)
ax.set_ylabel(r"$k$",fontsize=30,rotation=0, labelpad=10)

# ticks
k_vals = list(range(k_min, k_max+1, 2))
ytick_positions = [k - k_min for k in k_vals]

ax.set_yticks(ytick_positions)
ax.set_yticklabels(k_vals)

N_zoom = N_values[col_start:col_end+1]
ax.set_xticks(range(len(N_zoom)))
ax.set_xticklabels(N_zoom)

# control tick fontsize
ax.tick_params(axis='both', labelsize=30)


plt.tight_layout()
plt.savefig('zoomed_coop.png',dpi=300)
plt.show()