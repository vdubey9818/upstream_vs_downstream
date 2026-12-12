import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Load data
# ============================================================

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'

filename = "ER_average_N=100_p=0.1_R=100.txt"

data = np.loadtxt(filename, skiprows=1)

generation = data[:, 0]
kappa_up   = data[:, 1]
kappa_down = data[:, 2]
kappa_def  = data[:, 3]
C_global   = data[:, 4]

# ============================================================
# Final averaged values
# ============================================================

up_last   = kappa_up[-1]
down_last = kappa_down[-1]
def_last  = kappa_def[-1]
C_last    = C_global[-1]

# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(2, 2, figsize=(9, 6))

ax[0, 0].plot(generation, kappa_up, linestyle='--', color='red')
ax[0, 1].plot(generation, kappa_down, linestyle='--', color='green')
ax[1, 0].plot(generation, kappa_def, linestyle='--', color='blue')
ax[1, 1].plot(generation, C_global, linestyle='--', color='black')

ax[0, 0].set_title("Upstream")
ax[0, 1].set_title("Downstream")
ax[1, 0].set_title("Defectors")
ax[1, 1].set_title("Global cooperation")

for a in ax.flat:
    a.set_xlabel("Generation")
    a.set_ylabel("Time-averaged frequency")
    a.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "ER_average_N=100_p=0.1_R=100_convergence.png",
    dpi=300,
    bbox_inches="tight"
)



# ============================================================
# Bar plot of final averaged values
# ============================================================

labels = [r"$x_U$",r"$x_{Dn}$",r"$x_D$",r"$C_T$"]

values = [up_last,down_last,def_last,C_last]

plt.figure(figsize=(8, 6))

plt.bar(labels,values,color=['#FF0000', '#4F7942', '#6082B6', '#555555'])

plt.ylabel("Average frequency", fontsize=30)

plt.xticks(fontsize=40)
plt.yticks(fontsize=40)
plt.ylim(0, 1)

plt.grid()

plt.tight_layout()

plt.savefig("ER_average_N=100_p=0.1_R=100_final_values.png",dpi=300,bbox_inches="tight")

plt.show()
