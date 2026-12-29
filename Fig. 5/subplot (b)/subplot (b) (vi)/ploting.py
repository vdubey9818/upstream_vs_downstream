import numpy as np
import random
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'

data = np.loadtxt("k_vs_frequencies_N=150.txt")

k_list=data[:,0]
up_list=data[:,1]
down_list=data[:,2]
def_list=data[:,3]
coop_list=data[:,4]

plt.figure(figsize=(8,6))

plt.plot(k_list,up_list,marker='o',markersize=3.0,color='#FF0000')
plt.plot(k_list,down_list,marker='o',markersize=3.0,color='#4F7942')
plt.plot(k_list,def_list,marker='o',markersize=3.0,color='#6082B6')
plt.plot(k_list,coop_list,marker='o',markersize=3.0,color='#555555')


plt.grid(True)
plt.title(r'$N=150$',fontsize=30)

plt.xticks(fontsize=25)
plt.yticks(fontsize=25)
plt.xlabel(r"$k$",fontsize=30)
plt.tight_layout()
plt.savefig('Degree_vs_UDDf.png',dpi=300)


# Separate small-k inset figure
mask = (k_list >= 2) & (k_list <= 10)

fig, ax = plt.subplots(figsize=(4, 3))

ax.plot(k_list[mask], up_list[mask],
        marker='o', markersize=4, color='#FF0000')
ax.plot(k_list[mask], down_list[mask],
        marker='o', markersize=4, color='#4F7942')
ax.plot(k_list[mask], def_list[mask],
        marker='o', markersize=4, color='#6082B6')
ax.plot(k_list[mask], coop_list[mask],
        marker='o', markersize=4, color='#555555')

ax.set_xlim(1.8, 10.2)
ax.set_xticks(np.arange(2, 11, 2))
ax.tick_params(axis='both', labelsize=30)
ax.set_xlabel(r'$k$', fontsize=30)
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig('Degree_vs_UDDf_inset.png', bbox_inches='tight',dpi=300)


plt.show()