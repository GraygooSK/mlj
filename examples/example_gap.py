import MLJ as mlj
import numpy as np
import matplotlib.pyplot as plt

mlj.config.temperatures_K = np.array([300.0])

gaps = np.arange(1.0, 2.21, 0.1)      # excited-state energy above the ground state
k_rad, k_nr = [], []

for gap in gaps:
    state = mlj.State(name=f"S1_{gap:.1f}", energy=gap)
    transition = mlj.Transition(state, lambda_inner=0.1, lambda_outer=0.1,
                                oscillator_strength=2.56)
    system = mlj.StateSystem(transition)
    k_rad.append(system.rates[0].rate_radiative_total[0])
    k_nr.append(system.rates[0].rate_non_radiative_total[0])
k_rad = np.array(k_rad)
k_nr = np.array(k_nr)
qy = k_rad / (k_rad + k_nr)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].semilogy(gaps, k_nr, "o-", label="k_nr")
ax[0].semilogy(gaps, k_rad, "s-", label="k_rad")
ax[0].set_xlabel("energy gap (eV)")
ax[0].set_ylabel("rate (s$^{-1}$)")
ax[0].legend()
ax[1].plot(gaps, qy, "o-")
ax[1].set_xlabel("energy gap (eV)")
ax[1].set_ylabel("luminescence quantum yield")
ax[1].set_ylim(0, 1.05)

plt.tight_layout()
plt.show()

print("slope of log10(k_nr) per eV:", np.polyfit(gaps, np.log10(k_nr), 1)[0])
